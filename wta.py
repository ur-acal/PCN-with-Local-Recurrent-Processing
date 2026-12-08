"""Nominal/nonideal Design-1 no-feedback WTA, independent of model and dataset.

Inputs to NoFeedbackWTA are signed *physical volts*, not restored loss logits.
The local event driver reuses TorchDiffEqPack's Euler/Dopri5 stages, adaptive
controller and projection helper. It does not modify the shared TC solvers.
"""
from dataclasses import dataclass
from functools import lru_cache
import csv
import json
import math
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
import zipfile

import torch
from torch import nn


BUFFER_PATH = Path(__file__).resolve().parent / (
    'hardware_data/mc_45_corners/wta/Buffer/tt_25_1.csv')
HISTOGRAM_PATH = BUFFER_PATH.parent.parent/'histogram_bins.xlsx'
HISTOGRAM_PARAMETERS = ('nUT_V', 'g_ode_effective', 'lambda4_local_per_V',
                        'lambda_ref_local_per_V', 'Cx_F', 'Cc_F', 'VREF_V')


def canonical_corner(value):
    """The evaluation corner is shared with the network, never WTA-specific."""
    text = str(value).upper()
    if not re.fullmatch(r'(TT|FF|SS|FS|SF)_V[012]_T[012]', text):
        raise ValueError(f'Invalid shared evaluation corner: {value!r}')
    return text


def resolve_evaluation_corner(args, *, required=True):
    """Inherit the evaluation selection; optional consumers may use all corners.

    WTA remains strict by default. Optional resolution permits an absent or
    mixed selection, never contradictory explicit corner selections.
    """
    candidates = []
    label = str(getattr(args, 'ablation_case_name', ''))
    if re.fullmatch(r'(TT|FF|SS|FS|SF)_V[012]_T[012]', label.upper()):
        if getattr(args, 'voltage_rail_mode', None) == 'corner':
            # The network selection is authoritative; a different component
            # file can be a deliberate cross-corner ablation. Keep fixed-mode
            # legacy mismatch checks unchanged.
            return canonical_corner(label)
        candidates.append(canonical_corner(label))
    path = str(getattr(args, 'nonlinear_R_table', '') or '')
    match = re.fullmatch(r'(ttg?|ff(?:ag|g)?|ss(?:ag|g)?|fsg?|sfg?)_(-20|25|85)_([012])\.csv',
                         Path(path).name, re.IGNORECASE)
    if match:
        process, temperature, voltage = match.groups()
        candidates.append(f'{process[:2].upper()}_V{voltage}_T{(-20,25,85).index(int(temperature))}')
    if not candidates and path and Path(path).is_file():
        # A shared 45-corner CSV has no corner-specific filename. Feedforward
        # MC45 already passes the selected corner's curve indices; reuse that
        # selection and the existing catalog parser instead of another CLI arg.
        indices = getattr(args, 'nonlinear_R_curve_bank_indices', None)
        if isinstance(indices, str):
            indices = [int(value.strip()) for value in indices.split(',') if value.strip()]
        if indices is not None and len(indices):
            from data_utils import MC45CornerData
            selected = set(indices)
            try:
                corners = MC45CornerData.coupler_file_corners(path)
            except ValueError:
                # A valid custom/singleton bank need not contain PVT labels.
                # Optional rail consumers then retain their reference bound;
                # nonideal WTA still requires an identifiable network corner.
                if required:
                    raise
                return None
            for (process, voltage, temperature), entry in corners.items():
                if selected <= set(entry['curve_indices']):
                    candidates.append(f'{process.upper()}_V{voltage}_T{temperature}')
    if not candidates:
        if not required:
            return None
        raise ValueError('Nonideal WTA requires one corner from the existing evaluation selection; no TT fallback')
    if len(set(candidates)) != 1:
        raise ValueError(f'WTA/network evaluation corner mismatch: {candidates}')
    return candidates[0]


@lru_cache(maxsize=1)
def load_wta_histograms(path=HISTOGRAM_PATH):
    """Read the existing XLSX without an optional spreadsheet dependency.

    Values in lower/upper are displayed units: undo the recorded SI scale
    and subtraction. Label-only Ic/Im rows and the pooled ALL group are not
    parameter distributions for a physical process corner.
    """
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    rns = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    grouped = {}
    with zipfile.ZipFile(path) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings = [''.join(si.itertext()) for si in ET.fromstring(
                archive.read('xl/sharedStrings.xml')).findall('s:si', ns)]
        workbook = ET.fromstring(archive.read('xl/workbook.xml'))
        sheets = [s for s in workbook.findall('s:sheets/s:sheet', ns) if s.get('name') == 'in']
        if len(sheets) != 1:
            raise ValueError('WTA histogram workbook must contain sheet in')
        relations = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        target = next(r.get('Target') for r in relations if r.get('Id') == sheets[0].get(rns))
        sheet_path = target.lstrip('/') if target.startswith('/') else 'xl/'+target
        records = []
        for row in ET.fromstring(archive.read(sheet_path)).findall('s:sheetData/s:row', ns):
            record = {}
            for cell in row.findall('s:c', ns):
                value = cell.find('s:v', ns)
                if cell.get('t') == 's':
                    text = strings[int(value.text)]
                elif cell.get('t') == 'inlineStr':
                    text = ''.join(cell.find('s:is', ns).itertext())
                else:
                    text = value.text if value is not None else ''
                record[re.sub(r'\d+$', '', cell.get('r'))] = text
            records.append(record)
        header = records[0]
        for record in records[1:]:
            fields = {header[col]: value for col, value in record.items() if col in header}
            parameter, process = fields.get('parameter'), fields.get('corner')
            if parameter not in HISTOGRAM_PARAMETERS or process not in ('TT','FF','SS','FS','SF'):
                continue
            scale = float(fields['scale_from_SI(standard unit÷)'])
            offset = float(fields['subtract_before_scaling'])
            lower, upper, count = (float(fields[k]) for k in ('lower','upper','count'))
            if (not all(math.isfinite(v) for v in (scale,offset,lower,upper,count))
                    or scale <= 0 or upper <= lower or count < 0 or int(count) != count):
                raise ValueError(f'Invalid WTA histogram bin for {parameter}/{process}')
            grouped.setdefault((parameter, process), []).append(
                (lower/scale+offset, upper/scale+offset, count))
    output = {}
    for process in ('TT','FF','SS','FS','SF'):
        for parameter in HISTOGRAM_PARAMETERS:
            bins = sorted(grouped.get((parameter, process), []))
            if not bins or sum(b[2] for b in bins) <= 0:
                raise ValueError(f'Missing WTA histogram {parameter}/{process}')
            data = torch.tensor(bins, dtype=torch.float64)
            if (data[1:,0] < data[:-1,1]-1e-15).any():
                raise ValueError(f'Overlapping WTA histogram bins {parameter}/{process}')
            output[(parameter, process)] = data
    return output


def sample_wta_histogram(parameter, process, count, generator):
    """Count-weighted bins, uniform within bins, in physical SI units."""
    bins = load_wta_histograms()[(parameter, process)]
    indices = torch.multinomial(bins[:,2], count, replacement=True, generator=generator)
    selected = bins[indices]
    return selected[:,0]+torch.rand(count, dtype=torch.float64, generator=generator)*(selected[:,1]-selected[:,0])


@lru_cache(maxsize=45)
def load_wta_buffer_bank(corner):
    corner = canonical_corner(corner)
    process, v, t = corner.split('_')
    voltage, temperature = int(v[1:]), int(t[1:])
    supply = (1.176,1.2,1.224)[voltage]
    path = BUFFER_PATH.parent/f'{process.lower()}_{(-20,25,85)[temperature]}_{voltage}.csv'
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        columns = [f'Vout_{i}' for i in range(1,101)]
        data = torch.tensor([[float(row['Vin']), *(float(row[c]) for c in columns)]
                             for row in reader], dtype=torch.float64)
    if (not torch.isfinite(data).all() or data[0,0] != 0
            or not (data[1:,0] > data[:-1,0]).all()
            or abs(float(data[-1,0])-supply) > 1e-12
            or (data[1:,1:]-data[:-1,1:] < -1e-8).any()):
        raise ValueError(f'Invalid WTA buffer bank {path}')
    return data[:,0].contiguous(), data[:,1:].contiguous(), supply, path


@dataclass(frozen=True)
class WTAConfig:
    mode: str = 'ideal'
    assertion_fraction: float = .7
    max_time: float = 5e-9
    method: str = 'dopri5'
    step_size: float | None = None  # physical seconds; required for Euler
    max_step: float = 5e-11
    rtol: float = 1e-6
    atol: float = 1e-9
    event_tol: float = 1e-15  # seconds; also defines numerical simultaneity
    max_steps: int = 100000
    seed: int = 0

    def __post_init__(self):
        if self.mode not in ('ideal', 'nonideal'):
            raise ValueError('WTA mode must be ideal or nonideal')
        if not math.isfinite(self.assertion_fraction) or not 0 < self.assertion_fraction < 1:
            raise ValueError('WTA assertion_fraction must be strictly between 0 and 1')
        if self.method not in ('euler', 'dopri5'):
            raise ValueError('WTA supports only euler and dopri5')
        for key in ('max_time', 'max_step', 'rtol', 'atol', 'event_tol'):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'WTA {key} must be finite and positive')
        if self.step_size is not None and (
                not math.isfinite(self.step_size) or self.step_size <= 0):
            raise ValueError('WTA step_size must be finite and positive')
        if self.method == 'euler' and self.step_size is None:
            raise ValueError('WTA Euler requires --wta_step_size in seconds')
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError('WTA max_steps must be a positive integer')


@dataclass
class WTAResult:
    predicted: torch.Tensor
    argmax_predicted: torch.Tensor
    readout_time: torch.Tensor  # seconds, independently for every input
    timed_out: torch.Tensor
    candidate_count: torch.Tensor
    state: torch.Tensor  # [batch, 1 + classes]: V_C, then V_x,k, in volts
    steps: int


class NoFeedbackWTA(nn.Module):
    """Per-trial physical hardware; nominal mode retains the legacy equations."""
    supply = 1.2
    I0 = 1.1e-12
    geometry = 5.83333
    nUT = 1.6 * 25.6926e-3
    Ic = 2e-6
    Im = .980e-6
    g = 1.1
    lambda4 = 2.696537
    lambda_ref = 2.696537
    VREF = .467928
    Cx = 2.6e-15

    def __init__(self, config=None, *, corner=None, classes=None, physical_supply=None):
        super().__init__()
        self.config = config or WTAConfig()
        self.corner = None
        self.classes = classes
        self.buffer_file = BUFFER_PATH
        self.hardware = {}
        if self.config.mode == 'ideal':
            with BUFFER_PATH.open() as handle:
                reader = csv.DictReader(handle)
                rows = [(float(r['Vin']), float(r['Vout_54'])) for r in reader]
            data = torch.tensor(rows, dtype=torch.float64)
            if (not torch.isfinite(data).all() or not (data[1:, 0] > data[:-1, 0]).all()
                    or abs(data[-1, 0].item() - self.supply) > 1e-12):
                raise ValueError('Invalid nominal WTA buffer data')
            x, y = data[:,0].contiguous(), data[:,1].contiguous()
        else:
            self.corner = canonical_corner(corner)
            if isinstance(classes, bool) or not isinstance(classes, int) or classes < 1:
                raise ValueError('Nonideal WTA requires a positive class count')
            x, bank, self.supply, self.buffer_file = load_wta_buffer_bank(self.corner)
            # Independent private stream: hardware sampling cannot perturb the
            # PCN RNG or consume tie/fallback draws. Same seed pairs deadlines.
            self.hardware_seed = (self.config.seed & ((1 << 64)-1)) ^ 0x5754415F4857
            generator = torch.Generator(device='cpu').manual_seed(self.hardware_seed)
            process = self.corner.split('_')[0]
            for parameter, attr, size in (
                    ('nUT_V','nUT',classes), ('g_ode_effective','g',classes),
                    ('lambda4_local_per_V','lambda4',classes), ('Cx_F','Cx',classes),
                    ('lambda_ref_local_per_V','lambda_ref',1), ('VREF_V','VREF',1),
                    ('Cc_F','Cc100',1)):
                value = sample_wta_histogram(parameter, process, size, generator)
                if not torch.isfinite(value).all() or (value <= 0).any():
                    raise ValueError(f'Nonpositive/nonfinite sampled WTA parameter {parameter}')
                self.register_buffer('hw_'+attr, value, persistent=False)
                self.hardware[parameter] = value.tolist()
            self.register_buffer('hw_Cc', self.hw_Cc100*(classes/100), persistent=False)
            self.hardware['Cc_scaled_F'] = self.hw_Cc.tolist()
            indices = torch.randint(bank.shape[1], (classes,), generator=generator)
            self.register_buffer('buffer_indices', indices, persistent=False)
            self.hardware['buffer_columns'] = [f'Vout_{int(i)+1}' for i in indices]
            y = bank[:,indices].contiguous()
        self._rail_override = physical_supply is not None
        if physical_supply is not None:
            if not any(math.isclose(physical_supply, value, abs_tol=1e-9, rel_tol=0)
                       for value in (1.176, 1.2, 1.224)):
                raise ValueError('WTA hardware does not support the configured supply')
            self.supply = float(physical_supply)
        self.register_buffer('buffer_input', x, persistent=False)
        self.register_buffer('buffer_output', y, persistent=False)
        self.generator = torch.Generator(device='cpu').manual_seed(self.config.seed)

    def buffer(self, voltage):
        """Piecewise-linear measured transfer, returning physical output volts."""
        x, y = self.buffer_input, self.buffer_output
        if x.device != voltage.device:
            raise ValueError('Move WTA to the voltage tensor device before decoding')
        v = voltage.clamp(x[0], x[-1])
        i = torch.searchsorted(x, v.contiguous(), right=True).clamp(1, len(x) - 1)
        if self.config.mode == 'nonideal':
            if voltage.shape[-1] != self.classes:
                raise ValueError('WTA buffer input class count changed within a trial')
            columns = torch.arange(self.classes, device=voltage.device)
            output = y[i-1,columns] + (y[i,columns]-y[i-1,columns])*(v-x[i-1])/(x[i]-x[i-1])
        else:
            output = y[i-1] + (y[i]-y[i-1]) * (v-x[i-1]) / (x[i]-x[i-1])
        return output.clamp(0, self.supply) if self._rail_override else output

    def derivative(self, state, inputs):
        """Physical dV/dt in V/s; retain the complete Mref denominator."""
        count = inputs.shape[1]
        if self.config.mode == 'nonideal':
            currents = self.I0*self.geometry*torch.exp((inputs-state[:,:1])/self.hw_nUT)
            common = (currents.sum(1,keepdim=True)-self.Ic)/self.hw_Cc
            branch = (self.hw_g*currents-self.Im*(1+self.hw_lambda4*state[:,1:]) /
                      (1+self.hw_lambda_ref*self.hw_VREF))/self.hw_Cx
            return torch.cat((common,branch),1)
        currents = self.I0 * self.geometry * torch.exp((inputs-state[:, :1]) / self.nUT)
        common = (currents.sum(1, keepdim=True)-self.Ic) / (count/3 * 1.7e-15)
        branch = (self.g*currents - self.Im * (1+self.lambda4*state[:, 1:]) /
                  (1+self.lambda_ref*self.VREF)) / self.Cx
        return torch.cat((common, branch), 1)

    def _choose(self, candidates):
        """Use a private RNG, consuming no model/hardware/data RNG draws."""
        indices = candidates.nonzero().flatten().cpu()
        if len(indices) == 1:
            return int(indices[0])
        return int(indices[torch.randint(len(indices), (), generator=self.generator)])

    def _first_crossings(self, old, h, variables, solver, active):
        """Bracket on dense output, then locate each channel's first crossing.

        Euler uses its linear continuous extension. Dopri5 uses the existing
        solver's polynomial coefficients/stages, evaluated tensor-natively.
        Eight subintervals also detect crossings that recede before step end;
        max_step/tolerance convergence tests remain necessary.
        """
        if self.config.method == 'dopri5':
            stages = torch.stack([v[0] for v in variables], -1)
            # P is stored as float32 by the existing solver. Center stages
            # using the exact identity sum_rows(P)=[1,0,0,0], so a constant
            # derivative retains an exactly linear continuous extension.
            coefficients = (stages-stages[..., :1]) @ solver.P.to(device=old.device, dtype=old.dtype)
            coefficients[..., 0] += stages[..., 0]
            upper = old + h*coefficients.clamp_min(0).sum(-1)
        else:
            upper = torch.maximum(old, old+h*variables[0])
        threshold = self.config.assertion_fraction*self.supply
        if not ((self.buffer(upper[:, 1:]) >= threshold) & active[:, None]).any():
            return None

        def interpolate(fraction):
            if self.config.method == 'euler':
                return (old + fraction*h*variables[0]).clamp(0, self.supply)
            powers = torch.stack([fraction**i for i in range(1, 5)], -1)
            return (old + h*(coefficients*powers).sum(-1)).clamp(0, self.supply)

        lo = torch.zeros_like(old[:, 1:])
        hi = torch.ones_like(lo)
        found = torch.zeros_like(lo, dtype=torch.bool)
        for j in range(1, 9):
            sample = interpolate(old.new_full(old.shape, j/8))
            hit = (self.buffer(sample[:, 1:]) >= threshold) & active[:, None] & ~found
            lo[hit], hi[hit] = (j-1)/8, j/8
            found |= hit
        if not found.any():
            return None
        for _ in range(32):
            mid = (lo+hi)/2
            fractions = torch.cat((mid[:, :1], mid), 1)
            hit = self.buffer(interpolate(fractions)[:, 1:]) >= threshold
            hi = torch.where(hit & found, mid, hi)
            lo = torch.where(~hit & found, mid, lo)
        times = torch.where(found, hi*h, torch.full_like(hi, float('inf')))
        first = times.min(1).values
        rows = torch.isfinite(first)
        simultaneous = found & (times <= first[:, None] + self.config.event_tol/1e-9)
        fractions = torch.where(rows, first/h, torch.ones_like(first))[:, None].expand_as(old)
        return rows, first, simultaneous, interpolate(fractions)

    @torch.no_grad()
    def forward(self, signed_voltages):
        if (signed_voltages.ndim != 2 or min(signed_voltages.shape) < 1
                or not signed_voltages.is_floating_point()):
            raise ValueError('WTA needs floating physical volts shaped [batch, classes]')
        if not torch.isfinite(signed_voltages).all():
            raise ValueError('WTA input contains NaN or infinity')
        if self.config.mode == 'ideal' and not self._rail_override:
            if (signed_voltages.abs() > self.supply/2 + 1e-7).any():
                raise ValueError('WTA requires signed head voltages within [-0.6, 0.6] V; no automatic rescaling')
            inputs = signed_voltages.detach().double().clamp(-.6, .6) + .6
        else:
            if self.config.mode == 'nonideal' and signed_voltages.shape[1] != self.classes:
                raise ValueError('WTA input class count changed within a trial')
            inputs = (signed_voltages.detach().double()+self.supply/2).clamp(0,self.supply)
        batch, count = inputs.shape
        state = inputs.new_zeros((batch, count+1))
        active = torch.ones(batch, dtype=torch.bool, device=inputs.device)
        predicted = torch.full((batch,), -1, dtype=torch.long, device=inputs.device)
        readout = inputs.new_full((batch,), self.config.max_time)
        candidate_count = torch.zeros_like(predicted)
        timed_out = torch.ones_like(active)

        # Internally measure time in ns to avoid the legacy solver's float32
        # physical-time grid issues. This is only t_ns=t_seconds/1e-9; no
        # voltage/current/parameter normalization or physical ODE change.
        def rhs(t, value):
            return self.derivative(value, inputs) * 1e-9 * active[:, None]

        from TorchDiffEqPack.odesolver import odesolve
        cfg = self.config
        end, max_step = cfg.max_time/1e-9, cfg.max_step/1e-9
        options = dict(method=cfg.method, t0=0., t1=end,
                       h=None if cfg.step_size is None else cfg.step_size/1e-9,
                       rtol=cfg.rtol, atol=cfg.atol, dense_output=False,
                       noise_type='addi', eps=None)
        solver = odesolve(rhs, state, options, return_solver=True,
                          proj_fn=lambda x: x.clamp(0, self.supply))
        y = (state,)
        h = options['h']
        if h is None:
            h = float(solver.select_initial_step_scipy(0., y, solver.func(0., y)))
        t = 0.
        time_error = 0.
        steps = 0
        rejected = False
        # Only the event driver is local. Numerical stages, error estimation,
        # step-size controller and accepted-state projection are the same
        # implementation used by TC. No shared solver classes are patched.
        while t < end and active.any():
            if steps >= cfg.max_steps:
                raise RuntimeError('WTA exceeded max_steps; refine solver settings, not the winner rule')
            steps += 1
            dt = min(float(h), max_step, end-t)
            if not math.isfinite(dt) or dt <= 0 or t+dt == t:
                raise RuntimeError('WTA solver step underflow/nonfinite step')
            candidate, error, variables = solver.step(solver.func, t, dt, y, return_variables=True)
            finite = torch.isfinite(candidate[0]).all()
            if error is not None:
                finite = finite & torch.isfinite(error[0]).all()
            if cfg.method == 'dopri5':
                if not finite:
                    h, rejected = dt*.2, True
                    continue
                h, accepted, rejected = solver.adapt_stepsize(
                    y, candidate, error, float(dt), False, rejected)
                if not accepted:
                    continue
                rejected = False
            elif not finite:
                raise RuntimeError('Nonfinite WTA Euler step; use a smaller step_size')
            updated = solver.addi_noisy_update_and_proj(dt, candidate)[0]
            event = self._first_crossings(y[0], dt, variables, solver, active)
            if event is not None:
                rows, first, candidates, event_state = event
                for row in rows.nonzero().flatten().tolist():
                    predicted[row] = self._choose(candidates[row])
                readout[rows] = (t+first[rows])*1e-9
                candidate_count[rows] = candidates[rows].sum(1)
                timed_out[rows] = False
                active[rows] = False
                updated[rows] = event_state[rows]
            y = (updated,)
            # Compensated summation prevents an exact Euler N-step deadline
            # from requiring an artificial (N+1)th near-zero step.
            increment = dt-time_error
            next_t = t+increment
            time_error = (next_t-t)-increment
            t = end if abs(end-next_t) <= 8*math.ulp(end) else next_t
        for row in active.nonzero().flatten().tolist():
            predicted[row] = self._choose(torch.ones(count, dtype=torch.bool))
        return WTAResult(predicted, signed_voltages.argmax(1), readout,
                         timed_out, candidate_count, y[0], steps)


class AnalogHeadWTA:
    """Scoped head-output capture; no model mutation, extra forward or head name assumption."""
    def __init__(self, model, config=None, *, corner=None, physical_supply=None):
        from final_linear import AnalogLinear
        heads = [m for m in model.modules() if isinstance(m, AnalogLinear)]
        if len(heads) != 1:
            raise ValueError('WTA requires exactly one AnalogLinear classifier')
        self.head = heads[0]
        if not self.head.physical:
            raise ValueError('WTA requires a physical analog head, not pretraining logits')
        self.decoder = NoFeedbackWTA(config, corner=corner, physical_supply=physical_supply,
                                      classes=self.head.weight.shape[0]).to(self.head.weight.device)
        self.samples = self.timeouts = self.ties = self.correct = self.argmax_correct = 0
        self.total_time = 0.
        self.wall_seconds = 0.

    def forward(self, model, *args, **kwargs):
        if model.training or not self.head.physical:
            raise ValueError('WTA is currently evaluation-only with a physical analog head')
        captured = []
        handle = self.head.register_forward_hook(lambda module, inputs, output: captured.append(output.detach()))
        try:
            with torch.no_grad():
                output = model(*args, **kwargs)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise ValueError('Expected one analog-classifier call per model forward')
        if captured[0].is_cuda:
            torch.cuda.synchronize(captured[0].device)
        started = time.perf_counter()
        result = self.decoder(captured[0])
        if captured[0].is_cuda:
            torch.cuda.synchronize(captured[0].device)
        self.wall_seconds += time.perf_counter()-started
        return output, result

    def record(self, result, targets, output):
        # Compare using actual head volts, regardless of the model's return
        # structure or any downstream coordinate restoration.
        self.samples += targets.numel()
        self.timeouts += int(result.timed_out.sum())
        self.ties += int((result.candidate_count > 1).sum())
        self.correct += int(result.predicted.eq(targets).sum())
        self.argmax_correct += int(result.argmax_predicted.eq(targets).sum())
        self.total_time += float(result.readout_time.sum())

    def summary(self):
        n = self.samples
        return dict(samples=n, wta_accuracy_percent=100*self.correct/n if n else None,
                    argmax_accuracy_percent=100*self.argmax_correct/n if n else None,
                    timeouts=self.timeouts, simultaneous_winners=self.ties,
                    mean_readout_seconds=self.total_time/n if n else None,
                    assertion_fraction=self.decoder.config.assertion_fraction,
                    max_time_seconds=self.decoder.config.max_time,
                    method=self.decoder.config.method,
                    mode=self.decoder.config.mode, corner=self.decoder.corner,
                    buffer_file=str(self.decoder.buffer_file),
                    buffer_column='Vout_54' if self.decoder.config.mode == 'ideal' else None,
                    hardware=self.decoder.hardware,
                    hardware_seed=getattr(self.decoder, 'hardware_seed', None),
                    histogram_process=(self.decoder.corner.split('_')[0] if self.decoder.corner else None),
                    wta_wall_seconds=self.wall_seconds,
                    supply_voltage=self.decoder.supply,
                    seed=self.decoder.config.seed,
                    configuration=vars(self.decoder.config))

    def report(self):
        print('WTA_RESULT ' + json.dumps(self.summary(), sort_keys=True), flush=True)


def _boolean(value):
    if str(value).lower() not in ('true', 'false', '1', '0'):
        raise ValueError('Expected true or false')
    return str(value).lower() in ('true', '1')


def add_wta_args(parser):
    parser.add_argument('--enable_wta', type=_boolean, default=False)
    for key, value in vars(WTAConfig()).items():
        dtype = str if key in ('method','mode') else int if key in ('max_steps', 'seed') else float
        extra = dict(choices={'method':('euler','dopri5'),'mode':('ideal','nonideal')}[key]) if key in ('method','mode') else {}
        parser.add_argument('--wta_'+key, type=dtype, default=value, **extra)


def wta_cli_args(args):
    """Forward explicitly enabled decoding through existing evaluation wrappers."""
    if not getattr(args, 'enable_wta', False):
        return []
    result = ['--enable_wta', 'true']
    for key, default in vars(WTAConfig()).items():
        value = getattr(args, 'wta_'+key, default)
        if value is not None:
            result.extend(('--wta_'+key, str(value)))
    return result


def make_wta(model, args, trial=0):
    if not getattr(args, 'enable_wta', False):
        return None
    values = {key: getattr(args, 'wta_'+key, default) for key, default in vars(WTAConfig()).items()}
    values['seed'] += trial
    from voltage_rails import metadata, options, resolve_args, corner_rail
    from types import SimpleNamespace
    resolved = resolve_args(SimpleNamespace(
        voltage_rail_mode=getattr(args, 'voltage_rail_mode', None),
        corner_supply_voltages=getattr(args, 'corner_supply_voltages', None)),
        {'voltage_rails': metadata(model)})
    rail_config = dict(mode=resolved.voltage_rail_mode, supplies=resolved.corner_supply_voltages)
    root = model.module if isinstance(model, nn.DataParallel) else model
    network_corner = (options(args, evaluation=True)['network_corner']
                      or getattr(root, '_voltage_rail_corner', None))
    rail = corner_rail(rail_config, network_corner)
    from final_linear import AnalogLinear
    heads = [m for m in model.modules() if isinstance(m, AnalogLinear)]
    if heads and rail is None and not math.isclose(heads[0].v_dd, .6, abs_tol=1e-9, rel_tol=0):
        raise ValueError('WTA requires supported corner rails or fixed v_dd=0.6')
    corner = (network_corner or resolve_evaluation_corner(args)) if values['mode'] == 'nonideal' else None
    return AnalogHeadWTA(model, WTAConfig(**values), corner=corner,
                         physical_supply=None if rail is None else 2*rail)
