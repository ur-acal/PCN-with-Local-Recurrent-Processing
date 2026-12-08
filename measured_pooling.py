import csv
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import load_mc_res_curve_bank, load_mc_res_training_curve_bank


DEFAULT_POOLING_BUFFER_SOURCE = 'hardware_data/mc_45_corners/pooling_buffer_200'


def add_pooling_args(parser):
    """None means inherit checkpoint metadata; fresh/legacy models use resistive."""
    from voltage_rails import add_arguments
    add_arguments(parser)
    for name, options in (
            ('measured_pooling_mode', dict(choices=('resistive', 'buffer'))),
            ('pooling_buffer_source', dict(type=str))):
        if '--' + name not in parser._option_string_actions:
            parser.add_argument('--' + name,
                                default=os.environ.get(name.upper()) or None,
                                **options)


def resolve_pooling_args(args, checkpoint=None, checkpoint_path=None):
    if (checkpoint is None and checkpoint_path is not None
            and any(getattr(args, key, None) is None for key in (
                'measured_pooling_mode', 'pooling_buffer_source',
                'voltage_rail_mode', 'corner_supply_voltages'))):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    from voltage_rails import resolve_args
    resolve_args(args, checkpoint)
    saved = (checkpoint or {}).get('measured_pooling') or {}
    args.measured_pooling_mode = (
        getattr(args, 'measured_pooling_mode', None) or saved.get('mode', 'resistive'))
    args.pooling_buffer_source = (
        getattr(args, 'pooling_buffer_source', None) or saved.get('buffer_source')
        or DEFAULT_POOLING_BUFFER_SOURCE)
    if args.measured_pooling_mode not in ('resistive', 'buffer'):
        raise ValueError('Unknown measured_pooling_mode')
    return args


def pooling_cli_args(args):
    """Only forward explicit settings; omitted values inherit the loaded model."""
    from voltage_rails import cli_args
    result = cli_args(args)
    for key in ('measured_pooling_mode', 'pooling_buffer_source'):
        value = getattr(args, key, None)
        if value is not None:
            result.extend(('--' + key, str(value)))
    return result


def buffer_pooling_options(args, corner=None, evaluation=False):
    if (evaluation and corner is None
            and not getattr(args, 'selection_training_hardware', False)):
        # Reuse the network's existing case label / coupler-file selection,
        # including shared-bank indices. Never introduce a separate pool corner.
        from wta import resolve_evaluation_corner
        # All-bank TC inference has no single corner. Q selection instead
        # follows FT sampling, including its per-forward corner coordinator.
        corner = resolve_evaluation_corner(args, required=False)
    return dict(mode='buffer', buffer_source=getattr(
        args, 'pooling_buffer_source', None) or DEFAULT_POOLING_BUFFER_SOURCE,
        buffer_corner=corner, v_dd=args.v_dd)


def pooling_metadata(model):
    if isinstance(model, nn.DataParallel):
        model = model.module
    return dict(getattr(model, '_measured_pooling_config', None)
                or dict(mode='resistive'))


def _record_pooling(model, mode, source):
    model._measured_pooling_config = dict(mode=mode)
    if mode == 'buffer':
        model._measured_pooling_config['buffer_source'] = str(source)


@lru_cache(maxsize=8)
def _load_pooling_buffer_bank(source):
    """Keep absolute Vin/Vout. Different corners need not share voltage grids."""
    root = Path(source)
    if not root.is_absolute() and not root.exists():
        root = Path(__file__).resolve().parent / root
    expected = {f'{p}_{t}_{v}.csv' for p in ('tt', 'ff', 'ss', 'fs', 'sf')
                for t in (-20, 25, 85) for v in range(3)}
    files = sorted(root.glob('*.csv'))
    if {p.name for p in files} != expected:
        raise ValueError(f'Pooling buffer bank must contain all 45 corners: {root}')
    grids, curves, supplies, mapping = [], [], [], {}
    for path in files:
        match = re.fullmatch(r'(tt|ff|ss|fs|sf)_(-20|25|85)_([012])', path.stem)
        process, temperature, voltage = match.groups()
        supply = (1.176, 1.2, 1.224)[int(voltage)]
        with path.open(newline='') as stream:
            reader = csv.reader(stream)
            if next(reader) != ['Vin', *[f'Vout_{i}' for i in range(1, 101)]]:
                raise ValueError(f'Invalid pooling buffer columns: {path}')
            data = np.asarray(list(reader), dtype=np.float64)
        if (data.ndim != 2 or data.shape[1] != 101 or len(data) < 2
                or not np.isfinite(data).all()
                or not (np.diff(data[:, 0]) > 0).all()
                or abs(data[0, 0]) > 1e-12
                or abs(data[-1, 0] - supply) > 1e-12
                or (np.diff(data[:, 1:], axis=0) < -1e-8).any()
                or (data[:, 1:] < 0).any() or (data[:, 1:] > supply).any()):
            raise ValueError(f'Invalid pooling buffer voltages: {path}')
        corner = f'{process.upper()}_V{voltage}_T{(-20, 25, 85).index(int(temperature))}'
        mapping[corner] = tuple(range(len(curves), len(curves) + 100))
        for column in range(1, 101):
            grids.append(data[:, 0]); curves.append(data[:, column]); supplies.append(supply)
    # Padding supports independently downsampled grids and even differing row counts.
    widths = [len(grid) for grid in grids]
    width = max(widths)
    grid = np.stack([np.pad(x, (0, width-len(x)), constant_values=x[-1]) for x in grids])
    values = np.stack([np.pad(y, (0, width-len(y)), constant_values=y[-1]) for y in curves])
    return (torch.tensor(grid, dtype=torch.float32),
            torch.tensor(values, dtype=torch.float32),
            torch.tensor(widths, dtype=torch.long),
            torch.tensor(supplies, dtype=torch.float32), mapping)


class BufferedAvgPool2d(nn.Module):
    """Ideal average pooling followed by a fixed sampled buffer per output spin."""

    uses_pool_id = True

    def __init__(self, kernel_size=None, stride=None, input_scale=1., *,
                 buffer_source=DEFAULT_POOLING_BUFFER_SOURCE, v_dd=.6,
                 corner=None, seed=None, corner_range='all'):
        super().__init__()
        if not np.isfinite(v_dd) or v_dd <= 0 or input_scale <= 0:
            raise ValueError('Pooling voltage rail and coordinate scale must be positive')
        grid, values, lengths, supplies, mapping = _load_pooling_buffer_bank(str(buffer_source))
        self.kernel_size, self.stride = kernel_size, stride
        self.input_scale, self.v_dd = float(input_scale), float(v_dd)
        self.buffer_source = str(buffer_source)
        self.corner = None if corner is None else str(corner).upper()
        if self.corner is not None and self.corner not in mapping:
            raise ValueError(f'Unknown pooling buffer corner: {corner}')
        for name, tensor in (('buffer_grid', grid), ('buffer_values', values),
                             ('buffer_lengths', lengths), ('buffer_supplies', supplies)):
            self.register_buffer(name, tensor, persistent=False)
        self._ft_corner_curve_indices = mapping
        from utils import _mc_corner_ids
        selected = _mc_corner_ids(corner_range)
        if selected is not None and not set(selected).issubset(mapping):
            raise ValueError('Unknown pooling buffer corner_range')
        self._allowed_curve_indices = (None if selected is None else tuple(
            index for name in selected for index in mapping[name]))
        if self.corner is not None and selected is not None and self.corner not in selected:
            raise ValueError('Selected pooling buffer corner is outside corner_range')
        self._curve_assignments = {}
        self._generator = None if seed is None else torch.Generator().manual_seed(int(seed))
        self.enable_nonideality = True

    def reset_measured_pooling(self):
        self._curve_assignments.clear()

    def _assignment(self, pooled, pool_id):
        key = (pool_id, tuple(pooled.shape[1:]))
        assignment = self._curve_assignments.get(key)
        if assignment is None or self.training:
            sampler = getattr(self, '_ft_corner_coupled_sampler', None)
            allowed = (self._ft_corner_curve_indices[self.corner]
                       if self.corner is not None else self._allowed_curve_indices)
            if sampler is not None and sampler.active_corner is not None:
                if self.corner is not None and self.corner != sampler.active_corner:
                    raise ValueError('Pooling buffer corner conflicts with the FT corner')
                allowed = sampler.allowed_indices(self._ft_corner_curve_indices)
            assignment = torch.randint(
                len(self.buffer_values) if allowed is None else len(allowed),
                pooled.shape[1:], generator=self._generator)
            if allowed is not None:
                assignment = torch.as_tensor(allowed)[assignment]
            self._curve_assignments[key] = assignment
        return assignment.to(pooled.device).reshape(-1)

    def forward(self, x, pool_id=None):
        physical = x * self.input_scale
        kernel = physical.shape[-2:] if self.kernel_size is None else self.kernel_size
        pooled = F.avg_pool2d(physical, kernel, self.stride)
        indices = self._assignment(pooled, pool_id)
        grid = self.buffer_grid[indices].to(pooled)
        values = self.buffer_values[indices].to(pooled)
        supply = self.buffer_supplies[indices].to(pooled)[:, None]
        query = pooled.reshape(pooled.shape[0], -1).t() + supply / 2
        query = torch.minimum(query.clamp_min(0), supply).contiguous()
        interval = torch.searchsorted(grid.contiguous(), query, right=True) - 1
        interval = torch.minimum(interval.clamp_min(0),
                                 (self.buffer_lengths[indices] - 2)[:, None])
        left_x, right_x = grid.gather(1, interval), grid.gather(1, interval + 1)
        left_y, right_y = values.gather(1, interval), values.gather(1, interval + 1)
        output = left_y + (query - left_x) / (right_x - left_x) * (right_y - left_y)
        from voltage_rails import effective_rail
        rail = effective_rail(self.v_dd)
        output = (torch.minimum(output.clamp_min(0), supply) - supply / 2).clamp(-rail, rail)
        return output.t().reshape_as(pooled) / self.input_scale


def _pair(value):
    return value if isinstance(value, tuple) else (value, value)


class GlobalAvgPool2d(nn.Module):
    def forward(self, x):
        return F.avg_pool2d(x, x.size(-1))


class MeasuredAvgPool2d(nn.Module):
    """Average pooling with one sampled curve per channel and pooling window."""

    uses_pool_id = True

    def __init__(self, kernel_size=None, stride=None, input_scale=1.0,
                 curve_path=None, quantity="conductance", curve_indices=None,
                 nominal_R=1.0, seed=None, training_curve_mode=None,
                 corner_range="all", curve_gaussian=None,
                 curve_sharing="per_window", resistance_floor_ohms=None, tc_empirical=False):
        super().__init__()
        if tc_empirical:
            training_curve_mode = None
            quantity = 'conductance'
        self.kernel_size = kernel_size
        self.stride = stride
        self.input_scale = float(input_scale)
        self.nominal_R = float(nominal_R)
        self.curve_sharing = str(curve_sharing).lower()
        from resistance_guard import resistance_floor
        self.resistance_floor_ohms = resistance_floor(resistance_floor_ohms)
        self.training_curve_source = (
            None if training_curve_mode is None else curve_path)
        self.training_curve_mode = training_curve_mode
        self.training_corner_range = corner_range
        if self.curve_sharing not in {"per_window", "per_input"}:
            raise ValueError(
                "curve_sharing must be per_window or per_input.")
        self._curve_assignments = {}
        self._gaussian_curve_samples = {}
        self._generator = None
        if seed is not None:
            self._generator = torch.Generator(device="cpu")
            self._generator.manual_seed(int(seed))

        if curve_path is not None and curve_gaussian is not None:
            raise ValueError(
                "Measured pooling accepts either a curve bank or a Gaussian.")
        self.curve_gaussian = curve_gaussian is not None
        self.enable_nonideality = (
            curve_path is not None or self.curve_gaussian)
        if self.curve_gaussian:
            required = {"v_grid", "mean", "factor", "value_scale", "quantity"}
            missing = required.difference(curve_gaussian)
            if missing:
                raise ValueError(
                    "Measured-pooling Gaussian is missing {}.".format(
                        sorted(missing)))
            self.register_buffer(
                "gaussian_v_grid", curve_gaussian["v_grid"], persistent=False)
            self.register_buffer(
                "gaussian_mean", curve_gaussian["mean"], persistent=False)
            self.register_buffer(
                "gaussian_factor", curve_gaussian["factor"], persistent=False)
            self.gaussian_value_scale = float(curve_gaussian["value_scale"])
            self.gaussian_quantity = str(curve_gaussian["quantity"]).lower()
            self.tc_covariance_path = curve_gaussian.get("tc_covariance_path")
        elif self.enable_nonideality:
            if training_curve_mode is None:
                curve_bank = load_mc_res_curve_bank(
                    curve_path, quantity=quantity, curve_indices=curve_indices)
            else:
                if curve_indices is not None:
                    raise ValueError(
                        "Training curve banks do not accept curve_indices.")
                curve_bank = load_mc_res_training_curve_bank(
                    curve_path, mode=training_curve_mode,
                    corner_range=corner_range, quantity=quantity)
            for name, value in curve_bank.items():
                self.register_buffer(name, value, persistent=False)
            if tc_empirical:
                from data_utils import MC45CornerData
                entries = MC45CornerData.coupler_file_corners(curve_path)
                self._tc_empirical_mapping = {f'{p.upper()}_V{v}_T{t}': e['curve_indices']
                    for (p, v, t), e in entries.items()}

    def _pool_geometry(self, x):
        if self.kernel_size is None:
            kernel_size = x.shape[-2:]
            stride = kernel_size
        else:
            kernel_size = _pair(self.kernel_size)
            stride = kernel_size if self.stride is None else _pair(self.stride)
        output_h = (x.shape[-2] - kernel_size[0]) // stride[0] + 1
        output_w = (x.shape[-1] - kernel_size[1]) // stride[1] + 1
        return kernel_size, stride, output_h, output_w

    def _curve_assignment(self, x, pool_id, kernel_size, output_h, output_w):
        channels = x.shape[1]
        n_inputs = kernel_size[0] * kernel_size[1]
        key = (pool_id, channels, x.shape[-2], x.shape[-1], kernel_size,
               output_h, output_w)
        assignment = self._curve_assignments.get(key)
        if assignment is None or self.training:
            allowed = None
            sampler = getattr(self, "_ft_corner_coupled_sampler", None)
            if sampler is not None:
                allowed = sampler.allowed_indices(
                    self._ft_corner_curve_indices)
            upper = self.v_grid.shape[0] if allowed is None else len(allowed)
            assignment = torch.randint(
                upper,
                (channels, output_h * output_w,
                 1 if self.curve_sharing == "per_window" else n_inputs),
                generator=self._generator)
            if allowed is not None:
                allowed = torch.as_tensor(allowed, dtype=torch.long)
                assignment = allowed[assignment]
            assignment = assignment.to(x.device)
            self._curve_assignments[key] = assignment
        elif assignment.device != x.device:
            assignment = assignment.to(x.device)
            self._curve_assignments[key] = assignment
        return assignment

    def _sample_gaussian_curves(self, x, pool_id, kernel_size,
                                output_h, output_w):
        channels = x.shape[1]
        n_inputs = kernel_size[0] * kernel_size[1]
        key = (pool_id, channels, x.shape[-2], x.shape[-1], kernel_size,
               output_h, output_w)
        curves = self._gaussian_curve_samples.get(key)
        if curves is None or self.training:
            n_groups = channels * output_h * output_w
            if self.curve_sharing == "per_input":
                n_groups *= n_inputs
            n_points = self.gaussian_v_grid.numel()
            eps = torch.randn(
                (n_groups, n_points), generator=self._generator,
                dtype=self.gaussian_mean.dtype)
            eps = eps.to(device=self.gaussian_mean.device)
            from tc_nonidealities import tc_training_corner_factor
            factor = tc_training_corner_factor(self, self.gaussian_factor)
            sampled = self.gaussian_mean + eps @ factor.t()
            sampled = sampled * self.gaussian_value_scale
            from resistance_guard import gaussian_resistance
            curves = gaussian_resistance(sampled, self.gaussian_quantity,
                self.gaussian_value_scale, getattr(self, 'resistance_floor_ohms', None))
            self._gaussian_curve_samples[key] = curves
        elif curves.device != x.device:
            curves = curves.to(x.device)
            self._gaussian_curve_samples[key] = curves
        return curves

    def reset_measured_pooling(self):
        """Clear cached curves before one full-dataset inference run."""
        self._curve_assignments.clear()
        self._gaussian_curve_samples.clear()

    def _interpolate_resistance(self, values, curve_indices):
        grids = self.v_grid.index_select(0, curve_indices)
        lengths = self.lengths.index_select(0, curve_indices)
        last_grid = grids.gather(1, (lengths - 1).unsqueeze(1))
        query = torch.maximum(values, grids[:, :1])
        query = torch.minimum(query, last_grid)
        interval = torch.searchsorted(
            grids.contiguous(), query.contiguous(), right=True) - 1
        interval.clamp_(min=0)
        interval = torch.minimum(interval, (lengths - 2).unsqueeze(1))

        left = self.R_left.index_select(0, curve_indices).gather(1, interval)
        slope = self.R_slope.index_select(0, curve_indices).gather(1, interval)
        v_left = grids.gather(1, interval)
        return left + slope * (query - v_left)

    def _interpolate_gaussian_resistance(self, values, curves):
        grid = self.gaussian_v_grid
        query = torch.maximum(values, grid[:1])
        query = torch.minimum(query, grid[-1:])
        interval = torch.searchsorted(
            grid.contiguous(), query.contiguous(), right=True) - 1
        interval.clamp_(min=0, max=grid.numel() - 2)
        right_interval = interval + 1
        left = curves.gather(1, interval)
        right = curves.gather(1, right_interval)
        v_left = grid[interval]
        v_right = grid[right_interval]
        result = left + (right - left) * (query - v_left) / (v_right - v_left)
        from resistance_guard import guard_resistance
        return guard_resistance(result, getattr(self, 'resistance_floor_ohms', None))

    def forward(self, x, pool_id=None):
        physical_x = x * self.input_scale
        kernel_size, stride, output_h, output_w = self._pool_geometry(
            physical_x)
        if not self.enable_nonideality:
            pooled = F.avg_pool2d(
                physical_x, kernel_size=kernel_size, stride=stride)
            return pooled / self.input_scale

        batch_size, channels = physical_x.shape[:2]
        n_inputs = kernel_size[0] * kernel_size[1]
        patches = F.unfold(
            physical_x, kernel_size=kernel_size, stride=stride)
        patches = patches.view(
            batch_size, channels, n_inputs, output_h * output_w)
        patches = patches.permute(0, 1, 3, 2).contiguous()

        values = patches.reshape(batch_size, -1).t().contiguous()
        interpolation_values = values
        if self.curve_sharing == "per_window":
            n_windows = output_h * output_w
            interpolation_values = values.reshape(
                channels * n_windows, n_inputs * batch_size)

        if self.curve_gaussian:
            curves = self._sample_gaussian_curves(
                physical_x, pool_id, kernel_size, output_h, output_w)
            R_eff = self._interpolate_gaussian_resistance(
                interpolation_values, curves)
        else:
            curve_indices = self._curve_assignment(
                physical_x, pool_id, kernel_size,
                output_h, output_w).reshape(-1)
            R_eff = self._interpolate_resistance(
                interpolation_values, curve_indices)

        if self.curve_sharing == "per_window":
            R_eff = R_eff.reshape(
                channels * n_windows, n_inputs, batch_size)
            R_eff = R_eff.reshape(-1, batch_size)
        alpha = self.nominal_R / R_eff
        pooled = (values * alpha).t().reshape_as(patches).mean(dim=-1)
        pooled = pooled.view(batch_size, channels, output_h, output_w)
        return pooled / self.input_scale


def configure_measured_pooling(model, wrappers, enable_nonideality=False,
                               curve_path=None, quantity="conductance",
                               curve_indices=None, nominal_R=1.0, seed=None,
                               training_curve_mode=None, corner_range="all",
                               curve_gaussian=None, resistance_floor_ohms=None, tc_empirical=False,
                               mode='resistive', buffer_source=DEFAULT_POOLING_BUFFER_SOURCE,
                               buffer_corner=None, v_dd=None):
    """Install physical-domain average pooling without changing ideal scaling."""
    if not wrappers:
        raise ValueError("Measured pooling requires wrapped ODE layers.")
    intermediate_scales = [float(wrapper.out_scale) for wrapper in wrappers[:-1]]
    if any(scale != 1.0 for scale in intermediate_scales):
        raise ValueError(
            "Measured pooling currently requires unit intermediate out_scale.")
    final_out_scale = float(wrappers[-1].out_scale)
    if mode not in ('resistive', 'buffer'):
        raise ValueError('Unknown measured_pooling_mode')
    if mode == 'buffer' and enable_nonideality:
        common = dict(buffer_source=buffer_source, corner=buffer_corner, corner_range=corner_range,
                      v_dd=wrappers[-1].v_dd if v_dd is None else v_dd)
        device = next(model.parameters()).device
        model.global_avg_pool2d = BufferedAvgPool2d(
            input_scale=final_out_scale, seed=seed, **common).to(device)
        if isinstance(model.max_pool2d, (nn.AvgPool2d, MeasuredAvgPool2d, BufferedAvgPool2d)):
            model.max_pool2d = BufferedAvgPool2d(
                kernel_size=model.max_pool2d.kernel_size, stride=model.max_pool2d.stride,
                seed=None if seed is None else int(seed)+1, **common).to(device)
        model.global_avg_pool2d.train(model.training)
        model.max_pool2d.train(model.training)
        _record_pooling(model, mode, buffer_source)
        return model
    curve_path = curve_path if enable_nonideality else None
    curve_gaussian = curve_gaussian if enable_nonideality else None
    _record_pooling(model, 'resistive', None)
    common = {
        "tc_empirical": tc_empirical,
        "curve_path": curve_path,
        "curve_gaussian": curve_gaussian,
        "resistance_floor_ohms": resistance_floor_ohms,
        "quantity": quantity,
        "curve_indices": curve_indices,
        "nominal_R": nominal_R,
        "training_curve_mode": training_curve_mode,
        "corner_range": corner_range,
    }
    device = next(model.parameters()).device

    model.global_avg_pool2d = MeasuredAvgPool2d(
        input_scale=final_out_scale, seed=seed, **common).to(device)
    model.global_avg_pool2d.train(model.training)
    if isinstance(model.max_pool2d, nn.AvgPool2d):
        model.max_pool2d = MeasuredAvgPool2d(
            kernel_size=model.max_pool2d.kernel_size,
            stride=model.max_pool2d.stride,
            seed=None if seed is None else int(seed) + 1,
            **common).to(device)
        model.max_pool2d.train(model.training)
    return model


def configure_feedforward_measured_pooling(
        model, *, enable_nonideality=False, curve_path=None,
        quantity="conductance", nominal_R=1.0, seed=None,
        training_curve_mode=None, corner_range="all", curve_indices=None,
        curve_gaussian=None, resistance_floor_ohms=None, tc_empirical=False,
        mode='resistive', buffer_source=DEFAULT_POOLING_BUFFER_SOURCE,
        buffer_corner=None, v_dd=None):
    """Install measured pooling at feedforward global, main and shortcut pools."""
    from physical_feedforward import iter_physical_blocks

    common = dict(
        tc_empirical=tc_empirical,
        curve_path=curve_path if enable_nonideality else None,
        curve_gaussian=curve_gaussian if enable_nonideality else None,
        resistance_floor_ohms=resistance_floor_ohms,
        quantity=quantity, nominal_R=nominal_R,
        curve_indices=curve_indices,
        training_curve_mode=training_curve_mode,
        corner_range=corner_range)
    _record_pooling(model, 'resistive', None)
    pool_cls = MeasuredAvgPool2d
    if mode not in ('resistive', 'buffer'):
        raise ValueError('Unknown measured_pooling_mode')
    if mode == 'buffer' and enable_nonideality:
        if v_dd is None:
            raise ValueError('Buffered feedforward pooling requires the model voltage rail')
        common = dict(buffer_source=buffer_source, corner=buffer_corner, v_dd=v_dd,
                      corner_range=corner_range)
        pool_cls = BufferedAvgPool2d
        _record_pooling(model, mode, buffer_source)
    if not isinstance(getattr(model, "global_pool", None), nn.AdaptiveAvgPool2d):
        raise TypeError("Expected model.global_pool to be AdaptiveAvgPool2d.")
    final_scale = float(getattr(model, "_physical_state_scale", 1.0))
    if getattr(model, 'states_are_physical', False):
        final_scale = 1.
    model.global_pool = pool_cls(
        input_scale=final_scale, seed=seed, **common)
    pool_index = 1
    for block in iter_physical_blocks(model):
        post_add_pool = getattr(block, "post_add_pool", None)
        if isinstance(post_add_pool, nn.AvgPool2d):
            block.post_add_pool = pool_cls(
                kernel_size=post_add_pool.kernel_size,
                stride=post_add_pool.stride,
                seed=None if seed is None else int(seed) + pool_index,
                **common)
            pool_index += 1
        if isinstance(block.main_downsample, nn.AvgPool2d):
            pool = block.main_downsample
            block.main_downsample = pool_cls(
                kernel_size=pool.kernel_size, stride=pool.stride,
                seed=None if seed is None else int(seed) + pool_index,
                **common)
            pool_index += 1
        shortcut_pool = getattr(block.shortcut, "pool", None)
        if isinstance(shortcut_pool, nn.AvgPool2d):
            block.shortcut.pool = pool_cls(
                kernel_size=shortcut_pool.kernel_size,
                stride=shortcut_pool.stride,
                seed=None if seed is None else int(seed) + pool_index,
                **common)
            pool_index += 1
    return model


def configure_pcn_pooling_from_args(model, wrappers, args, seed=None, curve_indices=None):
    """Shared by ordinary, test-only and trajectory evaluation paths."""
    if not args.enable_measured_pooling:
        return model
    if getattr(args, 'measured_pooling_mode', None) == 'buffer':
        return configure_measured_pooling(model, wrappers, enable_nonideality=True,
            seed=seed, corner_range=args.nonlinear_R_corner_range,
            **buffer_pooling_options(args, evaluation=True))
    source = (args.measured_pooling_curve_path
              if args.tc_nonidealities else args.nonlinear_R_table)
    gaussian = None
    if not args.tc_nonidealities and args.nonlinear_R_curve_sampling == 'multivariate_gaussian':
        source = None
        gaussian = next((wrapper.nonlinear_R_curve_gaussian for wrapper in wrappers
                         if wrapper.nonlinear_R_curve_gaussian is not None), None)
        if gaussian is None:
            raise ValueError('Gaussian measured pooling requires nonlinear-R Gaussian sampling')
    options = dict(curve_path=source, curve_gaussian=gaussian, nominal_R=args.R,
                   resistance_floor_ohms=args.resistance_floor_ohms)
    if args.tc_nonidealities:
        from tc_cli import pooling_options
        options = pooling_options(args, wrappers)
    return configure_measured_pooling(model, wrappers, enable_nonideality=True,
        **options, quantity=args.nonlinear_R_mc_quantity, seed=seed,
        curve_indices=curve_indices,
        training_curve_mode=(args.nonlinear_R_train_mode
            if args.nonlinear_R_train_mode != 'none' else
            ('exact_curve' if args.tc_nonidealities else None)),
        corner_range=args.nonlinear_R_corner_range)
