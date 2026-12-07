# ODE based WTA design 1 specification

Decisions updated 2026-12-01. Scope: Design 1, No feedback, as a standalone
module attached to a loaded model with a physical analog final linear head.
Nominal and nonideal WTA are implemented as opt-in evaluation decoders in
`wta.py`. Nonideal WTA inherits the network's selected PVT corner. Existing
commands remain WTA-disabled unless explicitly enabled; enabled WTA defaults
to nominal mode and a configurable 5 ns deadline.

Sources:

- Local reference: `WTA_Three_Design_ode.docx` (equations and parameter tables).
- Local reference: `Voltage Mode Winner-Take-All Circuit_Derivation.docx`.
- [Buffer curves](../hardware_data/mc_45_corners/wta/Buffer/).
- [Parameter histograms](../hardware_data/mc_45_corners/wta/histogram_bins.xlsx), sheet `in`.

The DOCX references live in `hardware_data/mc_45_corners/wta/` and are ignored
by Git. Their equations and decisions are transcribed below; runtime code and
tests use the versioned CSV/XLSX data, not the DOCX files.

## Nominal equations

For \(k=1,\ldots,N\), retain the original DOCX notation and Mref denominator.

### Input voltages and branch currents

\[
V_k=v_k+0.6\,\mathrm V,
\qquad v_k\in[-0.6,0.6]\,\mathrm V,
\qquad V_k\in[0,1.2]\,\mathrm V.
\]

\[
I_k=I_0\left(\frac WL\right)_1
\exp\!\left(\frac{V_k-V_C}{nU_T}\right).
\]

### Voltage ODEs

\[
C_C\frac{dV_C}{dt}=\sum_{j=1}^{N}I_j-I_c.
\]

\[
C_{x,k}\frac{dV_{x,k}}{dt}
=gI_k-I_m
\frac{1+\lambda_4V_{x,k}}
     {1+\lambda_{\mathrm{ref}}V_{\mathrm{REF}}}.
\]

Do not use the DOCX simplification \(\lambda_{\mathrm{ref}}=0\).
\(V_k\) is a held input during the WTA solve, not an additional ODE state.
Reset all dynamic states before each input:

\[
V_C(0)=0,\qquad V_{x,k}(0)=0\quad(k=1,\ldots,N).
\]

### Channel count and common node capacitance

The DOCX note after the complete parameter table supplies the approximation

\[
C_C(N)\approx\frac{N}{3}C_C(3),
\qquad C_C(3)=1.7\,\mathrm{fF}.
\]

\[
C_C(10)\approx5.6667\,\mathrm{fF},
\qquad C_C(100)\approx56.6667\,\mathrm{fF}.
\]

There is one common node connected to all \(N\) branches; this rule approximates
its total capacitance as increasing with the number of branches. It changes
\(C_C\) in the common-node ODE, not \(C_{x,k}\).
Use this agreed nominal scaling rule; each \(C_{x,k}\) remains 2.6 fF.

### Per step boundary projection

After each numerical integration step, project the updated states:

\[
V_C^{\mathrm{new}}=\operatorname{clip}(\widehat V_C,0,V_{DD}),
\qquad
V_{x,k}^{\mathrm{new}}=\operatorname{clip}(\widehat V_{x,k},0,V_{DD}).
\]

Here \(\widehat V\) is the tentative integrator result. This agreed projection
is an added bounded-model approximation, not a term in the source ODE.

### Buffer output

The DOCX ideal relation is retained as the reference:

\[
V_{o,k}=V_{DD}H(V_{x,k}-V_{sw})
=\begin{cases}
0,&V_{x,k}<V_{sw},\\
V_{DD},&V_{x,k}>V_{sw}.
\end{cases}
\]

The chosen implementation path uses a measured buffer transfer curve:

\[
V_{o,k}=B_k(V_{x,k}).
\]

\(B_k\) returns volts directly: no extra multiplication by \(V_{DD}\), and no
extra threshold shift or sampled \(V_{sw}\). The nominal case will reuse one
selected typical TT V1 T1 curve for every channel: `Buffer/tt_25_1.csv`,
column `Vout_54`, the full-curve L1 medoid defined below.

### Winner decoding

Make the buffer-output assertion fraction configurable as
`wta_assertion_fraction`, denoted \(\eta\), with \(0<\eta<1\):

\[
\text{channel }k\text{ is asserted}\quad\Longleftrightarrow\quad
B_k(V_{x,k})\ge\eta V_{DD}.
\]

Use the selected buffer corner's supply for \(V_{DD}\). Half supply is the
switching-point convention, not a required assertion threshold; for example,
\(\eta=0.9\) requires 90% of supply. Default to **\(\eta=0.7\)**, meaning
70% of the buffer supply, or 0.84 V for the nominal 1.2 V supply.
Do not introduce a separate configurable buffer-input threshold. Its
corresponding crossing is determined by the selected transfer curve.
The CLI option is `--wta_assertion_fraction`; this is a dimensionless fraction,
not volts and not an independently selected buffer-input threshold.

After each ODE step, evaluate the buffer outputs and detect the earliest
assertion. Stop the solve for that input at the first assertion, locating the
crossing within the numerical step rather than treating all step-end assertions
as simultaneous. The configurable maximum duration defaults to **5 ns**.
If no channel asserts by that deadline, use the random fallback below. Buffer
evaluation is readout only and does not feed back into either voltage ODE.

Let \(A\) be the set of asserted channels under the readout rule, and let
\(\widehat y\) be the predicted class:

\[
\widehat y\sim
\begin{cases}
\operatorname{Uniform}(\{1,\ldots,N\}),&|A|=0,\\
\operatorname{Uniform}(A),&|A|\ge1.
\end{cases}
\]

For a single asserted channel, selection is deterministic. Equality counts as
asserted. Random fallback is not a fallback to classifier `argmax`.

Across all 45 buffer CSVs and 4500 curves, the largest input voltage at the
first 90%-of-supply crossing is approximately **0.691285494 V**, from
`Buffer/sf_85_2.csv`, column `Vout_46` (SF V2 T2). Its supply is 1.224 V,
so the corresponding output threshold is 1.1016 V. The crossing is linearly
interpolated between the supplied input-grid points; no extrapolation is used.

## Variables and nominal parameters

All ODE calculations use physical volts, amperes, farads, and seconds.

| Symbol | Definition | Nominal value or role |
|---|---|---|
| \(N\) | Number of classes and WTA channels | 10 or 100; one branch per class |
| \(k,j\) | Channel indices | \(1,\ldots,N\) |
| \(v_k\) | Signed physical analog-head output before loss-logit restoration | Input to the \(+0.6\,\mathrm V\) conversion |
| \(V_k\) | Applied WTA input voltage | Held constant during a solve |
| \(V_C\) | Shared source-node state | One per input; reset to 0 V |
| \(V_{x,k}\) | Comparison-node state | One per class; reset to 0 V |
| \(V_{o,k}\) | Buffered channel output | \(B_k(V_{x,k})\) |
| \(I_k\) | M1 branch current | Calculated from the input-current equation |
| \(V_{DD}\) | WTA supply | \(1.200\,\mathrm V\); distinct from the PCN's signed-rail magnitude |
| \(I_c\) | Shared common-node sink current | \(2.000\,\mu\mathrm A\) |
| \(I_m\) | Physical Mref reference current | \(0.980\,\mu\mathrm A\) |
| \(I_0\) | Subthreshold current per unit \(W/L\) | \(1.1\,\mathrm{pA}\), source starting value |
| \((W/L)_1\) | Input transistor geometry ratio | \(5.83333\); \(W_1=0.875\,\mu\mathrm m\), \(L_1=0.150\,\mu\mathrm m\) |
| \(n\) | Subthreshold slope factor | 1.6, source starting value |
| \(U_T\) | Thermal voltage | \(25.6926\,\mathrm{mV}\) |
| \(nU_T\) | Subthreshold voltage scale | \(41.1081\,\mathrm{mV}\), as rounded in the DOCX |
| \(g\) | Effective M2/M3 current-mirror gain multiplying \(I_k\) | 1.1, source starting value |
| \(\lambda_4\) | M4 channel-length-modulation coefficient | \(2.696537\,\mathrm V^{-1}\) |
| \(\lambda_{\mathrm{ref}}\) | Mref channel-length-modulation coefficient | \(2.696537\,\mathrm V^{-1}\) |
| \(V_{\mathrm{REF}}\) | Shared Mref gate/drain bias | \(0.467928\,\mathrm V\) |
| \(C_{x,k}\) | Comparison-node capacitance | \(2.6\,\mathrm{fF}\), source starting value |
| \(C_C\) | Total shared source-node capacitance | Source specifies \(1.7\,\mathrm{fF}\) for three inputs; scaling above |
| \(V_{sw}\) | Ideal-buffer reference switching voltage | \(0.618603945\,\mathrm V\); selection reference only when using measured \(B_k\) |
| \(C_L\) | Buffer output load in the source table | \(1.0\,\mathrm{pF}\); not a state in the instantaneous-buffer model |

## Agreed nominal behavior

| Item | Decision |
|---|---|
| Application scope | First test as a standalone module attached to a loaded physical analog-head model. FT and validation inside FT are out of scope now. |
| Future training switch | Later, an option may enable WTA during training; when enabled, validation inside FT must also use WTA. Training-through-WTA gradient/loss behavior is not yet specified. |
| Input conversion | Use \(V_k=v_k+0.6\,\mathrm V\), with no additional gain or normalization, in the absolute \([0,1.2]\,\mathrm V\) domain. Do not use logits restored by dividing by \(q\). |
| Initial states | Reset \(V_C\) and every \(V_{x,k}\) to 0 V for each input. |
| Boundary handling | Clamp both dynamic states to \([0,V_{DD}]\) after every integration step. |
| Nominal parameters | Use the No-feedback table unchanged, including entries marked starting values, retaining the Mref denominator and using the agreed nominal \(N/3\) common-capacitance scaling. |
| Nominal buffer | Use `Buffer/tt_25_1.csv`, column `Vout_54`, the full-curve L1 medoid, identically for all classes. No WTA parameter or curve variation in the nominal case. |
| Assertion | Configurable buffer-output fraction, default 0.7: \(B_k(V_{x,k})\ge0.7V_{DD}\). Equality counts as asserted. No separate buffer-input threshold. |
| Readout | Stop at the first assertion for each input; configurable maximum duration, default 5 ns. The earlier completed nominal trials explicitly used 10 ns. |
| Winner decoding | Randomly choose among simultaneous first winners; if none asserts by the deadline, randomly choose among all classes. |
| Metrics | Report WTA top-1; omit WTA top-5. Keep the existing classifier-based validation-loss computation unchanged. |
| Loss terminology | `argmax` selects a class; it does not calculate validation loss. Existing CE/loss uses the original classifier outputs through the existing `logits_for_loss` path, not WTA outputs or a class index. |

The source only reports input tests around \(0.6\pm0.2\,\mathrm V\); accepting
the full \([0,1.2]\,\mathrm V\) interface does not establish circuit accuracy
across that full range.

## Typical nominal buffer candidates

Corner convention: process TT, voltage index V1, temperature index T1 means
`Buffer/tt_25_1.csv`. Temperature \(-20\) is T0, \(25\) is T1, and \(85\) is T2;
filename suffixes 0/1/2 mean V0/V1/V2.

For each curve \(B_r\), define its switching voltage by linear interpolation:

\[
B_r(V_{sw,r})=\frac{V_{DD}}2=0.6\,\mathrm V.
\]

Using the DOCX switching voltage as the selection target gives

\[
r_{\mathrm{threshold}}=\arg\min_r
\left|V_{sw,r}-0.618603945\,\mathrm V\right|.
\]

An alternative definition of typical is the full-curve L1 medoid. For the
\(M=1000\) common input-grid points \(u_\ell\), define

\[
d_{rs}=\frac1M\sum_{\ell=1}^{M}
\left|B_r(u_\ell)-B_s(u_\ell)\right|,
\qquad r_{\mathrm{medoid}}=\arg\min_r\sum_{s\ne r}d_{rs}.
\]

| Criterion | CSV column | Interpolated switching voltage | Difference from DOCX target |
|---|---|---|---|
| Closest switching voltage to DOCX | `Vout_99` | 0.618633011456 V | +0.029066 mV |
| Full-curve L1 medoid | `Vout_54` | 0.619454875202 V | +0.850930 mV |

The agreed nominal choice is **`Vout_54`**, the population-central curve under
the stated full-curve distance. `Vout_99` is retained only as the comparison
candidate closest to the DOCX switching voltage. Matching a switching voltage
does not also match transition width. Do not shift the selected curve or
replace its shape by an ideal step. The half-supply crossing above describes
the curve; the winner criterion uses the configurable output fraction,
defaulting to 70%.

### Buffer storage and downsampling

- Runtime CSV paths, all 100 curve IDs per corner, and the pinned nominal
  `Vout_54` are unchanged. The 45 versioned CSVs retain **150 native rows**
  each instead of 1000, with unchanged numeric strings and endpoints.
- Selection is adaptive per file: preserve both endpoints, then repeatedly
  retain the native row with the largest linear-interpolation error across
  all 100 curves. Uniform 150-row selection is unsuitable for sharp buffers.
- CSV storage falls from 72,144,868 to 10,790,431 bytes (about 69 to 10.3 MiB).
  The manifest adds approximately 174 KiB.
- Against full-resolution piecewise-linear interpolation, the largest buffer
  output error is **0.677 microvolt** across all 4500 curves. Interpolated
  input crossings at 50%, 60%, 70%, 80%, and 90% of supply are unchanged.
  These error checks do not by themselves establish full-dataset accuracy.
- `Buffer/downsampling_manifest.json` records source/output SHA-256 hashes,
  original grids, retained row indices, and per-file fidelity measurements.
  Full-resolution originals remain locally in ignored `Buffer_raw/` and are
  not a runtime dependency.
- The nominal medoid definition above still refers to the original 1000-point
  grid. Do not redefine its distance using an unweighted average over adaptive
  knots. The regression reconstructs that original grid from the manifest;
  it still selects `Vout_54`.
- Rebuild with the existing `diagnostic_scripts/downsample_coupler_bank.py`
  using `--kind wta-buffer --points 150`; see the diagnostic README. No WTA
  equations, solver settings, sampling rules, or launcher arguments change.

## Implementation and use

`NoFeedbackWTA` in `wta.py` accepts signed physical voltages shaped
`[batch, classes]`, derives the channel count from that shape, and returns
predictions, per-input readout times, timeout flags, simultaneous-candidate
counts and the terminal states `[V_C, V_x,1, ..., V_x,N]`.

`AnalogHeadWTA` locates the single `AnalogLinear` classifier by module type,
independently of its attribute name or model architecture. A temporary forward
hook captures its raw physical volts during the existing model forward; the
model is not run a second time. The hook is removed even if the forward fails.
Model weights, output tensors, checkpoint format and loss-logit restoration are
unchanged. Digital heads and nonphysical pretraining heads are rejected.
Nominal mode rejects signed outputs outside the agreed voltage range rather
than automatically normalizing them; roundoff within 0.1 microvolt of a rail
is clipped. Nonideal mode applies the agreed supply-dependent offset and
input clipping without additional gain.

The decoder is supported by `ode_inference.py` (ordinary and expanded
evaluation) and `baseline/evaluate_physical_feedforward_cifar.py`. The Python
MC45 drivers forward the same opt-in options. Existing shell training/pipeline
commands do not automatically enable WTA. WTA is not used in training, FT
validation, trajectory export, or BN recalibration. In MC45 evaluation,
upstream model nonidealities follow their existing settings. In nominal mode,
WTA parameters and the TT V1 T1 buffer remain fixed across corners. In
nonideal mode, WTA uses that same network corner's buffer bank/supply and the
matching process histogram, shared across that process's V/T levels.

Append these options to an existing compatible Python evaluation command:

```bash
--enable_wta true --wta_method dopri5 \
--wta_assertion_fraction 0.7 --wta_max_time 5e-9
```

| Option | Default | Meaning |
|---|---|---|
| `--enable_wta` | `false` | Replace prediction selection only when explicitly enabled. |
| `--wta_mode` | `ideal` | `ideal` preserves nominal hardware; `nonideal` samples the agreed corner-matched hardware once per trial. |
| `--wta_assertion_fraction` | `0.7` | Buffer-output threshold divided by the buffer supply. |
| `--wta_max_time` | `5e-9` | Per-input deadline in seconds. Pass `10e-9` explicitly to reproduce the earlier nominal deadline. |
| `--wta_method` | `dopri5` | Existing Dopri5 or Euler numerical stages. No RK2. |
| `--wta_step_size` | Unspecified | Required Euler step size; optional Dopri5 initial step, in seconds. |
| `--wta_max_step` | `5e-11` | Upper bound on either method's accepted step, in seconds. |
| `--wta_rtol` | `1e-6` | Dopri5 relative tolerance. |
| `--wta_atol` | `1e-9` | Dopri5 absolute voltage tolerance. |
| `--wta_event_tol` | `1e-15` | Numerical first-crossing simultaneity tolerance, in seconds. |
| `--wta_max_steps` | `100000` | Maximum attempted steps; exceeding it raises an error, not a random prediction. |
| `--wta_seed` | `0` | Private WTA tie/fallback RNG; existing model/data/hardware RNG streams are untouched. |

For Euler, replace `--wta_method dopri5` with
`--wta_method euler --wta_step_size <seconds>`. Its effective step is capped by
`wta_max_step` and the remaining time. Fixed-step Euler must be checked under
step refinement; zero-state initialization can create a very fast transient.
WTA seeds advance per trial in the evaluators. With WTA enabled, the requested
trial count is retained even when all upstream stochastic nonidealities are
disabled (`--noisy_trials` for direct PCN evaluation, `--n_trials` for MC45
drivers and feedforward evaluation).

### Nonideal execution

Append `--enable_wta true --wta_mode nonideal` to a compatible Python MC45
driver command. Use the existing `--corner_ids` selection (or `CORNER_IDS` in
the shell launcher); WTA automatically inherits each selected network corner.
There is no separate WTA corner argument. PCN evaluation retains its existing
corner label, and feedforward evaluation supplies the corner-specific coupler
filename, including legacy process aliases. For a shared 45-corner CSV, the
existing curve-index selection identifies its corner. Standalone evaluation
uses the same existing context. Missing or ambiguous corner selections and
conflicting labels/filenames raise errors rather than silently selecting TT.
ReLU curve overrides do not redefine the shared evaluation corner.

For example, network corner `FS_V0_T0` selects WTA
`Buffer/fs_-20_0.csv`, FS parameter histograms and the 1.176 V WTA supply.
The WTA absolute supply is not the PCN's signed-rail magnitude.

The workbook and buffer banks are cached after reading. The seven used
parameter histograms are converted to SI units before count-weighted,
uniform-within-bin sampling. `Vsw_V` is not separately sampled. Per-class and
shared parameters follow the table below, and the buffer curves are selected
with replacement. Hardware values are fixed across all batch items, forwards
and integration steps in a trial. A separate private hardware RNG, derived
from the existing WTA seed, leaves the model RNG and tie/fallback RNG untouched.
The same seed/corner/class count gives identical hardware for 5 ns/10 ns pairs.

`WTA_RESULT` records the actual corner, process histogram, supply, seed,
hardware seed, all sampled SI parameters and buffer-column assignments, WTA
and same-forward argmax accuracy, timeouts, simultaneous winners and WTA-only
wall-clock seconds. CUDA timing synchronizes around the decoder; concurrent
GPU work can affect wall time. No sampled WTA hardware is attached to the
model or its checkpoint.

### Solver reuse and event handling

The local driver obtains the existing `ProjEuler` or `ProjDopri5` instance
through `TorchDiffEqPack.odesolve(return_solver=True)`. It reuses its numerical
stages, Dopri5 error controller and accepted-state projection helper. The
shared solver classes and their TC behavior are not modified. WTA's own
accepted-step loop supplies event handling and per-input stopping, which the
existing high-level solver interface does not provide.

Time is internally represented in nanoseconds with `dV/dt_ns = 1e-9*dV/dt_s`;
physical voltages and parameters are unchanged. Euler uses linear dense
output; Dopri5 reuses the solver's polynomial coefficients, evaluated in
float64 with the constant-derivative identity enforced to avoid float32
coefficient roundoff. Eight subintervals bracket crossings before bisection;
step-size/tolerance convergence is still required for fast transients.

Finished inputs keep their event states while other batch inputs continue.
Every evaluation prints a `WTA_RESULT` JSON line containing WTA and argmax
accuracy, timeout and simultaneous-winner counts, average readout time and
the selected WTA configuration. Normal trial accuracy is WTA accuracy when
enabled. Use separate result directories for WTA and ordinary argmax runs.

### Validation

- `tests/test_wta.py`: equations including the Mref denominator, capacitance
  scaling, selected-buffer medoid and interpolation, Euler/Dopri5 projection,
  first crossings within a step, ties, deadlines, private RNG, class counts,
  invalid inputs, batch/class permutation checks and CPU/CUDA agreement.
- Nonideal additions in the same test file: all 45 corner banks, real XLSX
  units/counts, count-weighted uniform sampling, per-class interpolation,
  process reuse across V/T, independent SciPy reference for winner and
  timeout cases, fixed hardware across forwards, paired deadlines, shared
  corner forwarding and mismatch rejection.
- Independent SciPy DOP853 reference and tighter-tolerance Dopri5 comparisons;
  Euler step refinement against Dopri5.
- Existing `tests/test_final_linear.py` extended with checkpoint reload and
  real PCN toggle/one-state TC/two-state TC and feedforward TC/toggle forwards.
- GPU smoke check on the existing trained C36-to-72 15-layer analog-head baked
  last checkpoint `C100_pcn36_cas1022_analog_MC45_20261101`: eight saved inputs,
  deterministic upstream setup. Raw outputs were bit-for-bit unchanged, all
  eight WTA predictions matched argmax, and neither ties nor timeouts occurred.
  Both accuracies were 4/8; this is a wiring check, not a full MC45 benchmark.

## Nonideality equations and data mapping

Per channel means per class: a 100-class WTA has 100 branch parameter sets and
100 assigned buffer curves. Extend the original symbols with a channel index
only for the agreed independently varying branch parameters:

Use the selected WTA supply for input conversion, without additional gain:

\[
V_k=\operatorname{clip}\!\left(v_k+\frac{V_{DD}}2,0,V_{DD}\right).
\]

Clamp both dynamic states to the same \([0,V_{DD}]\) bounds after each step.
At the nominal 1.2 V supply, this retains the agreed \(+0.6\) V conversion.

\[
I_k=I_0\left(\frac WL\right)_1
\exp\!\left(\frac{V_k-V_C}{(nU_T)_k}\right),
\qquad
C_C\frac{dV_C}{dt}=\sum_{j=1}^{N}I_j-I_c.
\]

\[
C_{x,k}\frac{dV_{x,k}}{dt}
=g_kI_k-I_m
\frac{1+\lambda_{4,k}V_{x,k}}
     {1+\lambda_{\mathrm{ref}}V_{\mathrm{REF}}},
\qquad
V_{o,k}=B_{p,r_k}(V_{x,k}).
\]

Here \(p\) is a PVT corner and \(r_k\) is a measured buffer-curve index.
The same per-step projection applies. Sampled parameters are fixed hardware
values, not quantities resampled as the node voltages evolve.

| Data field | Equation variable | Granularity and treatment |
|---|---|---|
| `nUT_V` | \((nU_T)_k\) | Independently per class; bins are mV, divide by 1000 to obtain V. Do not independently sample \(n\) or \(U_T\) again. |
| `g_ode_effective` | \(g_k\) | Directly the multiplier of \(I_k\) in the comparison-node ODE, independently per class. No alternative variable mapping is selected. |
| `lambda4_local_per_V` | \(\lambda_{4,k}\) | Direct mapping in \(\mathrm V^{-1}\), independently per class. No normalized-slope conversion. |
| `lambda_ref_local_per_V` | \(\lambda_{\mathrm{ref}}\) | Direct mapping in \(\mathrm V^{-1}\); one shared Mref draw. |
| `Cx_F` | \(C_{x,k}\) | Independently per class; bins are fF, multiply by \(10^{-15}\). |
| `Cc_F` | \(C_C\) | One shared-node draw from the confirmed 100-class histogram, scaled by \(N/100\) for an \(N\)-class WTA. Bins are fF; convert to F. |
| `VREF_V` | \(V_{\mathrm{REF}}\) | One shared reference-bias draw in V. |
| Buffer CSV `Vin`, `Vout_1` through `Vout_100` | \(B_{p,r_k}\) | One assigned measured transfer curve per class; input and output are already V. |
| `Vsw_V` | Reference \(V_{sw}\) distribution | Not additionally sampled when full measured buffer curves are used. |

Histogram bin probabilities are \(p_b=\mathrm{count}_b/\sum_a\mathrm{count}_a\).
For each hardware draw, select a bin using those probabilities, then sample
uniformly between its `lower` and `upper` bounds and convert to SI units.
Zero-count bins have zero selection probability. Do not select rows uniformly
or force values to bin midpoints. This reconstructs the recorded histogram in
expectation; the original within-bin measurements are unavailable.
All recorded subtraction offsets are zero.

### Agreed sampling and ideal components

| Item | Decision |
|---|---|
| Channel variation | Independent draws per class for \((nU_T)_k,g_k,\lambda_{4,k},C_{x,k}\), and a buffer curve assignment per class. |
| PVT conditioning | Use the selected PVT corner's buffer bank. For the other parameters, use its matching TT/FF/SS/FS/SF process histogram; reuse that process distribution across voltage and temperature corners as the agreed approximation. |
| Extraction provenance | The supplied histograms are confirmed to apply to Design 1 No Feedback; use them directly with the agreed variable mapping and process-conditioned approximation. |
| Common capacitance scaling | The collaborator confirmed that `Cc_F` was extracted with 100 channels/classes. Draw \(C_C^{(100)}\) once, then use \(C_C(N)=(N/100)C_C^{(100)}\), retaining the previously agreed linear channel-count approximation. Do not multiply these samples by \(N/3\). The nominal model's separate \((N/3)\times1.7\,\mathrm{fF}\) rule remains unchanged. |
| Supply-dependent voltages | Resolved: use \(V_k=\operatorname{clip}(v_k+V_{DD}/2,0,V_{DD})\), with no additional gain. Clamp both \(V_C\) and \(V_{x,k}\) to the selected WTA supply range \([0,V_{DD}]\) after each integration step. |
| Buffer sampling | Independently sample one buffer curve per class with replacement from the selected corner, as for PCN coupler curves. Different classes may receive the same curve. Hold each assignment fixed for the evaluation lifecycle below. |
| Histogram sampling | Resolved: choose an interval with probability proportional to its measurement count, then sample uniformly inside the chosen interval. Each hardware-parameter draw is independent and follows the lifecycle below; this introduces no temporal noise. |
| Shared circuitry | One \(C_C\), \(V_{\mathrm{REF}}\), and \(\lambda_{\mathrm{ref}}\) per WTA instance. \(I_c\) and \(I_m\) are also shared, but remain nominal. |
| Correlations | Ignore correlations between parameters, between classes, and with buffer curves for this initial model. |
| Sampling lifecycle | Follow the agreed expanded-evaluation convention: hold all hardware draws and assignments fixed across one complete evaluation trial, all inputs, and every ODE step; redraw for the next trial. No redraw per input or solver call. Reuse the existing WTA seed/trial interface for reproducibility rather than introducing another user choice. |
| Temporal effects | No WTA temporal noise or buffer propagation-delay model initially. |
| \(I_0\) | Remains ideal at 1.1 pA; no supplied distribution. |
| \(I_c\) | Remains ideal at 2.000 µA; spreadsheet row 3125 is only `Ic_source_A(2ua)`, not distribution data. |
| \(I_m\) | Remains ideal at 0.980 µA; spreadsheet row 3126 is only `Im_source_A(0.98 ua)`, not distribution data. |
| Input geometry | \((W/L)_1\), \(W_1\), and \(L_1\) remain ideal at their source nominal values; no supplied variation distribution. |
| Additional device mismatch | No separate M4/Mref gate-controlled-current-factor mismatch beyond the supplied coefficient model, and no additional unprovided device effects. |
| Output load dynamics | The table's \(C_L\) is not integrated; the measured buffer is a static transfer function. |
| Other designs | No Mf, feedback resistors, or divider feedback from Designs 2 or 3. |

### Extraction labels and their meaning

The variable mapping above is fixed. Extraction conditions affect whether the
sampled numbers represent the intended circuit and corner, not which symbol a
named column maps to.

| Histogram field | Recorded extraction bias | Meaning |
|---|---|---|
| `nUT_V`, `g_ode_effective` | `Clear winner, challenger 0` | One designated branch was characterized under a clear-winner input condition. Its distribution is being reused per class by agreement. |
| `lambda4_local_per_V` | `Clamped Vx = VDD/2, all channels` | During parameter extraction, the comparison node was held at half supply. This is not a constraint \(V_{x,k}=V_{DD}/2\) during the WTA solve. |
| `Cx_F` | `Clear winner, all channels` | Comparison-node capacitances were characterized at that bias. |
| `Cc_F` | `Clear-winner common node` | Total common-node capacitance was characterized at that bias with 100 channels/classes, as confirmed by the collaborator. |
| `lambda_ref_local_per_V` | `Clear-winner reference branch` | Reference-device coefficient characterized at that bias. |
| `VREF_V` | `Mref diode node BREF` | Shared reference-bias voltage. |

These histograms are scalar parameter distributions, not voltage-dependent
functions. Keep sampled parameters constant for the agreed evaluation lifecycle.
No voltage-dependent replacement or per-step parameter resampling is proposed.
The extraction labels limit physical accuracy away from the characterization
bias, but do not make the agreed direct mapping ambiguous.

## Clarification status

The modeling and sampling clarifications for the initial nominal and nonideal
Design 1 implementation are resolved and implemented. Numerical convergence
checks preserve the agreed initial states, clamping, and first-winner readout
rule. The targeted WTA, head, TC/toggle, MC45 and feedforward suite passed
304 tests after this implementation. Replaying the saved real PCN96 batches
in nominal mode at explicit 10 ns reproduced their prior saved predictions.

The requested four-model, two-corner comparison at both 10 ns and 5 ns writes
its 16 full-trial results to
[summary.csv](../results/nonideal_wta_cas1022_analog_2corners_1trial_20261201/summary.csv).
Each trial uses all 10,000 test images. Paired hardware equality is recorded in
[paired_hardware_checks.json](../results/nonideal_wta_cas1022_analog_2corners_1trial_20261201/paired_hardware_checks.json).

The workbook has 65 bins for each of eight parameter fields in `TT`, `FF`,
`SS`, `FS`, `SF`, and pooled `ALL` groups. `ALL` is an aggregate, not a sixth
physical process corner. There are no separate temperature/supply columns or
joint sample identifiers. The buffer bank has 45 files, each with 1000 input
points and 100 transfer curves; its supplies are 1.176/1.200/1.224 V.

For `Cc_F`, the count-weighted bin-midpoint estimate of the TT mean is
51.2258 fF for the confirmed 100-class extraction. This corresponds to a
shared-node contribution of 0.51226 fF per class, about 9.60% below the nominal
\(1.7/3=0.56667\) fF per class. They roughly agree in magnitude. Under the
agreed linear scaling, the TT mean for 10 classes is approximately 5.12258 fF.
This comparison concerns \(C_C/N\), not the separate branch capacitance
\(C_{x,k}\). The bin-midpoint mean is a summary estimate; hardware draws use
the agreed uniform-within-bin sampling, not midpoint sampling.
