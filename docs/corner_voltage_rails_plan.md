# Corner voltage rails: implementation plan and agreed contract

Pinned 2026-12-07 from the corner-rail discussion.

**Status: implemented; validation recorded in section 11.** The pooling-buffer
mode is separate. This change does not alter interpolation, training recipes,
reference scaling, or measured data.

## 1. Target

When `voltage_rail_mode=corner` and a single network corner is active, use that
corner's configured full supply divided by two for the enabled physical voltage
clamps. Otherwise preserve the current passed-`v_dd` behavior.

The two examples that motivated this change are corner-coupled FT and
corner-specific evaluation. They are **not** the complete execution-path scope;
see section 5.

Maintain two distinct quantities internally:

- **Reference `v_dd`:** the passed value used by the current coordinate scaling,
  converter reference, and calibration calculations.
- **Effective voltage rail `h`:** the bound used by enabled physical clamps.

For corner voltage level `j` in `{0,1,2}`:

```text
if voltage_rail_mode == corner and one network corner is identified:
    S = corner_supply_voltages[j]
    h = S / 2
else:
    h = reference_v_dd
```

Signed physical voltage clamps use `[-h, h]`. Absolute-voltage circuits such as
WTA retain their absolute coordinate system and use the applicable full supply.
Do not replace the reference `v_dd` globally with `h`.

## 2. Arguments, defaults and checkpoint precedence

| Python argument | Environment variable | Default |
| --- | --- | --- |
| `--voltage_rail_mode {fixed,corner}` | `VOLTAGE_RAIL_MODE` | `fixed` |
| `--corner_supply_voltages V0:V1:V2` | `CORNER_SUPPLY_VOLTAGES` | `1.176:1.200:1.224` |

Example opt-in:

```bash
export VOLTAGE_RAIL_MODE=corner
export CORNER_SUPPLY_VOLTAGES="1.176:1.200:1.224"
```

The delimiter is a colon, not spaces or commas. This is safe for the existing
Bash launchers and comma-delimited Slurm `--export` arguments. The three numbers
are **full supplies in volts**, ordered by V0/V1/V2, not half-supply bounds.
Validate exactly three finite positive numbers.

| Corner voltage level | Default full supply | Effective corner rail |
| --- | ---: | ---: |
| V0 | 1.176 V | 0.588 V |
| V1 | 1.200 V | 0.600 V |
| V2 | 1.224 V | 0.612 V |

Resolution order:

1. Explicit command-line option.
2. Exported environment value, if no command-line option was supplied.
3. Value saved in the loaded checkpoint.
4. Default above if no saved value exists.

Examples:

- Explicit `fixed` overrides a checkpoint saved with `corner`.
- Fresh model with no explicit settings uses `fixed`.
- Old checkpoint without the new metadata uses `fixed`.
- A new checkpoint saved with `corner` inherits that setting when unset.
- An explicit `fixed` always selects the existing physical-bound behavior.

The precedence above is the policy described in the final clarification
exchange. Persist the mode and mapping in ordinary and recovery checkpoints;
full recovery must reject a changed policy rather than silently changing the
continued experiment. Keep reference settings distinct from the last sampled
runtime rail.

## 3. Agreed supply and fallback rules

### Authoritative supply

The configured voltage mapping is authoritative for the network's selected
corner. Do not infer the full network supply from every sampled component curve.

This distinction is necessary: the 0906/1022 voltage ReLU and pooling-buffer
banks use 1.176/1.200/1.224 V, whereas the legacy TC coupler bank
`CU_4500_r_vs_vin.csv` has 0.72/0.80/0.88 V supply labels. V0/V1/V2 alone does
not establish the same physical supply across arbitrary banks.

The `fixed` option is essential: TC's deliberate `v_dd=0.1` restricts spin
operation to a chosen range. It does not imply a 0.2 V circuit supply.

### Component overrides

An explicit network-corner selection determines global rails. Deliberately
substituting a ReLU, pooling, or coupler curve from another corner does not
change that network corner or its global rail.

Each curve keeps its existing coordinate interpretation, including any required
absolute-voltage midpoint subtraction. Do not rescale or recenter the measured
data according to the newly configured global supply mapping.

Do not confuse an intentional component override with contradictory network
selections. Audit the current evaluation resolver before reusing it: its label
and component-filename agreement checks must not reject the accepted override
policy.

Implemented behavior: in `corner` mode, a named network case takes priority
over component-file labels. Existing `fixed`-mode resolver checks are retained.

### No single network corner

Whenever no unambiguous network corner exists, use passed `v_dd`. This includes
pretraining, independent all-corner FT sampling, mixed-corner FT validation and
ordinary all-bank evaluation. Do not select a new corner just to supply a rail.

A fixed activation curve alone is not a global network-corner declaration.
Each sampled curve can still have known characterization metadata even when
the whole network has no single corner.

Fallback is recomputed from the **reference passed `v_dd`**, never from the
previous batch's corner rail. Do not invent a corner from a filename, one fixed
activation, or a singleton provenance sidecar solely to activate corner rails.

## 4. What changes and what remains unchanged

### Change: bounds of enabled physical clamps

| Consumer | Required coverage |
| --- | --- |
| PCN state projections | Shared RC/TC/toggle wrapper inheritance; one-/two-state; QAT and tester variants; initialization, main and patch solver projections |
| Toggle stages | Averaged and pulse paths; intermediate y/z updates, not only final output |
| Feedforward physical blocks | TC/toggle stages, input and residual-output projections, wrapper projection |
| Ideal activations | Replace only the physical rail cap in ReLU6/ReLUX/Hardtanh; preserve reference bounds such as `6*q` in `min(6*q, h)` |
| Measured activations | PC, boundary and final sites already selected by activation scope; spline, piecewise-linear, fused forward and backward output-bound handling |
| Physical quantized outputs | Physical clipping before/after quantization where applicable; final clipping must use the effective rail without changing reference quantization spacing |
| Analog classifier | Its physical circuit, including lazy construction and any already-built runtime circuit |
| Digital classifier | Applicable physical voltage-input clamps; do not treat integer output codes as voltages |
| Pooling buffer | Final signed-voltage clipping for every installed intermediate/GAP/feedforward pool; preserve buffer-coordinate conversion |
| Coupler lookup projections | Projection references passed into nonlinear-R packages, expanded FF/FB modules, grouped TC correction and fused edge kernels |
| WTA | Supported-voltage validation, input conversion/clipping, solver-state and event-state clamps, and supply-relative assertion handling; see section 7 |

Honor existing explicit clamp-disable settings. In particular,
`final_head_clamp` defaults to `true`; an explicit or saved `false` must not be
silently overridden by the rail mode. Finite digital ADC/accumulator code limits
are not automatically physical supply-voltage clamps.

### Keep reference calculations unchanged

Do not change:

- `q = reference_v_dd / one_over_q`, internal `beta`/`beta_c`, first-layer input
  scaling, legacy output restoration or model `state_q`.
- Bias scaling, SRRL feature restoration or loss-logit restoration.
- Feedforward BatchNorm conversion and its existing statistics handling.
- Measured-ReLU axis scaling or unitless pretraining pullback.
- ADC/ENOB full-scale and voltage-per-LSB: these stay tied to passed `v_dd`.
- ADC noise specified in LSB: its voltage amplitude follows that unchanged LSB.
- Digital bias-code scaling and logits restoration: these must use the same
  reference conversion as the digital forward calculation.
- Switched-model leakage calibration, including the reference voltage in
  `tau_decay = v_dd * C / i_leak`.
- R/C, weights, weight quantization, curve selection/sharing/lifetimes, spin
  variation, current noise, DTC settings, timing, optimizer or LR recipe.

Corner rails can therefore exceed or fall below a fixed ADC range. Saturation
or unused ADC codes are expected consequences of the agreed fixed-reference
model, not grounds to change the reference. Pinned `ENOB=none` does not enable
intermediate output quantization.

## 5. Execution scenes that must be covered

This table describes `corner` mode. `fixed` always retains existing bounds.

| Scene | Required behavior |
| --- | --- |
| Unitless pretraining, including measured-ReLU pretraining | Existing behavior. Its fixed activation does not establish a network corner. |
| Other nominal pretraining paths without a global hardware corner | Existing behavior; do not activate corner rails through inherited activation metadata. |
| TC/toggle corner-coupled FT, PCN or feedforward | Use the sampled corner's half-supply before each top-level training forward. |
| Uncoupled FT sampling from all corners | Fall back to passed `v_dd`. |
| Fixed-curve/single-corner FT | Use corner rails only if a coherent network corner is identified; otherwise fallback. |
| Periodic and final-only FT validation | Fallback when the coupled corner is cleared and sampling is mixed-corner. |
| Training-health evaluation | Same context rule as ordinary evaluation; the training source of the images does not establish a corner. |
| Standalone inference/test-only paths | Identified network corner's rail, otherwise fallback; cover both non-expanded and expanded execution. |
| Pipeline post-FT expanded evaluation | Each selected corner's rail, including both pinned post-FT corners. |
| Standalone MC45 and shards | Each selected corner's rail for every trial; do not require the number of corners to equal 45. |
| Feedforward BN recalibration | Preserve the selected evaluation corner's rail while only BN modules enter training mode. |
| Feedforward training-hardware selection diagnostics | Use a sampled coupled corner when that protocol is active; otherwise the identified static context or fallback. |
| Ordinary ODE hardware-validation export | Same context rule, including setup/probe forwards and recorded trajectories. |
| Pulse hardware-validation export | Same rule for every trial, cycle and pulse slice; same corner as the exported realization. |
| Checkpoint reload / FT-only / FT-and-eval restart | Resolve settings and context before physical setup/probes; do not inherit a stale runtime corner as a permanent bound. |
| Full training recovery | Restore compatible settings and sampling state; the next forward resolves its own effective rail. |
| Legacy ImageNet/MNIST and direct diagnostic constructors | Default to existing behavior without a network-corner context; shared physical code still supports the separate rail. |
| Teacher evaluation, parameter/counting diagnostics and nonphysical branches | No new physical-corner behavior merely because a launcher exports the new options. |

These rules are independent of local versus Slurm submission and of model
architecture, channel count, dataset or pooling placement. Dataset-specific
argument builders must not silently drop explicitly requested settings.

### Explicit fallback checklist

Every row below retains the existing passed-`v_dd` bounds, including when
`voltage_rail_mode=corner`:

| Case without a single active network corner | Required fallback |
| --- | --- |
| Pipelined or standalone pretraining, including fixed/random measured activation | Passed `v_dd`; component-curve selection alone does not establish a network corner. |
| Uncoupled FT with independently sampled all-corner components | Passed `v_dd` on every forward. |
| Periodic/final FT validation or training-health checks with mixed-corner hardware | Restore passed `v_dd`; do not retain the last coupled training forward's rail. |
| Previous singleton FT launcher, with coupling disabled and no explicit network-corner context | Passed `v_dd` during FT and its mixed/no-context validation. The cascode singleton's provenance is TT_V1_T1, but the current launcher does not declare a runtime network corner. Its passed `v_dd=0.6` also equals the default V1 half-supply. |
| Other fixed curves, unidentified custom CSVs or independently selected component corners without an authoritative network corner | Passed `v_dd`; do not guess a supply or select an extra corner. |
| Standalone all-bank inference, non-expanded inference or test-only without a network-corner context | Passed `v_dd`. |
| BN recalibration, training-hardware selection or trajectory export without a network-corner context | Passed `v_dd`, including setup/probe forwards. |
| Checkpoint loading/recovery before the next forward has an active corner | Passed `v_dd`; a saved mode or previous runtime rail is not itself an active corner. Resolve an explicitly selected static corner before physical probes. |
| Legacy entry points and direct physical constructors without corner context | Their existing reference `v_dd` behavior. |

`fixed` mode retains passed-`v_dd` bounds even when a corner is known. Conversely,
a known active network corner in `corner` mode is **not** a fallback case, and
an intentional component override does not erase that network context. A
validation/recalibration pass with an explicit static corner keeps that corner.

Fallback does not mask invalid settings, contradictory explicit network-corner
selections or existing loader errors. Unsupported WTA hardware configurations
still raise the agreed error rather than silently changing supplies.

## 6. Existing curve interpolation is out of scope

**Leave every existing interpolation path unchanged.** The final decision
supersedes the earlier suggestion to add a uniform curve-domain guard.

Current distinctions to preserve:

- Measured ReLU, pooling buffers, WTA buffers and sampled resistance-bank paths
  generally limit interpolation inputs to the available curve domain.
- `utils.interpolate_R_eff()` limits the interval index but not the voltage
  itself; its existing fixed-table callers can extrapolate beyond the data.
- Do not change this helper, or introduce a new endpoint guard around its
  callers, as part of corner rails. Updating its existing physical projection
  bound is still in scope.
- Empirical conductance samples are currently converted to resistance at the
  measured knots before resistance interpolation. Do not change to direct
  conductance interpolation in this work.

An output below the physical rail stays below it; the rail is a limit, not a
target. Do not enlarge a measured curve's output or stretch either axis to fill
the rail. Changing the physical bound does not extend its characterized range.

For the 1022 bank, the checked V0/V1/V2 input grids span -0.600 to +0.600 V.
With reference `v_dd=0.6`, new V2 corner rails can admit inputs between 0.600
and 0.612 V while the existing measured-ReLU lookup continues using its endpoint.
Keep its existing interpolation and gradient behavior; do not introduce a new
gradient rule.

## 7. WTA agreements

WTA remains evaluation-only with a physical analog head. Do not change training
losses or silently enable WTA during FT validation.

- The requested compatibility policy accepts a supported corner-rail setup, or
  `fixed` with `v_dd` approximately 0.6. Reject unsupported setups, including
  fixed `v_dd=0.1`; do not silently adapt them by independently choosing a WTA
  supply. A `corner` label without a resolved supported voltage is not proof of
  compatibility.
- Current WTA buffer data has full supplies 1.176/1.200/1.224 V. Reject unsupported
  configured supplies; do not manufacture replacement characterization.
- When corner rails are active, WTA voltage handling honors the applicable real
  supply, including nominal/ideal WTA operation. Its nominal ODE parameters and
  deterministic buffer selection remain nominal; do not replace or rescale the
  curve just because voltage bounds change.
- Preserve existing supported fixed-mode voltage behavior apart from the
  explicitly requested compatibility checks.
- Convert signed head volts with `V_k = clamp(v_k + S_WTA/2, 0, S_WTA)`.
- Clamp internal `V_C` and `V_x,k` states, including event interpolation, to
  `[0, S_WTA]`.
- Respect the buffer output's physical `[0, S_WTA]` bounds without scaling a
  smaller curve output upward. Retain the existing measured-domain lookup rule.
- Declare a winner from **buffer output**, not buffer input:
  `B_k(V_x,k) >= assertion_fraction * S_WTA`.
- The existing default fraction is 0.7: thresholds are 0.8232/0.8400/0.8568 V
  at the three default supplies. This is not 70% of the half-supply bound.
- Keep existing configurable readout timing, tie handling and random fallback
  when no channel wins before the deadline.

The audit checked all 4,500 WTA buffer curves: their maximum outputs exceed the
70% threshold at their characterized supplies. The earlier warning about curves
being inherently unable to reach that threshold is not a demonstrated default
configuration problem. An ODE trajectory can still time out without reaching
it; retain the existing reporting and fallback rather than normalizing curves.

## 8. Minimal-change implementation sequence

1. **Add shared arguments and one context resolver.** Reuse existing argument
   builders and evaluation/corner metadata. Supply levels come from the explicit
   mapping, not inferred component supplies. Keep the requested reference value
   separate from the resolved runtime bound.
2. **Wire entry points and launchers.** Forward the two options through PCN and
   feedforward training/evaluation, pipeline post-FT evaluation, MC45, local and
   Slurm launchers. Preserve intentional omissions and checkpoint inheritance.
   Reuse shared shell builders instead of duplicating corner arithmetic.
3. **Resolve static contexts before physical setup.** Apply known evaluation
   bounds before wrapper construction, expansion, dry/probe forwards and BN
   recalibration. Unknown context means fallback, not an invented TT corner.
4. **Separate rail consumers from reference consumers.** Add small shared setters
   or equivalent runtime wiring. Reuse constructors where they can receive a
   separate rail without recomputing `q`. Do not mutate `args.v_dd` globally.
5. **Extend the existing FT coordinator.** After selecting its corner, update
   every enabled bound before computation. Preserve a separate static context
   where applicable; clearing a training corner must not erase an explicit
   evaluation-corner selection. Recompute fallback bounds on mixed validation.
6. **Handle indirect consumers.** Update the actual projection objects supplied
   to solvers, expanded FF/FB lookup packages, GPU kernels and the private analog
   head circuit. Updating only an attribute on the top-level model is insufficient.
7. **Preserve forward/replay consistency.** All stages and checkpointed backward
   replay use the forward's rail. Do not resample a corner during replay or let
   a later forward's rail alter an earlier solve's backward calculation. Include
   multiple-forward/gradient-accumulation cases in validation.
8. **Persist and report.** Save the policy and supply mapping, validate recovery,
   and report reference `v_dd`, effective rail and corner separately. Preserve
   weights, optimizer identities, existing filenames and interpolation behavior.
9. **Apply WTA voltage handling and compatibility checks** from section 7 through
   the same resolved context, without creating another independently selected
   network corner.

## 9. Verification using existing tests and diagnostics

Extend existing test files/scripts rather than creating another diagnostic suite.
Passing existing tests alone does not prove the new bounds are active.

- **Default compatibility:** compare fresh/old-checkpoint execution before and
  after the change with options omitted and explicitly `fixed`; compare logits,
  FT gradients and unchanged reference/calibration quantities under controlled
  randomness. Legacy extrapolation must remain unchanged.
- **Precedence:** test CLI/environment/saved/default resolution, explicit `fixed`
  over a saved `corner`, metadata save/reload and recovery mismatch rejection.
- **Runtime detectors:** inspect actual bounds and clamp outputs at every
  enumerated consumer, not merely parsed arguments. Exercise all V0/V1/V2 values.
- **Transitions:** force V0 -> V2 -> mixed validation -> training, and verify no
  stale projection/circuit bound. Check uncoupled FT fallback and health checks.
- **Fallback checklist:** exercise every row in section 5, including the previous
  singleton FT configuration. Assert that the actual physical bounds equal the
  passed reference `v_dd`, not the most recently sampled corner rail.
- **Families and branches:** TC one-/two-state and toggle averaged/pulse; PCN and
  feedforward; training/tester, non-expanded/expanded; reference/fused forward
  and backward; intermediate pooling/GAP, final activation and analog/digital
  heads. Retain reference ADC scale when physical rails change.
- **Auxiliary paths:** test BN recalibration, training-hardware selection,
  ordinary and pulse trajectory export, setup probes, and no-context legacy
  constructors. Corner overrides must not silently change the network rail.
- **Replay:** test checkpointed RHS, multiple outstanding forwards and gradient
  accumulation, ensuring the selected rail is stable for the whole solve/replay.
- **WTA:** test supported configurations, rejection of fixed 0.1 V and unsupported
  supplies, actual state/input/event bounds and output-based 70% assertions.
- **Real-model smoke checks:** reuse pinned local commands with minimal changes
  and controlled seeds for both pinned corners; label short-batch results as
  smoke checks, not full-corner accuracy studies.

Existing starting points include `tests/test_toggle_physical_head.py`,
`tests/test_toggle_pulse_expansion.py`, `tests/test_physical_feedforward.py`,
`tests/test_tc_dense_training.py`, `tests/test_tc_feedforward.py`,
`tests/test_feedforward_corner_coupling.py`,
`tests/test_pcn_mc45_pipeline_options.py`, `tests/test_training_recovery.py` and
`tests/test_wta.py`.

## 10. Audited implementation locations

| Area | Files / entry functions |
| --- | --- |
| PCN construction and bounds | `ode_pc.py`: `ODEWrapperRC`, inherited wrappers/testers, `wrap_ode_block`, `OutputQuantImpl`; `pc_model.py` reference head coordinates remain unchanged |
| Loading | `inference_utils.py`: `load_and_prepare_model` |
| PCN training | `train_ode_cifar.py`; `train_ode_imagenet.py`; `ft_corner_sampling.py` |
| PCN inference/export | `ode_inference.py`: `run_ode_inference`, `run_test_only`, `run_validation_data_gen` |
| Activation implementations | `measured_activation.py`; `measured_activation_fused.py` |
| Pooling | `measured_pooling.py`: configuration factories and `BufferedAvgPool2d` |
| Feedforward | `physical_feedforward.py`; `physical_feedforward_tc.py`; baseline training/evaluation entry points; `tc_feedforward_cli.py` |
| Classifier | `final_linear.py`, including `AnalogLinear._build_circuit` |
| Expanded and fused lookup projections | `validation.py`; `feedforward_validation.py`; `tc_curve_groups.py`; `tc_shared_correction.py`; `toggle_edge_inference.py` |
| Validation/recalibration/recovery | `trainer.py`; `trainer_timm.py`; `bn_recalibration.py`; `training_recovery.py` |
| WTA | `wta.py`: construction, input conversion, state/event clamps and assertion |
| Dataset-specific wiring | `mnist_train_eval/mnist_config.py`, `mnist_train.py`, `mnist_evaluate.py`; ImageNet/direct diagnostic constructors |
| Launch forwarding | Shared CLI/shell builders, `slurm_search_config.sh`, `run_kdcrd_then_ft.sbatch`, MC45 drivers in `scripts/`, feedforward and TC launchers |

Use [current_pcn_reference.md](current_pcn_reference.md) for authoritative launch
commands and the minimal-command-modification rule. This document does not
replace those commands; the new rail policy is an opt-in addition.

## 11. Implementation and validation record

The flags above are now supported. Existing commands remain `fixed` unless
explicitly overridden or inheriting a saved `corner` policy. Opt in with:

```bash
export VOLTAGE_RAIL_MODE=corner
export CORNER_SUPPLY_VOLTAGES=1.176:1.200:1.224
```

- Shared implementation: `voltage_rails.py`. Forward-local contexts separate
  physical caps from reference `v_dd`; checkpointed RHS replay captures the
  forward's rail. Mixed/no-context forwards reset to the reference behavior.
- Both settings are forwarded by the existing PCN/feedforward local and Slurm
  builders and MC45 drivers. Ordinary/recovery checkpoints save policy, not a
  stale sampled runtime corner. Explicit `fixed` overrides saved `corner`.
- Existing test files and the existing expanded-runtime audit were extended;
  no additional diagnostic/test script was introduced.
- Final comprehensive GPU suite: 611 tests passed, including legacy switched
  callers of the ReLUX interface. A final targeted rerun passed 360 tests,
  including added digital-head checks for unchanged ADC reference/LSB noise.
  These suites overlap; their counts must not be added together.
- Independent comparison against committed HEAD: 11 TC/toggle/feedforward
  FT/evaluation cases, 98 bitwise-equal tensor comparisons including gradients.
- Real downloaded CiFAIR-100 16L96C analog last checkpoint: one two-image
  expanded batch at each pinned corner, with resistive and buffer pooling.
  All four audits passed: 32 expanded FF/FB matrices, 17 measured activations,
  both intermediate pool applications and GAP, plus the private analog head.
  Detected bounds were 0.588 V and 0.612 V, respectively; reference `v_dd=0.6`
  and classifier `q=0.1` were unchanged. These are runtime smoke checks, not
  new full-dataset accuracy estimates or a completed 45-corner study.
- Local audit evidence (ignored artifacts):
  `artifacts/corner_rails_validation_20261207_retry/`, one `report.json` per
  corner/pooling combination. Production expanded-weight caches were not written.

### Pre-existing validation limitation (not changed here)

Normal microbatch accumulation, with backward after each microbatch, passes.
Two full QAT forwards followed by one delayed backward hit an existing mutable
quantizer-scale version-counter error. This was reproduced directly with
`QuantizationImpl` extracted from committed HEAD. Quantization was deliberately
left unchanged. Separate outstanding checkpointed RHS forwards do retain their
individual rails and pass backward-replay tests.
