# Extending PARCO with true-continuous and switched dynamics

Section III and Figure 1 test architectural robustness across four WRN-matched sizes. Section V introduces the parameter-matched PCN96/WRN27 hardware pair. Its digital reference is the floating-point pretraining stage with a fixed characterized ReLU. Figure 4 shows pretrained accuracy, and Table I reports RGB hardware accuracy. Use each hardware run’s own PT accuracy for that reference. [Figure 1 and Section III](../../papers/pwm-ds-toggle/sections/sec_3_robust_network_design.tex#L46) · [Hardware-aware pretraining](../../papers/pwm-ds-toggle/sections/sec_4_hw_arch.tex#L85) · [Section V and Figure 4](../../papers/pwm-ds-toggle/sections/sec_5_experiments.tex#L17) · [RGB Table I](../../papers/pwm-ds-toggle/sections/sec_5_experiments.tex#L61)

## 1. Floating-point mismatch — extend Figure 1

**Existing results.** Clean top-1 (%), shown as RGB CIFAR-10 / CIFAR-100. Both mismatch curves also exist for every entry. At the 28-2 size on CIFAR-100 with 8% max-abs-additive mismatch, WRN, WRN-AvgPool, D-PCN and one-state TC achieve 1.49%, 3.06%, 52.53% and 52.76%, respectively. [Published control curves](../../papers/hardware-native-neural-ode/shared/evidence/generic-mismatch/plots/pcn_avg_paper_ranges/no_bn_vs_frozen_bn_euler_only_plot_values.csv) · [One-state Dopri5 curves](../../papers/hardware-native-neural-ode/shared/evidence/generic-mismatch/pcn_avgpool_vs_maxpool_dopri5.csv)

| Model | WRN-16-2 size | WRN-16-4 size | WRN-28-2 size | WRN-28-4 size |
|---|---:|---:|---:|---:|
| WRN | 94.83 / 75.67 | 96.33 / 79.64 | 95.93 / 78.92 | 97.04 / 82.75 |
| WRN-AvgPool | 94.72 / 75.42 | 96.51 / 80.22 | 95.99 / 78.77 | 97.02 / 82.82 |
| Five-step Euler D-PCN | 93.93 / 74.61 | 95.84 / 80.33 | 95.71 / 78.74 | 96.72 / 83.29 |
| Unsplit one-state TC-PCN | 94.50 / 74.82 | 95.97 / 80.69 | 96.01 / 79.84 | 96.85 / 82.92 |

**To do**

Use all four WRN-equivalent sizes on both RGB CIFAR datasets for each launch row.

| Experiment | Model/dataset combinations | Work to launch | Dependency |
|---|---:|---|---|
| Published W0 WRN, R7 WRN-AvgPool and five-step Euler D-PCN | 24 | Reuse archived curves | Complete |
| Unsplit one-state Dopri5 PCN | 8 | Reuse archived curves and best checkpoints | Complete |
| Unsplit two-state Dopri5 PCN | 8 | Train from scratch, then run both mismatch sweeps in each job | Make the two-state RHS preserve signed feedback as described below |
| Switched one-state PCN | 8 | Paired unsplit/switched inference only | FP switched evaluator and the archived best checkpoints |
| Switched two-state PCN | 8 | Paired unsplit/switched inference only | Two-state switched evaluator and the matching new best checkpoint |

1. **Reuse all 32 existing results.** Standard WRN uses the original W0 baseline training pipeline. WRN-AvgPool uses the row-7 control pipeline. Both plotted WRNs use frozen BN. Euler D-PCN and unsplit one-state TC use the RGB PCN pipeline. All 16 PCN best-checkpoint hashes match their training records. The original and extended evaluations cover every point in the combined figure, including 80% multiplicative mismatch. [Branch provenance](../../ScAN-PCN-mismatch_analysis/docs/fp_robustness_paper_pipeline.md#L21) · [One-state checkpoints](../../ScAN-PCN-mismatch_analysis/logs/pcn_pipeline/avgpool_20261021_173827_dopri5/PCNetNoBatchNorm) · [Combined figure grid](../../ScAN-PCN-mismatch_analysis/baseline/plot_pcn_paper_ranges.py#L253)
2. **Prepare the two-state FP block, then launch its eight train-test jobs.** Select `State2NoMinusZYAsXZAs0`, which initializes feedback at zero and evolves both states without solver noise. The previously suggested `S2NoisyIYAsXZAs0` sets solver noise to 0.002 even when the training command supplies `--offset_eps 0`. Both blocks pass the live feedback state into the convolution’s in-place ReLU. Make that activation out-of-place for the two-state RHS in both training and evaluation so negative `z` is preserved for integration. A CPU check reproduced both behaviors and verified the deterministic, out-of-place combination with the training and evaluation convolution classes. [Two-state RHS and deterministic block](../../ScAN-PCN-mismatch_analysis/ode_pc.py#L1105) · [Noise-setting block](../../ScAN-PCN-mismatch_analysis/ode_pc.py#L1245) · [Training activation](../../ScAN-PCN-mismatch_analysis/pc_conv.py#L55) · [Evaluation activation](../../ScAN-PCN-mismatch_analysis/pc_conv.py#L191)

   Once the two-state activation is corrected, source this command from the mismatch checkout. Each job evaluates its verified best checkpoint on the full test set at the paper’s plotted levels. [Submitter](../../ScAN-PCN-mismatch_analysis/launch_scripts/launch_pcn_pipeline.sh#L33) · [Train/eval handoff](../../ScAN-PCN-mismatch_analysis/launch_scripts/run_pcn_pipeline.sh#L46)

   ```bash
   (
     export BACKEND=slurm STAGE=train-test PCNS=PCNetNoBatchNorm AVG_POOLING=true
     export DATASETS="cifar10 cifar100" SIZES="16_2 16_4 28_2 28_4"
     export PCCONV=PCConv ODE_BLOCK=State2NoMinusZYAsXZAs0 METHOD=dopri5 T_END=1.75
     export CONDITIONS=max_additive,multiplicative NOISY_TRIALS=10 BASE_SEED=123 TEST_BS=128
     export MAX_ADD_LEVELS=0,0.02,0.04,0.06,0.08
     export MUL_LEVELS=0,0.2,0.4,0.6,0.8
     source launch_scripts/launch_pcn_pipeline.sh
   )
   ```

3. **Add a switched evaluation worker to the mismatch branch.** Port the 4×4 coupled Jacobi schedule from the switch study. Use the branch’s own floating-point loader, data and mismatch generator. Read `config.json` and `train_complete.json`, locate the best checkpoint by name and verify its hash. This works for the relocated archives as well as new runs. For each trial, build the perturbed unsplit model once and share its realized weights, including the classifier, with the tiled run. Write switched outputs under their own directory so the existing unsplit completion checks still work. [Checkpoint handoff](../../ScAN-PCN-mismatch_analysis/pcn_pipeline.py#L168) · [Trial construction](../../ScAN-PCN-mismatch_analysis/ode_inference.py#L628) · [Jacobi dispatch](../switch.py#L1107)
4. **Run 16 paired switched comparisons** with 4×4 tiles and 15 sweeps as the starting schedule. Use the eight archived one-state parents immediately once the worker is ready, and each new two-state parent after its train-test job succeeds. Report top-1, loss from clean accuracy and agreement with the same parent’s unsplit predictions. Section 4 specifies the two-state tile update. [Paired schedule evidence](../../papers/hardware-native-neural-ode/shared/evidence/pixel-switched/m1_accuracy_15_batches.md)
5. **Add the new result directories to the extended figure.** The existing plotter pins its input campaigns, and its published configuration selects Euler D-PCN, W0 and R7. Define a separate comparison that includes the archived one-state and new two-state and switched series. [Plot inputs and series selection](../../ScAN-PCN-mismatch_analysis/baseline/plot_pcn_paper_ranges.py#L204)

## 2. Physical toggle — update Section V

**Existing results.** Mean top-1 (%) across 45 corners, with frozen WRN batch normalization (BN). December’s RGGB runs used the measured buffer and corner rails with the paper’s analog head. [Published trial sources](../results/cascode_analog_pcn96_wrn27_plots_20261117/sources.json) · [December jobs](../logs/slurm_jobs/buf_pool_crail.tar.gz)

| Model | RGGB CiFAIR-10 | RGGB CiFAIR-100 | RGB CIFAR-10 | RGB CIFAR-100 |
|---|---:|---:|---:|---:|
| Published PWM-PCN96 | 86.46 | 58.26 | 94.80 | 73.21 |
| Published PWM-WRN27 | 83.00 | 51.12 | 83.46 | 45.39 |
| December PWM-PCN96 | 86.68 | 58.61 | — | — |
| December PWM-WRN27 | 82.45 | 49.81 | — | — |

**To do**

1. **Run eight full pipelines** from fresh 300-epoch pretraining (PT), one per model and workload. Use the matching SRRL teacher, 12-bit uncentered input, fixed 1022 MC18 ReLU at PT, the paper’s bias-free analog final classifier (`FINAL_HEAD_TYPE=analog`, `LINEAR_BIAS=false`) from PT through FT and MC45, buffer pooling, and ±0.588/0.600/0.612 V corner rails. Keep raw RGB and the matching `NoNorm` teacher for the RGB hardware runs. [Pin](current_pcn_reference.md#L650) · [RGB launch](../artifacts/rgb_toggle_training_plan/six_analog_ptft_mc45_slurm.sh)
2. **Keep the first jobs focused on PT and FT.** Train eight adapted models and branch four RGGB raw FTs from the same PT parents. PCN uses the pinned `mode=default`, which ends with a five-trial check on two corners. For toggle WRN use `mode=default`, explicit `SELECT_ONE_OVER_Q=true`, `FINAL_EVAL_ONLY=true` and fixed MC18 at PT. The saved RGB script requests full inline evaluation for both models. Replace those stage settings. Retain the 67 kΩ / 500 fF mapping, five cycles with 10 ns per FF/FB phase for PCN and 50 ns feedforward operations for WRN. [PCN pipeline](current_pcn_reference.md#L719) · [WRN dispatch](../launch_scripts/run_feedforward_pretrain_then_ft.sh#L102) · [Saved RGB settings](../artifacts/rgb_toggle_training_plan/six_analog_ptft_mc45_slurm.sh#L71)
3. **Submit MC45 separately per completed checkpoint.** Use a Slurm `afterok:<producer-job-id>` dispatcher for each parent. It resolves the checkpoint and submits four GPU jobs with disjoint sets of 12/11/11/11 corners, ten trials per corner and separate outputs. Use the pinned PCN submitter and the WRN MC45 worker with its `CORNER_IDS` argument. Forward `IMG_TYPE` explicitly through the standalone PCN worker for RGB. Its Python fallback selects scanGFI for RGB model names. Use each run’s recorded voltage scale. [MC45 pin](current_pcn_reference.md#L826) · [Shard submission](../launch_scripts/slurm_run_mc45_toggle_ablation.sh#L142) · [PCN input dispatch](../scripts/run_toggle_nonideality_ablation.py#L294) · [WRN worker](../launch_scripts/run_feedforward_mc45_ablation.sh#L101)
4. **Report three measurements per training lineage.** Record clean PT for Figure 4, mapped PT under MC45 for the pre-FT baseline, and the last FT checkpoint under the same MC45 protocol for recovery and corner spread. Share each mapped-PT result across its raw/adapted descendants. Use frozen WRN BN for the main table and recalibrated BN as the paired control. [Section V retention](../../papers/pwm-ds-toggle/sections/sec_5_experiments.tex#L32)

## 3. Physical TC accuracy — counterparts to Figures 4–5 and Table I

Each toggle cell gives PCN96 / WRN27 top-1 (%). PT is the final floating-point pretraining accuracy. The raw and adapted cells are means across 45 corners with frozen WRN batch normalization. The RGB PT values are recorded references for the Table I models. The TC models in every row are **one-state TC-PCN96, two-state TC-PCN96 and feedforward TC-WRN27**. [Section V](../../papers/pwm-ds-toggle/sections/sec_5_experiments.tex#L17) · [Trial and PT sources](../results/cascode_analog_pcn96_wrn27_plots_20261117/sources.json)

| Workload | Toggle PT | Toggle raw FT | Toggle adapted FT | TC launches |
|---|---:|---:|---:|---|
| RGGB CiFAIR-10 | 89.27 / 89.00 | 79.56 / 60.37 | 86.46 / 83.00 | 3 PT, each followed by raw FT and adapted FT |
| RGGB CiFAIR-100 | 64.53 / 64.01 | 47.67 / 12.14 | 58.26 / 51.12 | 3 PT, each followed by raw FT and adapted FT |
| RGB CIFAR-10 | 97.29 / 96.82 | — | 94.80 / 83.46 | 3 PT, each followed by adapted FT |
| RGB CIFAR-100 | 80.78 / 79.39 | — | 73.21 / 45.39 | 3 PT, each followed by adapted FT |

**Existing TC evidence.** On RGB CIFAR-100, the 22-layer PV/1022 runs reached 66.74% one-state and 68.16% two-state after top-2 FT and expanded evaluation. These establish the starting recipe. The paper-sized models with the analog head and measured buffer still need the runs above. [PV logs](../logs/slurm_jobs/tc_PV_1022_updated_logs.tar.gz) · [Reruns](../logs/slurm_jobs/tc_PV_1022_pending_logs.tar.gz)

**To do**

| Stage | What to launch | Code status |
|---|---|---|
| Clean PT | **12** fresh 300-epoch SRRL runs. Start every model with the analog final classifier (`FINAL_HEAD_TYPE=analog`, `LINEAR_BIAS=false`). It learns the class weights from the first batch of PT, with no learned offset per class. FT starts from those weights and applies the physical TC model to the same classifier. Save the last PT checkpoint and its clean top-1. Both RGGB FT branches use that parent. | Existing PCN and WRN launchers support `mode=pretrain_only`. Use fixed 1022 TT MC18 at all activation sites and the dataset/input-matched teacher. [Classifier forward](../final_linear.py#L386) · [PCN launcher](../launch_scripts/slurm_search_config.sh#L282) · [WRN launcher](../launch_scripts/run_feedforward_pretrain_then_ft.sh#L96) |
| Adapted FT | **12** FT runs from the corresponding PT checkpoint. Use the empirical PV bank, top-2 shared training, per-spin 1022 ReLUs, measured buffer pooling including global pooling, and one common corner per training forward. | Existing `mode=ft_only`, analog head and buffer implementations. Set the recipe explicitly. WRN TC discovers its parent under `PRETRAIN_OUTPUT_DIR`. [PCN handoff](../launch_scripts/run_kdcrd_then_ft.sbatch#L970) · [WRN handoff](../launch_scripts/run_feedforward_pretrain_then_ft.sh#L104) · [FT corner coordination](../ft_corner_sampling.py#L111) · [Buffer configuration](current_pcn_reference.md#L741) · [TC analog head](../final_linear.py#L336) |
| Raw RGGB FT | **6** FT runs from the same six RGGB parents. Use one fixed representative measured PV curve for each nonzero weight code, a fixed 1022 ReLU (the toggle raw FT used MC42), and disable spin variation and fast summing/coupler noise. Use one representative measured buffer for this new pooling design. | Prepare a measured singleton bank for all 15 codes or add a fixed-index selector. Apply the fixed curve belonging to each weight code during FT (e.g. `TC_CONV_METHOD=loop`, `TC_CURVE_TOP_N=0`, FT corner coupling off). Add a fixed TT buffer-curve index for raw FT. The stock buffer redraws during training. [Finite-bank format](../tc_nonidealities.py#L17) · [Buffer redraw](../measured_pooling.py#L169) · [Toggle raw FT log](../logs/C10_pcn96_s66_r42_noFastSpin_20261114_031811/train_C10_pcn96_s66_r42_noFastSpin_20261114_031811_No_2_ReLU6_2State_5_0.0_mul_none_6.log) |
| Paper-matched MC45 | **12 adapted checkpoints** at 45 corners × 10 trials, **6 raw RGGB checkpoints** at 45 × 1. Use full within-corner device banks for both. Match the recorded raw evaluation with spin and both fast current-noise sources off. Use frozen WRN BN for the headline. | Add a TC corner-aware evaluation driver for both model families. The expanded sampler currently draws across all corners within each code. Restrict backbone and analog-head draws to the requested index set per code, give the ReLU and buffer the same corner, and apply corner-specific spin and current-noise settings when enabled. Keep assignments fixed within each trial and TC signal limits intact. [Paper protocol provenance](../results/cascode_analog_pcn96_wrn27_plots_20261117/README.md#L3) · [Per-code corner index](../tc_empirical.py#L193) · [Expanded sampler](../validation.py#L754) · [Head expansion](../final_linear.py#L418) |
| Paired measurements for the extension | **12 mapped PT evaluations** to measure recovery through FT, plus **6 full-noise evaluations of the raw RGGB checkpoints** to isolate the effect of training. Evaluate at 45 × 10 with the same corner/trial seeds as adapted FT. | Use the same TC MC45 driver. These reuse all existing parents from this table. A WRN BN-recalibrated secondary result also uses those same weights. [Mapped WRN PT](../baseline/evaluate_physical_feedforward_cifar.py#L376) · [BN recalibration](../baseline/evaluate_physical_feedforward_cifar.py#L508) |

**Launch settings.** Select the 16-layer PCN96 (`N16_C24_n04_n15_n24`, widths 24/48/96) and the 28-layer WRN27 (`wrn_flexible_cifar_avgpool_shortcut`, widths 27/54/108). Use 12-bit uncentered inputs. For RGB set `NORMALIZE_STUDENT_INPUT=false`, use the matching `NoNorm` teacher and `rgb_mid` FT. Set `FINAL_HEAD_TYPE=analog`, `LINEAR_BIAS=false`, `MEASURED_ACTIVATION_SCOPE=all`, and enable `MEASURED_POOLING_MODE=buffer` with `pooling_buffer_200` in physical stages. PCN inverse scale is 1. Its PT pullback is `approx` with `UNITLESS_PULLBACK_R=13.3e3` for one state and `direct` for two. WRN uses direct pullback and `ONE_SHOT_CONV=false`. The RGB CNN recipe gives inverse scale 32 as a starting point. Validate the mapping per WRN27 workload and keep the chosen value across that workload’s raw/adapted branches. For manual scale selection the TC evaluator can score a fixed training-data subset (`--evaluation_split train`). Automating selection requires extending the toggle-only selector. [PCN recipe](TC_rgb_ft_acc_loss.md#L175) · [PCN pullbacks](../train_ode_cifar.py#L1179) · [WRN scale evidence](tc_feedforward.md#L237) · [Selection data](../baseline/evaluate_physical_feedforward_cifar.py#L480) · [Selector guard](../launch_scripts/run_feedforward_pretrain_then_ft.sh#L18)

**Submission and reporting.** Submit MC45 independently as each checkpoint becomes available, using an `afterok` dependency on its producing job and four disjoint corner shards (12/11/11/11). The adapted RGGB trial files supply both Figure 4 percentiles and Figure 5 absolute corner means, trial spread and best-to-worst corner range. For a Figure 4 replica use the dataset’s TC-WRN PT as the common denominator, and use each model’s own PT for the retention quoted in the text. Table I uses the mean and population SD across 45 corner means. [Pinned shard layout](../launch_scripts/slurm_run_mc45_toggle_ablation.sh#L142) · [Figure denominators](../../papers/pwm-ds-toggle/sections/sec_5_experiments.tex#L11) · [Figure 5 and Table I](../../papers/pwm-ds-toggle/sections/sec_5_experiments.tex#L50)

## 4. Physical switched inference — measure the cost of tiling TC

**Existing result.** On 1,920 images from the historical scanGFI study, the unsplit model scored **64.69%** and 4×4 Jacobi with 15 sweeps scored **64.64%**. That model used an older 5-bit tester. [Paired results](../../papers/hardware-native-neural-ode/shared/evidence/pixel-switched/m1_accuracy_15_batches.md) · [Model settings](../scripts/switch_study_r10k_model.py#L31)

**To do**

1. **Implement the tile update for both state counts.** The present switch holds a single `y` tensor and computes feedback algebraically. In two-state TC, `y` starts from the mapped input, `z` starts at zero, and both have derivatives. For Jacobi, read both fields’ neighboring values from the sweep-start snapshot, evolve both tile interiors together on their respective grids, then commit both fields at the end of the sweep. Preserve `z` between visits. The existing `S2CircYAsXZas0` patch solver illustrates tuple-state handling with a different schedule. [Two-state RHS](../ode_pc.py#L3006) · [Two-state patch solver](../ode_pc.py#L3078) · [Single-state tile flow](../switch.py#L213)
2. **Connect the tile update to the physical TC evaluator.** The TC selector admits only unsplit TC. The generic Slurm switch path forces the one-state `StretchT` block and disables expansion. Route both state counts through the trained model’s voltage-dependent currents and noise integration, retaining the measured head and buffers. A full-map tile should recover its own unsplit trajectory with noise disabled or replayed. Pair the logical device draws to measure numerical splitting error. For the hardware-reuse result, bind each static device draw to the physical tile and retain it across visits. [TC selector](../launch_scripts/tc_nonideality_args.sh#L29) · [Slurm switch dispatch](../launch_scripts/run_kdcrd_then_ft.sbatch#L748) · [Python validation](../tc_cli.py#L133) · [Current tile arithmetic](../switch.py#L175)
3. **Evaluate 12 physical TC-PCN checkpoints** with 4×4 Jacobi and 15 sweeps as the first comparison. Each state count contributes four adapted checkpoints and two RGGB raw checkpoints. Pair each with its own unsplit result on the same images, corners and trial IDs. Report accuracy change and prediction agreement. All twelve reuse the weights from Section 3.

## 5. Supporting timing and hardware-cost results

**Existing results.** Under 20% fixed timing variation plus 20% per-image jitter, an earlier two-state TC-PCN and recalibrated ResNet-44 reached **92.93% and 76.63%** on RGB CIFAR-10, versus **95.10% and 94.13%** at nominal timing. PARCO’s 16-layer RGGB PWM estimate is **1.46 µJ and 1.60 µs per inference**. [Timing experiment](pcn_cnn_physical_cmp_summary.md#L7) · [ELA data](../../papers/pwm-ds-toggle/data/depth_sweep.csv)

**To do**

1. **Repeat one timing comparison** on the adapted two-state TC-PCN96 and TC-WRN27 RGB CIFAR-10 checkpoints at nominal timing and under the same timing stress.
2. **Extend the compute diagram and cost estimate** to spatial and tiled TC for both state counts. Compare energy, latency, area, weight traffic and accuracy on RGGB PCN96. Include storage and reload of both state fields for tiled two-state, halo reads and physical dwell per visit. Four-by-four tiles require 16/4/1 visits per sweep across the three RGGB stages and 64/16/4 for RGB. The existing TC coupler-energy meter requires an extension for two-state. [ELA model](../../papers/pwm-ds-toggle/data/run_ELA_est.py#L36) · [Meter scope](../tc_cli.py#L133)

**Core workload.** Eight new floating-point two-state trainings, 20 fresh hardware pretrainings with analog final classifiers (eight toggle and 12 TC), 30 hardware FTs (20 adapted and ten RGGB raw), and 28 switched comparisons (16 floating-point and 12 physical). The eight toggle pipelines include the four RGB comparators.
