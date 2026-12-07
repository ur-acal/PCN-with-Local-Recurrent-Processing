"""Validate real queued launcher commands without running training/evaluation.

Uses production argument parsers, deserializes FT input checkpoints on CPU,
and resolves/validates every corner's actual child inference command. Future
FT output checkpoints are checked for consistent paths, not fabricated.
"""
import io
import math
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "baseline")]


def parse(script, arguments, function="parse_args"):
    namespace = runpy.run_path(str(ROOT / script), run_name="launch_preflight")
    with patch.object(sys, "argv", [script, *arguments]):
        return namespace, namespace[function]()


def readable_checkpoint(path):
    import torch
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    weights = state.get("net", state.get("state_dict", state.get("model_state_dict", state)))
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"Empty checkpoint: {path}")
    tensors = [v for v in weights.values() if isinstance(v, torch.Tensor)]
    if not tensors or any(not torch.isfinite(t).all() for t in tensors):
        raise ValueError(f"Invalid checkpoint tensors: {path}")
    return str(path)


def ft_checkpoint_selection(args):
    final_only = (getattr(args, "final_eval_only", False) and
                  not getattr(args, "validation_mode", False))
    selection = os.environ.get("FT_CKPT_SELECTION") or ("last" if final_only else "best")
    if selection not in ("best", "last"):
        raise ValueError("FT_CKPT_SELECTION must be best or last")
    if final_only and selection != "last":
        raise ValueError("FINAL_EVAL_ONLY=true only produces last checkpoints; "
                         "use FT_CKPT_SELECTION=last.")
    return selection


def check_training(script, namespace, args):
    ft_checkpoint_selection(args)
    import numpy as np
    # Confirm the singleton is an actual paired-column conductance bank.
    bank = np.loadtxt(args.nonlinear_R_table, delimiter=",", skiprows=1)
    assert bank.shape[1] in (2, 4), bank.shape
    assert np.isfinite(bank).all() and (bank[:, 1::2] > 0).all()
    if bank.shape[1] == 4:
        assert np.array_equal(bank[:, :2], bank[:, 2:])
    expected_fusion = os.environ.get('FUSE_MEASURED_ACTIVATION', 'true').lower() in ('yes', 'true', 't', '1')
    assert args.fuse_measured_activation == expected_fusion and args.enable_measured_activation
    epochs = (args.num_epochs if script == "train_ode_cifar.py" else
              namespace["parse_kv_overrides"](args.override)["num_epochs"])
    assert args.enable_measured_pooling and epochs == int(os.environ.get('FT_NUM_EPOCHS', '50'))
    assert Path(args.activation_curve_path).is_file()
    assert Path(args.teacher_ckpt).is_file()
    assert shutil.which("scangen"), "scangen missing from queued environment PATH"
    from measured_activation import PiecewiseLinearActivation
    activation = PiecewiseLinearActivation(args.activation_curve_path, args.v_dd,
                                          corner=args.activation_corner)
    import torch
    assert torch.isfinite(activation(torch.zeros(1))).all()
    if script == "train_ode_cifar.py":
        raw = os.environ["MODEL_NAME_OVERRIDE"]
        source = Path(args.save_path) / raw / (raw + f"_{args.ckpt}_ckpt.pth")
        assert args.ckpt == os.environ.get('PRETRAIN_CKPT_SELECTION', 'best')
        assert args.toggle_timing_mode == os.environ.get('TOGGLE_TIMING_MODE', 'derived')
        assert args.one_over_q == float(os.environ.get('TOGGLE_ONE_OVER_Q', '1'))
    else:
        source = args.resume_checkpoint
        assert args.toggle_timing_mode == "fixed"
        assert abs(args.toggle_y_time - float(os.environ.get('TOGGLE_Y_TIME', '15e-9'))) < 1e-18
        expected_q = float(os.environ["WRN_ONE_OVER_Q"])
        assert math.isfinite(expected_q) and expected_q > 0
        assert args.one_over_q == expected_q
    if os.environ.get('COUPLER_FAMILY') == 'coupler_low_volt_cascode':
        assert args.final_head_type == os.environ.get('FINAL_HEAD_TYPE', 'old_ideal')
        if 'LINEAR_BIAS' in os.environ:
            assert args.linear_bias == (os.environ['LINEAR_BIAS'].lower() == 'true')
        assert args.measured_activation_scope == os.environ.get('MEASURED_ACTIVATION_SCOPE', 'pc_only')
        assert args.activation_corner == os.environ.get('ACTIVATION_CORNER', 'TT')
        assert args.activation_corner_mode == 'fixed' and not args.ft_corner_coupled_sampling
        assert args.final_eval_only == (os.environ.get('FINAL_EVAL_ONLY', 'false') == 'true')
        for key in ('enable_spin_variation', 'enable_summing_current_noise', 'enable_coupler_noise'):
            assert getattr(args, key) == (os.environ.get(key.upper(), 'true').lower() == 'true')
        assert not args.enable_slow_summing_current and not args.enable_slow_coupler_noise
    return readable_checkpoint(source)


def check_evaluation(script, namespace, args):
    from data_utils import MC45CornerData
    catalog = MC45CornerData(
        args.mc_45_corner_dir,
        spin_variation_source=args.mc_spin_variation_source,
        dtc_pulse_width_variation_source=args.mc_dtc_pulse_width_variation_source,
        relu_monte_carlo_source=args.mc_relu_monte_carlo_source,
        coupler_nonlinear_variation_source=args.mc_coupler_nonlinear_variation_source,
        coupler_nonlinear_variation_quantity=args.mc_coupler_nonlinear_variation_quantity,
        coupler_nominal_R=args.mc_coupler_nominal_R)
    assert len(catalog.corners) == 45
    assert args.n_trials > 0 and args.n_trials == int(os.environ.get('N_TRIALS') or '1')
    expected_fusion = os.environ.get('FUSE_MEASURED_ACTIVATION', 'true').lower() in ('yes', 'true', 't', '1')
    assert args.fuse_measured_activation == expected_fusion
    requested = {name.upper() for name in args.corner_ids} if args.corner_ids else None
    corners = [(i, corner) for i, corner in enumerate(catalog.corners)
               if requested is None or corner['id'] in requested]
    if requested is not None and len(corners) != len(requested):
        raise ValueError('One or more requested corner IDs are unknown.')
    captured = []
    if script == "scripts/run_toggle_nonideality_ablation.py":
        for i, corner in corners:
            command, _ = namespace["build_corner_command"](args, corner, i)
            captured.append(command)
        child = "ode_inference.py"
    else:
        class Captured(Exception):
            pass

        def capture(command, **kwargs):
            captured.append(command)
            raise Captured

        def log_open(path, mode="r", *a, **kw):
            if mode == "w":
                return io.StringIO()
            return original_open(path, mode, *a, **kw)

        original_open = Path.open
        for _, corner in corners:
            with patch("subprocess.Popen", capture), patch.object(Path, "open", log_open):
                try:
                    namespace["run_corner"](args, corner, [None] * args.n_trials)
                except Captured:
                    pass
        child = "baseline/evaluate_physical_feedforward_cifar.py"
    child_namespace = runpy.run_path(str(ROOT / child), run_name="launch_preflight")
    for (_, corner), command in zip(corners, captured):
        start = command.index(child)
        with patch.object(sys, "argv", command[start:]):
            resolved = child_namespace["parse_args"]()
        assert resolved.fuse_measured_activation == args.fuse_measured_activation
        trial_count = (resolved.noisy_trials if child == 'ode_inference.py' else resolved.n_trials)
        assert trial_count == args.n_trials
        assert Path(resolved.nonlinear_R_table).is_file()
        assert Path(resolved.activation_curve_path).is_file()
        assert len(corner["coupler"]["curve_indices"]) == 100
        if os.environ.get('COUPLER_FAMILY') == 'coupler_low_volt_cascode':
            assert args.mc_relu_monte_carlo_source == os.environ.get('MC_RELU_MONTE_CARLO_SOURCE', 'relu_monteCarlo')
            assert resolved.nonlinear_R_curve_sharing == 'per_coupler'
            assert resolved.activation_curve_sharing == 'per_spin'
            assert resolved.enable_dtc_nonideality and resolved.enable_measured_pooling
            assert resolved.final_head_type == os.environ.get('FINAL_HEAD_TYPE', 'old_ideal')
            for key in ('enable_spin_variation', 'enable_summing_current_noise', 'enable_coupler_noise'):
                assert getattr(resolved, key) == (os.environ.get(key.upper(), 'true').lower() == 'true')
    assert len(captured) == len(corners)
    return len(captured)


def expected_ft_checkpoint(script, namespace, args):
    from input_preprocessing import append_preprocessing_suffix, resolve_preprocessing
    selection = ft_checkpoint_selection(args)
    if script == "train_ode_cifar.py":
        # Match train_ode_cifar.main: inheritance comes from the source root,
        # including when --input_quant_bits none was explicitly forwarded.
        source = args.save_path if args.model_name is not None else ""
        bits, center = resolve_preprocessing(source, args.input_quant_bits, args.center_student_input)
        output = append_preprocessing_suffix(args.output_save_path or args.save_path, bits, center)
        name = namespace["_constr_model_name"](args, rep=1)
        return Path(output) / name / (name + f"_{selection}_ckpt.pth")
    bits, center = resolve_preprocessing(args.resume_checkpoint,
                                        args.input_quant_bits, args.center_student_input)
    output = append_preprocessing_suffix(args.output_dir, bits, center)
    name = f"{args.case}_{args.dataset}_{args.model_name}"
    return Path(output) / args.dataset / args.case / args.model_name / name / (name + f"_full_param_{selection}_ckpt.pth")


def main():
    arguments = sys.argv[1:]
    if arguments[0] == "--check-handoff":
        records = [json.loads(line.split(" ", 1)[1])
                   for line in Path(arguments[1]).read_text().splitlines()
                   if line.startswith("PREFLIGHT_PASS ")]
        assert len(records) in (2, 3)
        assert all(Path(records[0]["expected_checkpoint"]) == Path(r["checkpoint"])
                   for r in records[1:])
        print("PREFLIGHT_HANDOFF_PASS " + records[1]["checkpoint"])
        return
    if arguments[0] == "-u":
        arguments.pop(0)
    script = arguments.pop(0)
    function = "get_args" if script == "train_ode_cifar.py" else "parse_args"
    namespace, args = parse(script, arguments, function)
    if script in ("train_ode_cifar.py", "baseline/train_baseline_cifar.py"):
        source = check_training(script, namespace, args)
        expected = expected_ft_checkpoint(script, namespace, args)
        print("PREFLIGHT_PASS " + json.dumps({"script": script, "source": source,
              "singleton": args.nonlinear_R_table,
              "epochs": (args.num_epochs if script == 'train_ode_cifar.py' else namespace['parse_kv_overrides'](args.override)['num_epochs']),
              "expected_checkpoint": str(expected)}))
    else:
        corners = check_evaluation(script, namespace, args)
        checkpoint = (str(Path(args.model_dir) / args.model_name / (args.model_name + f"_{args.ckpt}_ckpt.pth"))
                      if script == "scripts/run_toggle_nonideality_ablation.py" else args.checkpoint)
        print("PREFLIGHT_PASS " + json.dumps({"script": script, "corners": corners,
              "trials": args.n_trials, "family": args.mc_coupler_nonlinear_variation_source,
              "checkpoint": checkpoint}))


if __name__ == "__main__":
    main()
