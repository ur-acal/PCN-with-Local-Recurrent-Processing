#!/usr/bin/env python3
"""Evaluate a physically fine-tuned pre-activation feedforward CIFAR CNN."""

import argparse
import copy
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import baseline.cifar_resnet  # noqa: F401 -- registers models
from baseline.baseline_cifar_configs import (
    RGGB_DEFAULTS,
    build_model,
    get_baseline_config,
)
from feedforward_validation import FeedForwardCNNValidator
from bn_recalibration import recalibrate_batchnorm
from data_utils import MISMATCH_LEVELS_5b
from inference_utils import get_bn_calibration_data, get_test_data
from input_preprocessing import resolve_preprocessing, resolve_student_normalization
from measured_activation import (
    configure_feedforward_measured_activation,
    feedforward_measured_activation_factory,
)
from measured_pooling import configure_feedforward_measured_pooling
from physical_feedforward import (
    convert_wide_resnet_to_physical,
    iter_physical_wrappers,
    prepare_flattened_qat_for_pulse_inference,
)


def str2bool(value):
    return str(value).lower() in ("yes", "true", "t", "1")


def optional_int(value):
    return None if str(value).strip().lower() in {"", "none", "auto"} else int(value)


def optional_bool(value):
    if str(value).strip().lower() in {"", "none", "auto"}:
        return None
    return str2bool(value)


def index_list(value):
    if value is None or str(value).strip().lower() in {"", "none"}:
        return None
    return [int(item) for item in str(value).split(",")]


def classify_checkpoint_state_dict(state_dict):
    """Distinguish unwrapped digital weights from the two physical formats."""
    keys = tuple(state_dict)
    wrapped = any(".ode_block." in key for key in keys)
    parametrized = any(
        ".parametrizations.weight.original" in key for key in keys)
    if parametrized and not wrapped:
        raise ValueError(
            "Unsupported checkpoint: parametrized weights are not inside "
            "feedforward physical wrappers.")
    if wrapped:
        return "physical_full_param" if parametrized else "physical_flat"
    return "digital"


@torch.no_grad()
def prepare_flattened_checkpoint_for_evaluation(
        model, *, physical_level, tc_feedforward):
    """Restore runtime-only weight state for a flattened QAT checkpoint."""
    if not tc_feedforward and int(physical_level) == 3:
        prepare_flattened_qat_for_pulse_inference(model)
        return
    for wrapper in iter_physical_wrappers(model):
        wrapper.block._uses_quantized_weight_scale = True
        for name, module in (("conv1", wrapper.block.conv1),
                             ("conv2", wrapper.block.conv2)):
            if module is not None:
                wrapper.block.clean_params[name].copy_(module.weight.detach())


def parse_args():
    p = argparse.ArgumentParser()
    from final_linear import add_final_head_args
    add_final_head_args(p)
    from wta import add_wta_args
    add_wta_args(p)
    p.add_argument('--measured_activation_scope', choices=('all', 'pc_only'),
                   default=os.environ.get('MEASURED_ACTIVATION_SCOPE') or None)
    p.add_argument("--model_name", required=True)
    p.add_argument("--wrn_depth", type=int, default=None)
    p.add_argument("--intermediate_activation", choices=("relu", "relu6"), default=None)
    p.add_argument("--final_dropout_rate", type=float, default=None)
    p.add_argument("--evaluation_split", choices=("test", "train"), default="test")
    p.add_argument("--selection_samples", type=int, default=1280)
    p.add_argument("--wrn_first_stage_channels", type=int, default=None)
    p.add_argument(
        "--linear_bias", type=str2bool,
        default=str2bool(os.environ.get("LINEAR_BIAS", "true")))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar100")
    p.add_argument("--img_type", default="CiFAIR")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_eval_batches", type=int, default=0)
    p.add_argument("--expanded_weight_dir", default="./expanded_weights/feedforward")
    p.add_argument("--result_path", default="./results/feedforward_physical_eval")
    p.add_argument("--n_trials", type=int, default=1)
    p.add_argument("--physical_level", type=int, choices=(2, 3), default=3)
    p.add_argument("--physical", type=str2bool, default=True)
    p.add_argument(
        "--checkpoint_kind",
        choices=("auto", "digital", "unitless_physical", "physical_flat",
                 "physical_full_param"),
        default="auto",
        help=("Override checkpoint semantics. Unitless feedforward pretraining "
              "checkpoints are structurally wrapped but are not physical-QAT "
              "checkpoints, so they require unitless_physical."))
    p.add_argument("--R", type=float, default=50e3)
    p.add_argument("--C", type=float, default=500e-15)
    p.add_argument("--v_dd", type=float, default=0.1)
    p.add_argument("--one_over_q", type=float, default=1.0)
    p.add_argument("--w_bits", type=int, default=5)
    p.add_argument("--weight_quant_factor_bits", type=int, default=1)
    p.add_argument("--noise_level", type=float, default=0.0)
    p.add_argument("--mismatch_type", choices=("mul", "add"), default="mul")
    p.add_argument("--diff_mismatch", type=str2bool, default=False)
    p.add_argument("--toggle_timing_mode", choices=("derived", "fixed"), default="derived")
    p.add_argument("--toggle_y_time", type=float, default=5e-9)
    p.add_argument("--z_over_y_time", type=float, default=1.0)
    p.add_argument("--enob", type=optional_int, default=8)
    p.add_argument("--input_quant_bits", type=optional_int, default=None)
    p.add_argument("--center_student_input", type=optional_bool, default=None)
    p.add_argument("--normalize_student_input", type=optional_bool, default=None)
    p.add_argument("--enable_spin_variation", type=str2bool, default=True)
    p.add_argument("--sigma_spin", type=float, default=0.10)
    p.add_argument("--spin_variation_mean", type=float, default=1.0)
    p.add_argument("--spin_variation_seed", type=int, default=None)
    p.add_argument("--enable_summing_current_noise", type=str2bool, default=True)
    p.add_argument("--summing_current_p", type=float, default=0.6e-12)
    p.add_argument("--summing_noise_seed", type=int, default=None)
    p.add_argument("--enable_coupler_noise", type=str2bool, default=True)
    p.add_argument("--coupler_noise_p", type=float, default=0.6e-12)
    p.add_argument("--coupler_noise_seed", type=int, default=None)
    p.add_argument("--enable_slow_summing_current", type=str2bool, default=False)
    p.add_argument("--slow_summing_current", type=float, default=2.47e-9)
    p.add_argument("--enable_slow_coupler_noise", type=str2bool, default=False)
    p.add_argument("--slow_coupler_noise", type=float, default=2.47e-9)
    p.add_argument("--enable_dtc_nonideality", type=str2bool, default=True)
    p.add_argument("--dtc_leading_edge_variation_std", type=float, default=0.0)
    p.add_argument("--dtc_width_variation_mean", type=float, default=0.0)
    p.add_argument("--dtc_width_variation_std", type=float, default=0.018)
    p.add_argument("--dtc_leading_edge_jitter_std", type=float, default=0.005)
    p.add_argument("--dtc_falling_edge_jitter_std", type=float, default=0.005)
    p.add_argument("--dtc_timing_seed", type=int, default=None)
    p.add_argument("--enable_measured_activation", type=str2bool, default=True)
    p.add_argument("--activation_curve_path", default=str(
        PROJECT_ROOT / "hardware_data" / "relu_current_0p2uA_finer.csv"))
    p.add_argument("--activation_corner", default="TT")
    p.add_argument('--activation_corner_mode', default='fixed',
                   choices=('fixed', 'random_per_forward'))
    p.add_argument('--activation_random_curve_sharing', default=None,
                   choices=('per_model', 'per_layer', 'per_spin'))
    p.add_argument('--ft_corner_coupled_sampling', type=str2bool, default=False)
    p.add_argument('--selection_training_hardware', type=str2bool, default=False)
    p.add_argument("--activation_curve_sharing", default="per_model",
                   choices=("per_model", "per_layer", "per_spin"))
    p.add_argument("--activation_curve_seed", type=int, default=None)
    p.add_argument("--activation_mc_curve_indices", type=index_list, default=None)
    p.add_argument("--activation_interpolation", default="piecewise_linear",
                   choices=("piecewise_linear", "cubic_bspline"))
    p.add_argument("--fuse_measured_activation", type=str2bool, default=True)
    p.add_argument("--activation_spline_parameters", type=int, default=10)
    p.add_argument("--activation_fit_constraint", default="auto",
                   choices=("none", "nonnegative", "auto"))
    p.add_argument("--activation_normalize_positive_endpoint",
                   type=str2bool, default=False)
    p.add_argument("--compile_measured_activation", type=str2bool, default=False)
    p.add_argument("--enable_nonlinear_R", type=str2bool, default=True)
    p.add_argument("--nonlinear_R_table", default=str(
        PROJECT_ROOT / "hardware_data" / "mc_45_corners" / "coupler_monte"))
    p.add_argument("--nonlinear_R_mc_quantity", default="conductance",
                   choices=("conductance", "resistance"))
    p.add_argument("--nonlinear_R_curve_sharing", default="per_coupler")
    p.add_argument("--nonlinear_R_curve_sampling", default="empirical_with_replacement")
    p.add_argument("--nonlinear_R_curve_seed", type=int, default=None)
    p.add_argument("--nonlinear_R_curve_bank_indices", type=index_list, default=None)
    p.add_argument("--nonlinear_R_curve_edge_chunk_size", type=int, default=65536)
    p.add_argument("--mul_mismatch_mode", default="static_mismatch")
    p.add_argument("--enable_measured_pooling", type=str2bool, default=True)
    p.add_argument("--data_seed", type=int, default=None)
    p.add_argument("--bn_recalibrate", type=str2bool, default=False)
    p.add_argument("--bn_calibration_batch_size", type=int, default=128)
    p.add_argument("--bn_calibration_samples", type=optional_int, default=None)
    p.add_argument("--use_expanded_weights", type=str2bool, default=True)
    p.add_argument(
        "--expanded_gaussian_curve_cpu_offload", type=str2bool,
        default=False,
        help="Offload static expanded Gaussian per-coupler curves to CPU.")
    p.add_argument("--nonlinear_R_train_mode", default="none",
                   choices=("none", "exact_curve", "mean"))
    p.add_argument("--nonlinear_R_corner_range", default="all")
    from tc_feedforward_cli import add_arguments, initialize_args
    add_arguments(p)
    return initialize_args(p.parse_args())


@torch.no_grad()
def evaluate(model, loader, device, max_eval_batches=0, wta=None):
    total = correct = 0
    progress = tqdm(loader)
    for batch_index, (inputs, targets) in enumerate(progress):
        inputs = inputs.to(device)
        targets = targets.to(device)
        if wta is None:
            predicted = model(inputs).argmax(1)
        else:
            output, result = wta.forward(model, inputs)
            predicted = result.predicted
            wta.record(result, targets, output)
        correct += predicted.eq(targets).sum().item()
        total += targets.numel()
        progress.set_description("acc={:.4f}%".format(100 * correct / total))
        if max_eval_batches > 0 and batch_index + 1 >= max_eval_batches:
            break
    if wta is not None:
        wta.report()
    return 100 * correct / total


def configure_selection_hardware_sampling(model, args):
    """Score q candidates with FT-mode BN, dropout and hardware sampling.

    This is selection-only. Ordinary inference keeps its static trial defects.
    The no-grad evaluator makes no optimizer updates; candidate-local BN buffers
    are discarded when the next candidate reloads the source checkpoint.
    """
    from ft_corner_sampling import configure_ft_corner_coupled_sampling
    from measured_activation import configure_measured_activation_corner_mode
    model.train()
    if args.ft_corner_coupled_sampling:
        configure_ft_corner_coupled_sampling(
            model, activation_corner_mode=args.activation_corner_mode,
            include_measured_activation=(args.enable_measured_activation and
                args.activation_corner_mode == 'random_per_forward'))
    if args.enable_measured_activation:
        configure_measured_activation_corner_mode(
            model, mode=args.activation_corner_mode,
            sharing=args.activation_random_curve_sharing or args.activation_curve_sharing)


def evaluate_once(args):
    if getattr(args, 'enable_wta', False):
        from wta import WTAConfig, resolve_evaluation_corner
        config = WTAConfig(**{k: getattr(args, 'wta_'+k, v) for k,v in vars(WTAConfig()).items()})
    if args.selection_training_hardware and (
            args.evaluation_split != 'train' or args.physical_level != 2 or
            args.use_expanded_weights or args.bn_recalibrate or args.tc_feedforward):
        raise ValueError(
            'Training-mode selection requires unexpanded toggle L2 '
            'training-subset selection without BN recalibration')
    if args.expanded_gaussian_curve_cpu_offload:
        if args.tc_feedforward and args.nonlinear_R_curve_sampling == 'empirical_with_replacement':
            raise ValueError('Gaussian curve CPU offload does not support empirical TC banks.')
        if not args.use_expanded_weights or not args.enable_nonlinear_R:
            raise ValueError(
                "Expanded Gaussian curve CPU offload requires expanded "
                "nonlinear-R evaluation.")
        if args.nonlinear_R_curve_sharing != "per_coupler":
            raise ValueError(
                "Expanded Gaussian curve CPU offload requires per-coupler curves.")
        if (not args.tc_feedforward and
                (args.physical_level != 3 or
                 args.nonlinear_R_curve_sampling != "multivariate_gaussian")):
            raise ValueError(
                "Generic feedforward curve offload requires pulse Level-3 "
                "evaluation with multivariate-Gaussian sampling.")
    if args.data_seed is not None:
        random.seed(args.data_seed)
        np.random.seed(args.data_seed)
        torch.manual_seed(args.data_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.data_seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = get_baseline_config(
        args.model_name, case="custom_noresize")
    cfg.update(getattr(args, 'model_config_override', {}))
    cfg["wrn_depth"] = args.wrn_depth
    cfg["wrn_first_stage_channels"] = args.wrn_first_stage_channels
    cfg["linear_bias"] = args.linear_bias
    if args.intermediate_activation is not None:
        cfg["intermediate_activation"] = args.intermediate_activation
    if args.final_dropout_rate is not None:
        cfg["final_dropout_rate"] = args.final_dropout_rate
    if args.tc_feedforward:
        cfg["intermediate_activation"] = args.tc_intermediate_activation
    if args.img_type.lower() != "rgb":
        cfg.update(RGGB_DEFAULTS)
    model = build_model(
        args.model_name, cfg, 100 if args.dataset == "cifar100" else 10)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False)
    from measured_pooling import resolve_pooling_args
    resolve_pooling_args(args, checkpoint=checkpoint)
    if getattr(args, 'enable_wta', False) and config.mode == 'nonideal':
        # Rail policy may be inherited from the checkpoint. Resolve the shared
        # corner only after that inheritance, including deliberate overrides.
        resolve_evaluation_corner(args)
    args.normalize_student_input = resolve_student_normalization(
        args.checkpoint, getattr(args, 'normalize_student_input', None))
    print('Student RGB input normalization: {}'.format(args.normalize_student_input), flush=True)
    state_dict = checkpoint.get("net", checkpoint)
    checkpoint_format = classify_checkpoint_state_dict(state_dict)
    if args.checkpoint_kind != "auto":
        checkpoint_format = args.checkpoint_kind
    from final_linear import select_model_head, config_from_args
    inherited_head = checkpoint.get('final_head', {})
    if checkpoint_format == "digital":
        model.load_state_dict(state_dict, strict=True)
    select_model_head(model, args.final_head_type or inherited_head.get('type'),
                      config_from_args(args, inherited_head.get('config')))
    args.measured_activation_scope = args.measured_activation_scope or checkpoint.get('measured_activation_scope', 'pc_only')
    checkpoint_is_full_param = checkpoint_format == "physical_full_param"
    from tc_feedforward_cli import conversion_options
    model = convert_wide_resnet_to_physical(
        model, activation_factory=None,
        resistance_floor_ohms=args.resistance_floor_ohms,
        **conversion_options(args),
        physical_level=args.physical_level, physical=args.physical,
        qat=checkpoint_is_full_param,
        quantize_weights=checkpoint_format == "digital",
        R=args.R, C=args.C, v_dd=args.v_dd,
        one_over_q=args.one_over_q, w_bits=args.w_bits,
        weight_quant_factor_bits=args.weight_quant_factor_bits,
        noise_level=(
            MISMATCH_LEVELS_5b
            if args.diff_mismatch and args.mismatch_type == "mul"
            else args.noise_level),
        mismatch_type=args.mismatch_type,
        toggle_timing_mode=args.toggle_timing_mode,
        toggle_y_time=args.toggle_y_time,
        z_over_y_time=args.z_over_y_time, enob=args.enob,
        enable_spin_variation=args.enable_spin_variation,
        sigma_spin=args.sigma_spin,
        spin_variation_mean=args.spin_variation_mean,
        spin_variation_seed=args.spin_variation_seed,
        enable_summing_current_noise=args.enable_summing_current_noise,
        summing_current_p=args.summing_current_p,
        summing_noise_seed=args.summing_noise_seed,
        enable_coupler_noise=args.enable_coupler_noise,
        coupler_noise_p=args.coupler_noise_p,
        coupler_noise_seed=args.coupler_noise_seed,
        enable_slow_summing_current=args.enable_slow_summing_current,
        slow_summing_current=args.slow_summing_current,
        enable_slow_coupler_noise=args.enable_slow_coupler_noise,
        slow_coupler_noise=args.slow_coupler_noise,
        enable_dtc_nonideality=args.enable_dtc_nonideality,
        dtc_leading_edge_variation_std=args.dtc_leading_edge_variation_std,
        dtc_width_variation_mean=args.dtc_width_variation_mean,
        dtc_width_variation_std=args.dtc_width_variation_std,
        dtc_leading_edge_jitter_std=args.dtc_leading_edge_jitter_std,
        dtc_falling_edge_jitter_std=args.dtc_falling_edge_jitter_std,
        dtc_timing_seed=args.dtc_timing_seed)
    if checkpoint_format != "digital":
        model.load_state_dict(state_dict, strict=True)
    if checkpoint_format == "unitless_physical" and args.physical:
        # A physical-pretraining checkpoint uses physical wrappers only as a
        # unitless reparameterization.  Its BN state is therefore unitless and
        # its weights have not yet been QAT-quantized.  Match the fine-tuning
        # loader before evaluating it in physical coordinates.
        from physical_feedforward import scale_batchnorm_to_physical_domain
        scale_batchnorm_to_physical_domain(
            model, args.v_dd / args.one_over_q, scale_eps=False)
        for wrapper in iter_physical_wrappers(model):
            wrapper.enable_qat_()
    if checkpoint_format == "physical_flat":
        prepare_flattened_checkpoint_for_evaluation(
            model, physical_level=args.physical_level,
            tc_feedforward=args.tc_feedforward)
    model.to(device).eval()
    if args.enable_measured_activation:
        activation_factory = feedforward_measured_activation_factory(
            args.activation_curve_path, args.v_dd,
            corner=args.activation_corner,
            curve_sharing=args.activation_curve_sharing,
            curve_seed=args.activation_curve_seed,
            normalize_positive_endpoint=(
                args.activation_normalize_positive_endpoint),
            interpolation=args.activation_interpolation,
            spline_parameters=args.activation_spline_parameters,
            fit_constraint=args.activation_fit_constraint,
            compile_evaluator=args.compile_measured_activation,
            fuse_measured_activation=args.fuse_measured_activation)
        configure_feedforward_measured_activation(model, activation_factory, scope=args.measured_activation_scope)
    nonlinear_R_package = None
    if args.enable_nonlinear_R and args.nonlinear_R_train_mode != "none":
        if args.physical_level != 2:
            raise ValueError(
                "nonlinear_R_train_mode is only valid for Level-2 evaluation.")
        wrappers = list(iter_physical_wrappers(model))
        nonlinear_R_package = wrappers[0].configure_nonlinear_R_training(
            args.nonlinear_R_table,
            mode=args.nonlinear_R_train_mode,
            corner_range=args.nonlinear_R_corner_range,
            quantity=args.nonlinear_R_mc_quantity,
            curve_seed=args.nonlinear_R_curve_seed)
        for wrapper in wrappers[1:]:
            wrapper.install_nonlinear_R_training_package(
                nonlinear_R_package)
    elif args.enable_nonlinear_R:
        wrappers = list(iter_physical_wrappers(model))
        nonlinear_R_package = wrappers[0].configure_nonlinear_R_inference(
            args.nonlinear_R_table,
            quantity=args.nonlinear_R_mc_quantity,
            curve_sharing=args.nonlinear_R_curve_sharing,
            curve_sampling=args.nonlinear_R_curve_sampling,
            curve_seed=args.nonlinear_R_curve_seed,
            curve_edge_chunk_size=args.nonlinear_R_curve_edge_chunk_size,
            curve_indices=args.nonlinear_R_curve_bank_indices,
            mul_mismatch_mode=args.mul_mismatch_mode)
        for wrapper in wrappers[1:]:
            wrapper.install_nonlinear_R_inference_package(
                nonlinear_R_package)
    if args.enable_measured_pooling and args.measured_pooling_mode == 'buffer':
        from measured_pooling import buffer_pooling_options
        configure_feedforward_measured_pooling(model, enable_nonideality=True,
            seed=args.nonlinear_R_curve_seed, corner_range=args.nonlinear_R_corner_range,
            **buffer_pooling_options(args, evaluation=True))
    elif args.enable_measured_pooling and args.tc_feedforward:
        from tc_feedforward_cli import configure_pooling
        configure_pooling(model, args)
    elif args.enable_measured_pooling:
        pooling_curve_path = args.nonlinear_R_table
        pooling_curve_gaussian = None
        if args.nonlinear_R_train_mode != "none":
            configure_feedforward_measured_pooling(
                model, enable_nonideality=True,
                curve_path=pooling_curve_path,
                quantity=args.nonlinear_R_mc_quantity,
                nominal_R=args.R,
                seed=args.nonlinear_R_curve_seed,
                training_curve_mode=args.nonlinear_R_train_mode,
                corner_range=args.nonlinear_R_corner_range)
        elif args.nonlinear_R_curve_sampling == "multivariate_gaussian":
            pooling_curve_path = None
            pooling_curve_gaussian = (
                None if nonlinear_R_package is None
                else nonlinear_R_package.get("curve_gaussian"))
            if pooling_curve_gaussian is None:
                raise ValueError(
                    "Gaussian measured pooling requires nonlinear-R "
                    "Gaussian curve sampling.")
        if args.nonlinear_R_train_mode == "none":
            configure_feedforward_measured_pooling(
                model, enable_nonideality=True,
                curve_path=pooling_curve_path,
                curve_gaussian=pooling_curve_gaussian,
                resistance_floor_ohms=args.resistance_floor_ohms,
                quantity=args.nonlinear_R_mc_quantity,
                nominal_R=args.R,
                seed=args.nonlinear_R_curve_seed,
                curve_indices=args.nonlinear_R_curve_bank_indices)

    model.to(device).eval()

    from final_linear import configure_feedforward_head
    configure_feedforward_head(model, args, physical=args.physical)
    if args.selection_training_hardware:
        configure_selection_hardware_sampling(model, args)
    if args.evaluation_split == "train":
        loader = get_bn_calibration_data(
            bs=args.batch_size, n_samples=args.selection_samples,
            img_type=args.img_type, task=args.dataset,
            input_quant_bits=args.input_quant_bits,
            center_student_input=args.center_student_input,
            normalize_student_input=args.normalize_student_input,
            noisy_inp=True)
    else:
        loader = get_test_data(
            test_bs=args.batch_size, img_type=args.img_type,
            task=args.dataset, shuffle=False,
            input_quant_bits=args.input_quant_bits,
            center_student_input=args.center_student_input,
            normalize_student_input=args.normalize_student_input)
    os.makedirs(args.result_path, exist_ok=True)
    validator = None
    if args.use_expanded_weights:
        validator = FeedForwardCNNValidator(
            model, args.expanded_weight_dir, device, loader,
            args.result_path,
            expanded_gaussian_curve_cpu_offload=(
                args.expanded_gaussian_curve_cpu_offload))
        if args.tc_feedforward:
            # Expansion installs new modules; eval mode enables fused TC inference.
            model.eval()
    from compute_time_variation import configure as configure_compute_time
    configure_compute_time(model, args)
    if args.bn_recalibrate:
        calibration_loader = get_bn_calibration_data(
            bs=args.bn_calibration_batch_size,
            n_samples=args.bn_calibration_samples,
            img_type=args.img_type,
            task=args.dataset,
            input_quant_bits=args.input_quant_bits,
            center_student_input=args.center_student_input,
            normalize_student_input=args.normalize_student_input)
        stats = recalibrate_batchnorm(model, calibration_loader, device)
        print(
            "BN recalibration: batchnorms={num_batchnorms}, "
            "batches={num_batches}, samples={num_samples}".format(**stats),
            flush=True)
    if args.data_seed is not None:
        random.seed(args.data_seed)
        np.random.seed(args.data_seed)
        torch.manual_seed(args.data_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.data_seed)
    try:
        from wta import make_wta
        wta = make_wta(model, args)
        if wta is None:
            # Existing diagnostics replace evaluate with a four-argument probe.
            accuracy = evaluate(model, loader, device, args.max_eval_batches)
        else:
            accuracy = evaluate(model, loader, device, args.max_eval_batches, wta=wta)
        if args.tc_feedforward:
            import json
            ref = next(model.parameters())
            durations = [{stage: float(w.block._stage_duration(ref, stage))
                          for stage in ('z', 'y')
                          if stage == 'z' or w.block.conv2 is not None}
                         for w in iter_physical_wrappers(model)]
            metadata = dict(
                options=vars(args), accuracy_percent=accuracy,
                integration_seconds=durations,
                stage_labels={'z': 'conv1', 'y': 'conv2'},
                hardware_model=(
                    'TC resistance-coded, constant-input capacitor integration'))
            from compute_time_variation import records
            metadata['compute_time_variation'] = records(model)
            (Path(args.result_path)/'tc_trial_metadata.json').write_text(
                json.dumps(metadata, indent=2, default=str))
        return accuracy
    finally:
        if validator is not None:
            validator.close_curve_stager()


def trial_args(args, trial_index):
    current = copy.copy(args)
    for name in (
            "data_seed", "spin_variation_seed", "summing_noise_seed",
            "coupler_noise_seed", "dtc_timing_seed",
            "activation_curve_seed", "nonlinear_R_curve_seed"):
        value = getattr(current, name)
        if value is not None:
            setattr(current, name, int(value) + trial_index)
    if getattr(args, 'enable_wta', False):
        current.wta_seed = getattr(args, 'wta_seed', 0) + trial_index
    if args.activation_mc_curve_indices is not None:
        current.activation_corner = "MC{}".format(
            args.activation_mc_curve_indices[trial_index] + 1)
    if args.n_trials > 1:
        current.result_path = str(Path(args.result_path) / str(trial_index))
    return current


def main():
    args = parse_args()
    if args.n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    if (args.activation_mc_curve_indices is not None and
            len(args.activation_mc_curve_indices) != args.n_trials):
        raise ValueError(
            "activation_mc_curve_indices must contain one index per trial.")
    args.input_quant_bits, args.center_student_input = resolve_preprocessing(
        args.checkpoint, args.input_quant_bits, args.center_student_input)
    for index in range(args.n_trials):
        accuracy = evaluate_once(trial_args(args, index))
        print("trial {}: accuracy={:.4f}%".format(
            index, accuracy), flush=True)
        if args.n_trials == 1:
            print("accuracy={:.4f}%".format(accuracy), flush=True)


if __name__ == "__main__":
    main()
