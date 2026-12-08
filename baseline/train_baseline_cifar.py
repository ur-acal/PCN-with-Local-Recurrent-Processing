#!/usr/bin/env python3
"""
Config-driven CIFAR baseline launcher using the existing timm-style trainers.

This script does NOT implement a training loop. It only:
    1. chooses the correct CIFAR baseline config,
    2. builds the model,
    3. applies CIFAR adaptation when needed,
    4. passes hyperparameters to TrainerCiFarTimmStyle,
    5. calls trainer.train().
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from pprint import pprint

import timm
import numpy as np
import torch
import torch.nn as nn

# This file is intended to live inside baseline/ while trainer.py lives one level up:
#   project/
#     trainer.py
#     baseline/
#       train_baseline_cifar_with_trainer.py
#       baseline_cifar_configs.py
#       cifar_resnet.py
#       adapt_model_cifar.py
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cifar_validation import require_matching_validation_split

# Required local baseline utilities.
# Make sure baseline/__init__.py exists.
import baseline.cifar_resnet  # registers custom CIFAR models into timm
from baseline.baseline_cifar_configs import (
    RGB_MID_AUG,
    RGGB_DEFAULTS,
    RGGB_MID_AUG,
    RGGB_MILD_AUG,
    RGGB_NO_AUG,
    RGGB_TO_RGB_EXTRAS,
    build_model,
    get_baseline_config,
)
from measured_activation import (
    configure_feedforward_activation_pullback,
    configure_feedforward_measured_activation,
    configure_measured_activation_corner_mode,
    feedforward_measured_activation_factory,
)
from measured_pooling import configure_feedforward_measured_pooling
from input_preprocessing import (
    append_preprocessing_suffix,
    resolve_preprocessing,
    resolve_student_normalization,
    write_run_config,
)
from train_ode_cifar import build_teacher_model, evaluate_teacher, _get_feature_kd_trainer
from trainer_timm import TrainerCiFarTimmStyleReviewKD



def str2bool(v: str) -> bool:
    return v.lower() in ("yes", "true", "t", "1")


def optional_int(v):
    return None if str(v).strip().lower() in {"", "none", "auto"} else int(v)


def optional_bool(v):
    if str(v).strip().lower() in {"", "none", "auto"}:
        return None
    return str2bool(v)


def scale_train_recipe_value(v):
    text = str(v).strip().lower()
    if text in {"", "none", "false", "f", "no", "off", "0"}:
        return 0.0
    if text in {"true", "t", "yes", "on"}:
        return 1.0
    value = float(text)
    if not np.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(
            "scale_train_recipe must be nonnegative.")
    return value


class TrainerCiFarTimmStyleFeedForwardReviewKD(
        TrainerCiFarTimmStyleReviewKD):
    """ReviewKD feature capture for CIFAR ResNet/WRN students."""

    def _student_forward_feature_kd(self, inputs):
        inputs = self._prepare_student_inputs(inputs)
        required = ("layer1", "layer2", "layer3", "global_pool")
        if not all(hasattr(self.model, name) for name in required):
            raise ValueError(
                "Feedforward ReviewKD requires layer1/layer2/layer3/global_pool.")

        stage_features = []
        pooled_features = []
        handles = []

        def stage_hook(_module, _inputs, output):
            stage_features.append(self._require_feature_tensor(
                output, "ReviewKD feedforward stage"))

        def pool_hook(_module, _inputs, output):
            pooled_features.append(self._require_feature_tensor(
                output, "ReviewKD feedforward pooling"))

        for name in ("layer1", "layer2", "layer3"):
            handles.append(getattr(self.model, name).register_forward_hook(
                stage_hook))
        handles.append(self.model.global_pool.register_forward_hook(pool_hook))
        try:
            outputs = (
                self.noisy_model(inputs)
                if self.noisy_model is not None and self.model.training
                else self.model(inputs))
        finally:
            for handle in handles:
                handle.remove()

        features = stage_features + pooled_features
        if len(features) < self.reviewkd_num_stages:
            raise RuntimeError(
                "ReviewKD requested {} stages, but feedforward capture produced {}."
                .format(self.reviewkd_num_stages, len(features)))
        return outputs, features[-self.reviewkd_num_stages:]


def get_feedforward_kd_trainer(args):
    if "reviewkd" in str(args.distill_method).lower():
        return TrainerCiFarTimmStyleFeedForwardReviewKD
    return _get_feature_kd_trainer(args)


def parse_kv_overrides(s: str) -> dict:
    """
    Parse simple key=value,key2=value2 overrides.

    Values are parsed as bool/int/float/string in that order.
    Example:
        --override "lr=0.05,num_epochs=300,batch_size=256"
    """
    if not s:
        return {}

    out = {}
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip()

        if val.lower() in {"true", "false"}:
            out[key] = val.lower() == "true"
            continue
        try:
            out[key] = int(val)
            continue
        except ValueError:
            pass
        try:
            out[key] = float(val)
            continue
        except ValueError:
            pass
        out[key] = val

    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Train CIFAR baseline using TrainerCiFarTimmStyle.")
    from final_linear import add_final_head_args
    add_final_head_args(parser)
    parser.add_argument('--measured_activation_scope', choices=('all', 'pc_only'),
                        default=os.environ.get('MEASURED_ACTIVATION_SCOPE') or None)

    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--wrn_depth", type=int, default=None)
    parser.add_argument("--wrn_first_stage_channels", type=int, default=None)
    parser.add_argument(
        "--linear_bias", type=str2bool,
        default=str2bool(os.environ.get("LINEAR_BIAS", "true")))
    parser.add_argument("--dataset", type=str,
                        choices=["cifar10", "cifar100", "cifair10", "cifair100"], required=True)
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument(
        "--validation_mode", type=str2bool,
        default=None,
        help="Select checkpoints on a persistent 5k split of the CIFAR training set. "
             "Validation-aware launchers must pass this argument explicitly.")
    parser.add_argument(
        "--validation_manifest", type=str,
        default=os.environ.get("VALIDATION_MANIFEST"),
        help="Optional split manifest path; defaults to ../data/validation_splits/.")
    parser.add_argument(
        "--validation_split_seed", type=int,
        default=int(os.environ.get("VALIDATION_SPLIT_SEED", "4096")))
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--final_eval_only", type=str2bool, default=False,
                        help="Skip test-set model selection and evaluate once after the final epoch.")
    parser.add_argument("--health_check_epochs", default="",
                        help="Comma-separated epochs for deterministic training-subset checks.")
    parser.add_argument("--health_check_batches", type=int, default=4)
    parser.add_argument("--health_check_seed", type=int, default=4096)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4096)
    parser.add_argument('--noise_level', default=None, type=float,
                        help='noise level in noise inject training. None means normal training without noise injection')
    parser.add_argument('--noise_type', default='mul', type=str, choices=['mul', 'add'],
                        help='Multiplicative or additive noise')

    parser.add_argument("--img_type", default="rgb",
                        help="Input data type: rgb, scanGFI, raw, _raw, or CiFAIR.")
    parser.add_argument("--rggb_to_rgb", type=str2bool, default=False)
    parser.add_argument("--normalize_student_input", type=optional_bool, default=None,
                        help="RGB normalization; auto inherits checkpoint metadata, otherwise defaults to true.")
    parser.add_argument("--timm_aug_level", default="none",
                        choices=("none", "no_aug", "mild", "mid", "rgb_mid"))
    parser.add_argument("--timm_re_prob", type=float, default=None)

    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--teacher_arch", default=None)
    parser.add_argument("--teacher_arch_source", default="auto",
                        choices=("auto", "torchvision", "hankyul2"))
    parser.add_argument("--teacher_input_size", type=int, default=224)
    parser.add_argument("--teacher_center_crop", type=str2bool, default=True)
    parser.add_argument("--adapt_PIL_teacher", "--adapt_pil_teacher",
                        dest="adapt_PIL_teacher", type=str2bool, default=False)
    parser.add_argument("--orig_t_inp", type=str2bool, default=False)
    parser.add_argument("--distill_method", default="none",
                        choices=("none", "kd", "srrl", "mgd", "reviewkd"))
    parser.add_argument("--distill_alpha", type=float, default=0.3)
    parser.add_argument("--distill_temperature", type=float, default=2.0)
    parser.add_argument("--srrl_weight", type=float, default=1.0)
    parser.add_argument("--mgd_alpha", type=float, default=7e-5)
    parser.add_argument("--mgd_lambda", type=float, default=0.5)
    parser.add_argument("--mgd_mask_mode", default="channel")
    parser.add_argument("--reviewkd_weight", type=float, default=1.0)
    parser.add_argument("--reviewkd_warmup_epochs", type=float, default=20.0)
    parser.add_argument("--reviewkd_num_stages", type=int, default=4)

    # auto means:
    #   custom CIFAR model -> 1a custom_noresize
    #   supported adapted timm model -> 1b adapt_noresize
    #   otherwise -> 2 resize
    parser.add_argument(
        "--case",
        type=str,
        default="auto",
        choices=[
            "auto",
            "custom_noresize",
            "adapt_noresize_scratch",
            "adapt_noresize_finetune",
            "resize_scratch",
            "resize_finetune",
        ],
    )
    parser.add_argument("--pretrained", type=str2bool, default=False)
    parser.add_argument(
        "--prefer_resize",
        type=str2bool,
        default=False,
        help="For supported timm models, choose resize case instead of adapt_noresize when case=auto.",
    )

    parser.add_argument("--output_dir", type=str, default="../checkpoint/baselines/")

    # Simple config override interface. Use this only for experiment-level overrides.
    # Example: --override "lr=0.05,num_epochs=300,batch_size=256"
    parser.add_argument("--override", type=str, default="")
    parser.add_argument("--print_only", type=str2bool, default=False)

    # Separate feedforward physical-finetuning route.  These options are inert
    # for ordinary baseline training.
    parser.add_argument("--resume_checkpoint", default=None)
    parser.add_argument("--physical_feedforward", type=str2bool, default=False)
    parser.add_argument("--physical_pretraining", type=str2bool, default=False)
    parser.add_argument("--physical_level", type=int, choices=(2, 3), default=2)
    parser.add_argument("--R", type=float, default=67e3)
    parser.add_argument("--C", type=float, default=282e-15)
    parser.add_argument("--v_dd", type=float, default=0.1)
    parser.add_argument("--one_over_q", type=float, default=1.0)
    parser.add_argument("--w_bits", type=int, default=5)
    parser.add_argument("--weight_quant_factor_bits", type=int, default=-1)
    parser.add_argument("--pulse_mismatch_training_mode",
                        default="post_quant_amplitude",
                        choices=("post_quant_amplitude", "pre_quant_weight"))
    parser.add_argument("--enob", type=optional_int, default=8)
    parser.add_argument("--toggle_timing_mode", choices=("derived", "fixed"), default="derived")
    parser.add_argument("--toggle_y_time", type=float, default=5e-9)
    parser.add_argument("--z_over_y_time", type=float, default=1.0)
    parser.add_argument("--input_quant_bits", type=optional_int, default=None)
    parser.add_argument("--center_student_input", type=optional_bool, default=None)
    parser.add_argument("--enable_spin_variation", type=str2bool, default=False)
    parser.add_argument("--sigma_spin", type=float, default=0.10)
    parser.add_argument("--spin_variation_mean", type=float, default=1.0)
    parser.add_argument("--spin_variation_seed", type=optional_int, default=None)
    parser.add_argument("--enable_summing_current_noise", type=str2bool, default=False)
    parser.add_argument("--summing_current_p", type=float, default=0.6e-12)
    parser.add_argument("--summing_noise_seed", type=optional_int, default=None)
    parser.add_argument("--enable_coupler_noise", type=str2bool, default=False)
    parser.add_argument("--coupler_noise_p", type=float, default=0.6e-12)
    parser.add_argument("--coupler_noise_seed", type=optional_int, default=None)
    parser.add_argument("--enable_slow_summing_current", type=str2bool, default=False)
    parser.add_argument("--slow_summing_current", type=float, default=2.47e-9)
    parser.add_argument("--enable_slow_coupler_noise", type=str2bool, default=False)
    parser.add_argument("--slow_coupler_noise", type=float, default=2.47e-9)
    parser.add_argument("--enable_dtc_nonideality", type=str2bool, default=False)
    parser.add_argument("--dtc_leading_edge_variation_std", type=float, default=0.0)
    parser.add_argument("--dtc_width_variation_mean", type=float, default=0.0)
    parser.add_argument("--dtc_width_variation_std", type=float, default=0.018)
    parser.add_argument("--dtc_leading_edge_jitter_std", type=float, default=0.005)
    parser.add_argument("--dtc_falling_edge_jitter_std", type=float, default=0.005)
    parser.add_argument("--dtc_timing_seed", type=optional_int, default=None)
    parser.add_argument("--enable_measured_activation", type=str2bool, default=False)
    parser.add_argument("--enable_pretrain_measured_activation",
                        type=str2bool, default=False)
    parser.add_argument("--activation_curve_path", default=str(
        PROJECT_ROOT / "hardware_data" / "relu_current_0p2uA_finer.csv"))
    parser.add_argument("--activation_corner", default="TT")
    parser.add_argument("--activation_corner_mode", default="fixed",
                        choices=("fixed", "random_per_forward"))
    parser.add_argument("--activation_curve_sharing", default="per_model",
                        choices=("per_model", "per_layer", "per_spin"))
    parser.add_argument("--ft_corner_coupled_sampling", type=str2bool, default=False,
                        help="Sample one common MC45 corner per FT forward for empirical banks or TC covariance.")
    parser.add_argument("--activation_random_curve_sharing", default=None,
                        choices=("per_model", "per_layer", "per_spin"),
                        help="Random-per-forward sampling granularity; defaults to activation_curve_sharing.")
    parser.add_argument("--activation_curve_seed", type=int, default=None)
    parser.add_argument("--activation_interpolation", default="piecewise_linear",
                        choices=("piecewise_linear", "cubic_bspline"))
    parser.add_argument("--fuse_measured_activation", type=str2bool, default=True)
    parser.add_argument("--activation_spline_parameters", type=int, default=10)
    parser.add_argument("--activation_fit_constraint", default="auto",
                        choices=("none", "nonnegative", "auto"))
    parser.add_argument("--activation_normalize_positive_endpoint",
                        type=str2bool, default=False)
    parser.add_argument("--compile_measured_activation", type=str2bool, default=False)
    parser.add_argument("--unitless_measured_pullback_mode", default="none",
                        choices=("none", "direct"))
    parser.add_argument("--unitless_pullback_q", type=float, default=None)
    parser.add_argument("--nonlinear_R_train_mode", default="none",
                        choices=("none", "exact_curve", "mean"))
    parser.add_argument("--nonlinear_R_table", default=str(
        PROJECT_ROOT / "hardware_data" / "mc_45_corners" / "coupler_monte"))
    parser.add_argument("--nonlinear_R_mc_quantity", default="conductance",
                        choices=("conductance", "resistance"))
    parser.add_argument("--nonlinear_R_corner_range", default="all")
    parser.add_argument("--nonlinear_R_curve_seed", type=optional_int, default=None)
    parser.add_argument("--nonlinear_R_curve_sharing", default="shared",
                        choices=("shared", "per_coupler", "per_input",
                                 "per_input_output"))
    parser.add_argument("--enable_measured_pooling", type=str2bool, default=False)
    parser.add_argument("--scale_train_recipe", type=scale_train_recipe_value,
                        default=0.0)
    parser.add_argument("--ff_train_scale", type=float, default=1.0)
    parser.add_argument("--fb_train_scale", type=float, default=1.0)

    from tc_feedforward_cli import add_arguments, initialize_args
    add_arguments(parser)
    args = parser.parse_args()
    if args.validation_mode is None:
        if str2bool(os.environ.get("VALIDATION_MODE", "false")):
            parser.error(
                "VALIDATION_MODE=true was inherited, but this launcher did not "
                "pass --validation_mode explicitly. Use a validation-aware "
                "launcher so checkpoint, teacher, log, and result names are isolated.")
        args.validation_mode = False
    return initialize_args(args)


def infer_num_classes(dataset_name: str) -> int:
    from cifar_rgb import cifar_task
    dataset_name = cifar_task(dataset_name)
    if dataset_name == "cifar10":
        return 10
    if dataset_name == "cifar100":
        return 100
    raise ValueError(dataset_name)


def feedforward_fixed_timing_scales(args):
    """Unitless gains of the two physical feedforward stages."""
    if args.toggle_timing_mode != "fixed":
        return 1.0, 1.0
    rc = float(args.R) * float(args.C)
    # conv1 uses the base stage time; conv2 uses z_over_y_time.
    fb_scale = float(args.toggle_y_time) / rc
    ff_scale = float(args.toggle_y_time) * float(args.z_over_y_time) / rc
    return ff_scale, fb_scale


@torch.no_grad()
def scale_feedforward_initial_weights(model, ff_scale, fb_scale):
    from physical_feedforward import iter_physical_blocks
    for block in iter_physical_blocks(model):
        block.conv1.weight.div_(fb_scale)
        if block.conv1.bias is not None:
            block.conv1.bias.div_(fb_scale)
        if block.conv2 is not None:
            block.conv2.weight.div_(ff_scale)
            if block.conv2.bias is not None:
                block.conv2.bias.div_(ff_scale)


def checkpoint_state(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint.get("net", checkpoint)


def is_physical_feedforward_state(state_dict):
    return any(key.endswith(".scale1") or key == "conv1.ode_block.scale1"
               for key in state_dict)


def is_parametrized_weight_state(state_dict):
    return any(".parametrizations.weight.original" in key
               for key in state_dict)


def build_trainer_kwargs(args, cfg: dict, model: nn.Module, teacher_model=None) -> dict:
    """
    Build kwargs for TrainerCiFarTimmStyle.

    The CLI only chooses the baseline/model/config. TrainerCiFar init arguments are
    filled here from the config so the launcher stays simple.
    """
    save_path = os.path.join(args.output_dir, args.dataset, cfg["case"], args.model_name)
    model_save_name = f"{cfg['case']}_{args.dataset}_{args.model_name}"

    trainer_kwargs = dict(
        # Parent TrainerCiFar args.
        model=model,
        model_name=model_save_name,
        save_path=save_path,
        batch_size=cfg["batch_size"],
        optim_type="sgd",  # ignored by TrainerCiFarTimmStyle._get_optimizer
        weight_decay=cfg["weight_decay"],
        learning_rate=cfg["lr"],
        num_epochs=cfg["num_epochs"],
        warmup_epoch=cfg["warmup_epoch"],
        lr_reduce_on=cfg.get("lr_reduce_on", "80,122,150,225,262"),
        test_bs=cfg["test_batch_size"],
        num_workers=args.num_workers,
        max_norm=cfg.get("max_norm", None),
        bias_lr_multiplier=cfg.get("bias_lr_multiplier", 1.0),
        bias_weight_decay=cfg.get("bias_weight_decay", None),
        aug=False,  # transforms are handled by TrainerCiFarTimmStyle
        eval_every=(
            args.eval_every if args.eval_every is not None else
            (2 if args.physical_feedforward and
             not args.physical_pretraining else cfg.get("eval_every", 5))),
        final_eval_only=args.final_eval_only,
        health_check_epochs=args.health_check_epochs,
        health_check_batches=args.health_check_batches,
        health_check_seed=args.health_check_seed,
        img_type=args.img_type,
        dataset_name=args.dataset,
        validation_mode=args.validation_mode,
        validation_data_root=args.data_dir,
        validation_manifest=args.validation_manifest,
        validation_split_seed=args.validation_split_seed,

        # Plain baseline training keeps distill_method=none and teacher_model=None.
        noise_level=(args.noise_level if args.noise_level is not None
                     else cfg.get("noise_level", None)),
        noise_type=(args.noise_type if args.noise_level is not None
                    else cfg.get("noise_type", None)),
        mismatch_levels=None,
        distill_method=args.distill_method,
        distill_alpha=args.distill_alpha,
        distill_temperature=args.distill_temperature,
        teacher_model=teacher_model,
        orig_t_inp=args.orig_t_inp,
        teacher_input_size=args.teacher_input_size,
        teacher_center_crop=args.teacher_center_crop,
        adapt_PIL_teacher=args.adapt_PIL_teacher,
        input_quant_bits=args.input_quant_bits,
        center_student_input=args.center_student_input,
        normalize_student_input=args.normalize_student_input,

        # TrainerCiFarTimmStyle-specific args.
        timm_opt=cfg["timm_opt"],
        momentum=cfg["momentum"],
        timm_sched=cfg["timm_sched"],
        min_lr=cfg["min_lr"],
        warmup_lr=cfg["warmup_lr"],
        timm_aug=True,
        timm_input_size=cfg["timm_input_size"],
        timm_train_scale=cfg["timm_train_scale"],
        timm_train_ratio=cfg["timm_train_ratio"],
        hflip=cfg["hflip"],
        color_jitter=cfg["color_jitter"],
        auto_augment=cfg["auto_augment"],
        re_prob=cfg["re_prob"],
        label_smoothing=cfg["label_smoothing"],
        mixup_alpha=cfg["mixup_alpha"],
        cutmix_alpha=cfg["cutmix_alpha"],

        convert_non_rgb_to_rgb=cfg.get("convert_non_rgb_to_rgb", False),
        non_rgb_spatial_aug=cfg.get("non_rgb_spatial_aug", True),
        non_rgb_crop_padding=cfg.get("non_rgb_crop_padding", 2),
        non_rgb_affine_degrees=cfg.get("non_rgb_affine_degrees", 0),
        non_rgb_affine_translate=cfg.get("non_rgb_affine_translate", None),
        non_rgb_affine_shear=cfg.get("non_rgb_affine_shear", None),

        skip_eval_epochs=cfg["skip_eval_epochs"],
        scale_train_recipe=bool(args.scale_train_recipe),
        ff_train_scale=args.ff_train_scale,
        fb_train_scale=args.fb_train_scale,
        pulse_mismatch_training_mode=args.pulse_mismatch_training_mode,
        save_flattened_and_full_param=(
            args.physical_feedforward and not args.physical_pretraining),
    )

    return trainer_kwargs


def main():
    args = parse_args()
    if args.ft_corner_coupled_sampling and (
            not args.physical_feedforward or args.physical_pretraining or
            args.physical_level != 2):
        raise ValueError("FT corner-coupled sampling requires physical Level-2 fine-tuning")
    from cifar_rgb import cifar_task, require_rgb_alias
    require_rgb_alias(args.dataset, args.img_type)
    if args.dataset.startswith("cifair") and args.physical_feedforward:
        raise ValueError("The ciFAIR dataset aliases currently support digital RGB baselines only; "
                         "existing physical/sensor commands should keep dataset=cifar10/cifar100")
    training_task = cifar_task(args.dataset)
    args.normalize_student_input = resolve_student_normalization(
        args.resume_checkpoint, args.normalize_student_input)
    logging.warning('Student RGB input normalization: %s', args.normalize_student_input)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.physical_feedforward:
        inference_path = args.resume_checkpoint or args.output_dir
        args.input_quant_bits, args.center_student_input = resolve_preprocessing(
            inference_path, args.input_quant_bits,
            args.center_student_input)
        args.output_dir = append_preprocessing_suffix(
            args.output_dir, args.input_quant_bits,
            args.center_student_input)
        write_run_config(
            args.output_dir, args.input_quant_bits,
            args.center_student_input,
            normalize_student_input=args.normalize_student_input)
    img_type_lower = args.img_type.lower()
    if img_type_lower == "cifair":
        args.img_type = "CiFAIR"
    elif img_type_lower in {"scangfi", "raw", "_raw"}:
        args.img_type = "scanGFI"
    elif img_type_lower == "rgb":
        args.img_type = "rgb"
    else:
        raise ValueError("img_type must be rgb, scanGFI/raw, or CiFAIR")

    num_classes = infer_num_classes(args.dataset)
    args.num_classes = num_classes

    extra_overrides = parse_kv_overrides(args.override)
    cfg = get_baseline_config(
        model_name=args.model_name,
        pretrained=args.pretrained,
        case=args.case,
        prefer_resize=args.prefer_resize,
        extra_overrides=extra_overrides,
    )
    cfg["wrn_depth"] = args.wrn_depth
    cfg["wrn_first_stage_channels"] = args.wrn_first_stage_channels
    cfg["linear_bias"] = args.linear_bias
    if args.tc_feedforward:
        cfg["intermediate_activation"] = args.tc_intermediate_activation

    if args.img_type != "rgb" and args.rggb_to_rgb:
        cfg.update(RGGB_TO_RGB_EXTRAS)
    elif args.img_type != "rgb":
        cfg.update(RGGB_DEFAULTS)

    # The augmentation-level selector describes the training recipe, not the
    # input channel layout.  In particular, TC RGB fine-tuning must honor
    # ``no_aug`` in the same way as the PCN entry point.
    if args.timm_aug_level == "no_aug":
        cfg.update(RGGB_NO_AUG)
    elif args.timm_aug_level == "mild":
        cfg.update(RGGB_MILD_AUG)
    elif args.timm_aug_level == "mid":
        cfg.update(RGGB_MID_AUG)
    elif args.timm_aug_level == "rgb_mid":
        cfg.update(RGB_MID_AUG)

    if args.img_type != "rgb":
        # Match the current PCN pretraining default.
        if args.timm_re_prob is None:
            cfg["re_prob"] = 0.0

    if args.timm_re_prob is not None:
        if not 0.0 <= args.timm_re_prob <= 1.0:
            raise ValueError("--timm_re_prob must be between 0 and 1")
        cfg["re_prob"] = args.timm_re_prob

    if (args.physical_pretraining and
            str(cfg.get("timm_sched", "")).lower() == "cosine"):
        cfg["skip_eval_epochs"] = min(
            max(cfg["skip_eval_epochs"], 0.5 * cfg["num_epochs"]),
            0.8 * cfg["num_epochs"])

    distill_enabled = args.distill_method != "none"
    if distill_enabled and not args.teacher_ckpt:
        if args.img_type == "rgb":
            args.teacher_ckpt = (
                f"checkpoint/efficientnet_v2_l_{training_task}_"
                "rgb_OldNoTimm_MatchDistill.pth"
            )
        elif args.img_type == "CiFAIR":
            args.teacher_ckpt = (
                f"checkpoint/efficientnet_v2_l_{args.dataset}_"
                "CiFAIR_OldNoTimm_MatchDistill.pth"
            )
        elif args.dataset == "cifar10":
            args.teacher_ckpt = "checkpoint/b4.pth"
        else:
            args.teacher_ckpt = "checkpoint/b4_100.pth"
    if distill_enabled and not args.teacher_arch:
        args.teacher_arch = (
            "efficientnet-b4"
            if args.img_type == "scanGFI" and args.dataset == "cifar10"
            else "efficientnet_v2_l"
        )
    if distill_enabled:
        # Match the PCN pretraining loader sizing and avoid evaluating the
        # 224x224 EfficientNet teacher with the baseline-only 1024 batch.
        cfg["test_batch_size"] = cfg["batch_size"]

    if args.dataset.startswith("cifair"):
        # Fail before training, not after hundreds of epochs at final testing.
        from cifar_rgb import require_native_rgb_config
        require_native_rgb_config(cfg)
    model = build_model(args.model_name, cfg, num_classes)
    checkpoint = (
        torch.load(
            args.resume_checkpoint, map_location="cpu", weights_only=False)
        if args.resume_checkpoint else None)
    state_dict = (
        checkpoint.get("net", checkpoint)
        if checkpoint is not None else None)
    from measured_pooling import resolve_pooling_args
    resolve_pooling_args(args, checkpoint=checkpoint)
    from voltage_rails import configure_model
    configure_model(model, dict(mode=args.voltage_rail_mode, supplies=args.corner_supply_voltages))
    checkpoint_weight_format = (
        checkpoint.get("checkpoint_weight_format")
        if isinstance(checkpoint, dict) else None)
    from final_linear import select_model_head, config_from_args
    inherited_head = (checkpoint or {}).get('final_head', {})
    select_model_head(model, args.final_head_type or inherited_head.get('type'),
                      config_from_args(args, inherited_head.get('config')))
    args.measured_activation_scope = args.measured_activation_scope or (
        'all' if checkpoint is None else checkpoint.get('measured_activation_scope', 'pc_only'))
    model.measured_activation_scope = args.measured_activation_scope

    if args.physical_feedforward:
        from physical_feedforward import (
            convert_wide_resnet_to_physical,
            iter_physical_blocks,
            iter_physical_wrappers,
        )
        qf_bits = (
            None if args.weight_quant_factor_bits < 0
            else args.weight_quant_factor_bits)
        if args.scale_train_recipe and args.toggle_timing_mode != "fixed":
            raise ValueError(
                "scale_train_recipe requires fixed feedforward timing.")
        if (args.nonlinear_R_train_mode != "none" and
                args.nonlinear_R_curve_sharing != "shared"):
            raise ValueError(
                "Level-2 nonlinear-R training requires "
                "--nonlinear_R_curve_sharing shared.")
        ff_scale, fb_scale = feedforward_fixed_timing_scales(args)
        if args.scale_train_recipe:
            ff_scale *= args.scale_train_recipe
            fb_scale *= args.scale_train_recipe
            args.ff_train_scale = ff_scale
            args.fb_train_scale = fb_scale

        checkpoint_is_physical = (
            state_dict is not None and
            is_physical_feedforward_state(state_dict))
        checkpoint_is_qat = (
            state_dict is not None and
            is_parametrized_weight_state(state_dict))
        checkpoint_is_unitless_physical = (
            checkpoint_is_physical and not checkpoint_is_qat and
            checkpoint_weight_format not in {
                "flattened_quantized", "full_param"})
        if state_dict is not None and not checkpoint_is_physical:
            model.load_state_dict(state_dict, strict=True)
        from tc_feedforward_cli import conversion_options
        model = convert_wide_resnet_to_physical(
            model,
            **conversion_options(args),
            resistance_floor_ohms=args.resistance_floor_ohms,
            activation_factory=None,
            physical_level=args.physical_level,
            physical=not args.physical_pretraining,
            qat=False,
            R=args.R,
            C=args.C,
            v_dd=args.v_dd,
            one_over_q=args.one_over_q,
            w_bits=args.w_bits,
            weight_quant_factor_bits=qf_bits,
            noise_level=(0.0 if args.noise_level is None else args.noise_level),
            mismatch_type=args.noise_type,
            toggle_timing_mode=args.toggle_timing_mode,
            toggle_y_time=args.toggle_y_time,
            z_over_y_time=args.z_over_y_time,
            enob=None if args.physical_pretraining else args.enob,
            enable_spin_variation=(
                False if args.physical_pretraining
                else args.enable_spin_variation),
            sigma_spin=args.sigma_spin,
            spin_variation_mean=args.spin_variation_mean,
            spin_variation_seed=args.spin_variation_seed,
            enable_summing_current_noise=(
                False if args.physical_pretraining
                else args.enable_summing_current_noise),
            summing_current_p=args.summing_current_p,
            summing_noise_seed=args.summing_noise_seed,
            enable_coupler_noise=(
                False if args.physical_pretraining
                else args.enable_coupler_noise),
            coupler_noise_p=args.coupler_noise_p,
            coupler_noise_seed=args.coupler_noise_seed,
            enable_slow_summing_current=(
                False if args.physical_pretraining
                else args.enable_slow_summing_current),
            slow_summing_current=args.slow_summing_current,
            enable_slow_coupler_noise=(
                False if args.physical_pretraining
                else args.enable_slow_coupler_noise),
            slow_coupler_noise=args.slow_coupler_noise,
            enable_dtc_nonideality=(
                False if args.physical_pretraining
                else args.enable_dtc_nonideality),
            dtc_leading_edge_variation_std=args.dtc_leading_edge_variation_std,
            dtc_width_variation_mean=args.dtc_width_variation_mean,
            dtc_width_variation_std=args.dtc_width_variation_std,
            dtc_leading_edge_jitter_std=args.dtc_leading_edge_jitter_std,
            dtc_falling_edge_jitter_std=args.dtc_falling_edge_jitter_std,
            dtc_timing_seed=args.dtc_timing_seed,
        )

        if checkpoint_is_qat:
            for wrapper in iter_physical_wrappers(model):
                wrapper.enable_qat_()
        if checkpoint_is_physical:
            model.load_state_dict(state_dict, strict=True)
            if (not args.physical_pretraining and
                    checkpoint_is_unitless_physical):
                # Conversion already scaled BatchNorm eps, which is not part
                # of state_dict. The unitless checkpoint overwrote only the
                # affine parameters and running statistics, so rescale those.
                from physical_feedforward import (
                    scale_batchnorm_to_physical_domain)
                scale_batchnorm_to_physical_domain(
                    model, args.v_dd / args.one_over_q,
                    scale_eps=False)
        if (args.physical_pretraining and args.scale_train_recipe and
                not checkpoint_is_physical):
            scale_feedforward_initial_weights(model, ff_scale, fb_scale)
        if not args.physical_pretraining and not checkpoint_is_qat:
            for wrapper in iter_physical_wrappers(model):
                wrapper.enable_qat_()

        activation_enabled = (
            args.enable_pretrain_measured_activation
            if args.physical_pretraining else
            args.enable_measured_activation)
        if activation_enabled:
            random_sharing = (args.activation_random_curve_sharing or
                              args.activation_curve_sharing)
            activation_factory = feedforward_measured_activation_factory(
                args.activation_curve_path, args.v_dd,
                corner=args.activation_corner,
                curve_sharing=(random_sharing if args.activation_corner_mode == 'random_per_forward'
                               else args.activation_curve_sharing),
                curve_seed=args.activation_curve_seed,
                normalize_positive_endpoint=(
                    args.activation_normalize_positive_endpoint),
                interpolation=args.activation_interpolation,
                spline_parameters=args.activation_spline_parameters,
                fit_constraint=args.activation_fit_constraint,
                compile_evaluator=args.compile_measured_activation,
                fuse_measured_activation=args.fuse_measured_activation)
            configure_feedforward_measured_activation(
                model, activation_factory, scope=args.measured_activation_scope)
            if args.physical_pretraining:
                pullback_q = (
                    args.unitless_pullback_q
                    if args.unitless_pullback_q is not None else
                    args.v_dd / args.one_over_q)
                configure_feedforward_activation_pullback(
                    model, mode=args.unitless_measured_pullback_mode,
                    q=pullback_q)
            configure_measured_activation_corner_mode(
                model, mode=args.activation_corner_mode,
                sharing=random_sharing)
        if (args.nonlinear_R_train_mode != "none" and
                not args.physical_pretraining):
            wrappers = list(iter_physical_wrappers(model))
            package = wrappers[0].configure_nonlinear_R_training(
                args.nonlinear_R_table,
                mode=args.nonlinear_R_train_mode,
                corner_range=args.nonlinear_R_corner_range,
                quantity=args.nonlinear_R_mc_quantity,
                curve_seed=args.nonlinear_R_curve_seed)
            for wrapper in wrappers[1:]:
                wrapper.install_nonlinear_R_training_package(package)
        if (args.enable_measured_pooling and not args.physical_pretraining
                and args.measured_pooling_mode == 'buffer'):
            from measured_pooling import buffer_pooling_options
            configure_feedforward_measured_pooling(model, enable_nonideality=True,
                seed=args.nonlinear_R_curve_seed, corner_range=args.nonlinear_R_corner_range,
                **buffer_pooling_options(args))
        elif args.enable_measured_pooling and not args.physical_pretraining and args.tc_feedforward:
            from tc_feedforward_cli import configure_pooling
            configure_pooling(model, args)
        elif args.enable_measured_pooling and not args.physical_pretraining:
            configure_feedforward_measured_pooling(
                model, enable_nonideality=True,
                curve_path=args.nonlinear_R_table,
                quantity=args.nonlinear_R_mc_quantity,
                nominal_R=args.R,
                seed=args.nonlinear_R_curve_seed,
                training_curve_mode=(
                    args.nonlinear_R_train_mode
                    if args.nonlinear_R_train_mode != "none"
                    else "exact_curve"),
                corner_range=args.nonlinear_R_corner_range)
        if args.ft_corner_coupled_sampling:
            from ft_corner_sampling import configure_ft_corner_coupled_sampling
            participants = configure_ft_corner_coupled_sampling(
                model, activation_corner_mode=args.activation_corner_mode,
                include_measured_activation=(activation_enabled and
                    args.activation_corner_mode == "random_per_forward"))
            logging.warning("FT corner-coupled sampling enabled across: %s",
                            ", ".join(participants))
    elif state_dict is not None:
        model.load_state_dict(state_dict, strict=True)
    from final_linear import configure_feedforward_head
    if args.physical_feedforward:
        configure_feedforward_head(model, args, physical=not args.physical_pretraining)
        from final_linear import AnalogLinear
        if (args.physical_pretraining and args.scale_train_recipe and state_dict is None
                and isinstance(model.fc, AnalogLinear)):
            with torch.no_grad():
                gain = model.fc.recipe_gain * args.scale_train_recipe
                model.fc.weight.div_(gain)
                if model.fc.bias is not None:
                    model.fc.bias.div_(gain)
    elif model.final_head_type != 'old_ideal':
        raise ValueError('Nonideal feedforward heads require physical_feedforward')
    teacher_model = None
    if distill_enabled and not args.print_only:
        teacher_model = build_teacher_model(
            args,
            student_in_channels=cfg.get("in_chans", 3),
            orig_t_inp=args.orig_t_inp,
        )

    from compute_time_variation import configure as configure_compute_time
    configure_compute_time(model, args)
    trainer_kwargs = build_trainer_kwargs(args, cfg, model, teacher_model)
    trainer_cls = get_feedforward_kd_trainer(args)
    if args.distill_method == "srrl":
        if args.srrl_weight < 0.0:
            raise ValueError("--srrl_weight must be non-negative")
        trainer_kwargs["srrl_beta"] = args.srrl_weight
    elif args.distill_method == "mgd":
        trainer_kwargs.update(
            mgd_alpha=args.mgd_alpha,
            mgd_lambda=args.mgd_lambda,
            mgd_mask_mode=args.mgd_mask_mode,
        )
    elif args.distill_method == "reviewkd":
        trainer_kwargs.update(
            reviewkd_weight=args.reviewkd_weight,
            reviewkd_warmup_epochs=args.reviewkd_warmup_epochs,
            reviewkd_num_stages=args.reviewkd_num_stages,
        )

    os.makedirs(trainer_kwargs["save_path"], exist_ok=True)
    with open(os.path.join(trainer_kwargs["save_path"], "baseline_config.json"), "w") as f:
        json.dump(
            {
                "cfg": cfg,
                "input_quant_bits": args.input_quant_bits,
                "center_student_input": bool(args.center_student_input),
                **({"dataset": args.dataset, "training_dataset": training_task,
                    "evaluation_dataset": args.dataset, "img_type": args.img_type,
                    "normalize_student_input": args.normalize_student_input}
                   if args.dataset.startswith("cifair") else {}),
                "trainer_kwargs_keys": list(trainer_kwargs.keys()),
                "physical_feedforward": (
                    None if not args.physical_feedforward else {
                        "physical_level": args.physical_level,
                        "tc_feedforward": args.tc_feedforward,
                        "tc_method": args.tc_method,
                        "tc_tol": args.tc_tol,
                        "tc_step_size": args.tc_step_size,
                        "tc_num_steps": args.tc_num_steps,
                        "compute_time_fixed_std": args.compute_time_fixed_std,
                        "compute_time_noise_std": args.compute_time_noise_std,
                        "timing_noise_scope": args.timing_noise_scope,
                        "one_shot_conv": args.one_shot_conv,
                        "linear_bias": args.linear_bias,
                        "physical_pretraining": args.physical_pretraining,
                        "R": args.R,
                        "resistance_floor_ohms": args.resistance_floor_ohms,
                        "C": args.C,
                        "v_dd": args.v_dd,
                        "one_over_q": args.one_over_q,
                        "w_bits": args.w_bits,
                        "weight_quant_factor_bits": args.weight_quant_factor_bits,
                        "toggle_timing_mode": args.toggle_timing_mode,
                        "toggle_y_time": args.toggle_y_time,
                        "z_over_y_time": args.z_over_y_time,
                        "scale_train_recipe": args.scale_train_recipe,
                        "input_quant_bits": args.input_quant_bits,
                        "center_student_input": args.center_student_input,
                        "normalize_student_input": args.normalize_student_input,
                        "nonlinear_R_train_mode": args.nonlinear_R_train_mode,
                        "nonlinear_R_table": args.nonlinear_R_table,
                        "enable_measured_activation": args.enable_measured_activation,
                        "enable_pretrain_measured_activation": (
                            args.enable_pretrain_measured_activation),
                        "fuse_measured_activation": (
                            args.fuse_measured_activation),
                        "activation_corner_mode": args.activation_corner_mode,
                        "activation_curve_path": args.activation_curve_path,
                        "activation_curve_sharing": args.activation_curve_sharing,
                        "ft_corner_coupled_sampling": args.ft_corner_coupled_sampling,
                        "activation_random_curve_sharing": args.activation_random_curve_sharing,
                        "unitless_measured_pullback_mode": (
                            args.unitless_measured_pullback_mode),
                        "unitless_pullback_q": args.unitless_pullback_q,
                        "enable_measured_pooling": args.enable_measured_pooling,
                    }),
            },
            f,
            indent=2,
            default=str,
        )

    print("\nResolved baseline config:")
    pprint(cfg)
    print("\nTrainer kwargs:")
    pprint({k: v for k, v in trainer_kwargs.items() if k not in {"model", "teacher_model"}})
    if distill_enabled:
        print("\nResolved distillation config:")
        pprint({
            "teacher_ckpt": args.teacher_ckpt,
            "teacher_arch": args.teacher_arch,
            "teacher_arch_source": args.teacher_arch_source,
            "teacher_input_size": args.teacher_input_size,
            "teacher_center_crop": args.teacher_center_crop,
            "adapt_PIL_teacher": args.adapt_PIL_teacher,
            "orig_t_inp": args.orig_t_inp,
            "distill_method": args.distill_method,
            "distill_alpha": args.distill_alpha,
            "distill_temperature": args.distill_temperature,
            "srrl_weight": args.srrl_weight,
            "mgd_alpha": args.mgd_alpha,
            "mgd_lambda": args.mgd_lambda,
            "mgd_mask_mode": args.mgd_mask_mode,
            "reviewkd_weight": args.reviewkd_weight,
            "reviewkd_warmup_epochs": args.reviewkd_warmup_epochs,
            "reviewkd_num_stages": args.reviewkd_num_stages,
        })

    if args.print_only:
        return

    trainer = trainer_cls(**trainer_kwargs)
    if args.validation_mode:
        if checkpoint is not None:
            require_matching_validation_split(
                checkpoint, trainer.validation_split_metadata,
                "feedforward source checkpoint")
        if teacher_model is not None:
            teacher_checkpoint = torch.load(
                args.teacher_ckpt, map_location="cpu", weights_only=False)
            require_matching_validation_split(
                teacher_checkpoint, trainer.validation_split_metadata,
                "distillation teacher checkpoint")
    if (args.resume_checkpoint is not None and
            hasattr(trainer, "load_feature_kd_from_ckpt")):
        logging.warning(
            "Loading distillation method's auxiliary module for FT.")
        trainer.load_feature_kd_from_ckpt(
            ckpt_path=args.resume_checkpoint)
    if teacher_model is not None:
        evaluate_teacher(teacher_model, trainer)
    trainer.recovery_checkpoint = args.resume_checkpoint
    from tc_empirical import record_bank_identity
    record_bank_identity(args, trainer.model)
    trainer.recovery_config = vars(args).copy()
    trainer.recovery_config["validation_manifest_checksum"] = (
        trainer.validation_split_metadata.get("manifest_checksum")
        if trainer.validation_split_metadata else None)
    from checkpoint_memory_profiler import configure_trainer_checkpointing
    configure_trainer_checkpointing(
        trainer,
        enabled=args.checkpoint_ode_rhs_training,
        portion=args.checkpoint_ode_rhs_portion,
        memory_fraction=getattr(args, "mem_frac", 1.0))
    trainer.train()
    if args.dataset.startswith("cifair"):
        # With validation_mode enabled, the held-out training set selects the
        # checkpoint; the official ciFAIR test set is evaluated only afterward.
        from baseline.evaluate_baseline_cifar import evaluate_checkpoint
        suffix = "_last_ckpt.pth" if trainer.final_eval_only else "_best_ckpt.pth"
        selected = Path(trainer.save_path) / trainer.model_name / (trainer.model_name + suffix)
        if trainer.final_eval_only:
            # train() already tested these final weights once, immediately
            # before saving _last_ckpt. No optimizer/BN update occurs between
            # that test and saving; do not repeat the full test here.
            result = dict(
                dataset=args.dataset, checkpoint=str(selected.resolve()),
                checkpoint_epoch=trainer.num_epochs,
                normalize_student_input=args.normalize_student_input,
                full_dataset=True, **trainer.final_test_results)
            output = Path(trainer.save_path) / "test_results.json"
            output.write_text(json.dumps(result, indent=2) + "\n")
            print("DIGITAL_TEST_RESULT " + json.dumps(result), flush=True)
            return
        evaluate_checkpoint(
            selected, args.dataset, data_dir=args.data_dir,
            batch_size=cfg.get("test_batch_size", 1024), device=str(trainer.device),
            output=Path(trainer.save_path) / "test_results.json",
            test_loader=trainer.official_test_loader)


if __name__ == "__main__":
    main()
