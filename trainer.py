import logging
import os
import tempfile
import sys
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.nn.utils.parametrize as P
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from input_preprocessing import prepare_student_input, quantize_unit_interval
import argparse
import tqdm
import subprocess
import json
from pathlib import Path

from pc_model import PCNet, logits_for_loss
from data_utils import ToPackedRGGB, RawImgDataset, load_and_register_buffer, get_parametrized_weight_mods
from scangen.data import NoiseCIFARDataset, MyNoiseCIFARDataset
from distillation import CRDLoss, CRDOptions
from training_recovery import restore_latest, save_latest, remove_latest
from cifar_validation import (
    DEFAULT_SPLIT_SEED,
    IndexedSubset,
    extract_labels,
    load_or_create_validation_split,
)


class DatasetWithIndex(torch.utils.data.Dataset):
    """Wrap a dataset to also return sample indices."""

    def __init__(self, dataset: torch.utils.data.Dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        if isinstance(data, tuple):
            return (*data, idx)
        return data, idx


class DatasetWithIndexAndContrast(torch.utils.data.Dataset):
    """Wrap a dataset to also return sample indices and contrast indices."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        k: int = 4096,
        mode: str = "exact",
        percent: float = 1.0,
    ):
        self.dataset = dataset
        self.k = k
        self.mode = mode

        labels = self._extract_labels(dataset)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

        num_samples = self.labels.numel()
        num_classes = int(self.labels.max().item()) + 1

        self.cls_positive = []
        for c in range(num_classes):
            pos_idx = torch.nonzero(self.labels == c, as_tuple=False).squeeze(1)
            self.cls_positive.append(pos_idx)

        self.cls_negative = []
        for c in range(num_classes):
            neg_idx = torch.nonzero(self.labels != c, as_tuple=False).squeeze(1)
            if 0 < percent < 1:
                n = int(neg_idx.numel() * percent)
                perm = torch.randperm(neg_idx.numel())[:n]
                neg_idx = neg_idx[perm]
            self.cls_negative.append(neg_idx)

    def _extract_labels(self, ds):
        if hasattr(ds, "targets"):
            return ds.targets
        if hasattr(ds, "train_labels"):
            return ds.train_labels
        if hasattr(ds, "labels"):
            return ds.labels

        if hasattr(ds, "dataset"):
            return self._extract_labels(ds.dataset)

        if hasattr(ds, "_clean_file") and hasattr(ds, "indices"):
            labels = torch.as_tensor(ds._clean_file["labels"][:], dtype=torch.long)
            indices = torch.as_tensor(ds.indices, dtype=torch.long)
            return labels.index_select(0, indices)

        raise AttributeError("Could not extract labels from dataset for contrast sampling.")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        if not isinstance(data, tuple) or len(data) < 2:
            raise ValueError("Base dataset must return at least (input, label).")

        if len(data) == 2:
            inp, target = data
        else:
            inp, target = data[:2]

        target_int = int(target)

        if self.mode == "exact":
            pos_idx = torch.tensor([idx], dtype=torch.long)
        elif self.mode == "relax":
            pos_pool = self.cls_positive[target_int]
            rand_i = torch.randint(0, pos_pool.numel(), (1,))
            pos_idx = pos_pool.index_select(0, rand_i)
        else:
            raise NotImplementedError(self.mode)

        neg_pool = self.cls_negative[target_int]
        replace = self.k > neg_pool.numel()

        if replace:
            rand_i = torch.randint(0, neg_pool.numel(), (self.k,))
            neg_idx = neg_pool.index_select(0, rand_i)
        else:
            perm = torch.randperm(neg_pool.numel())[:self.k]
            neg_idx = neg_pool.index_select(0, perm)

        sample_idx = torch.cat((pos_idx, neg_idx), dim=0)

        return inp, target, idx, sample_idx


class StudentTeacherPairDataset(torch.utils.data.Dataset):
    """
    Pair low-res student input with original high-res CIFAR teacher input.
    Assumes the sample orders of the two datasets are aligned.
    """

    def __init__(self, student_dataset: torch.utils.data.Dataset, teacher_dataset: torch.utils.data.Dataset):
        self.student_dataset = student_dataset
        self.teacher_dataset = teacher_dataset

        if len(self.student_dataset) != len(self.teacher_dataset):
            raise ValueError(
                f"Dataset length mismatch: student={len(self.student_dataset)}, teacher={len(self.teacher_dataset)}"
            )

        self.labels = self._extract_labels(self.teacher_dataset)

    def _extract_labels(self, ds):
        if hasattr(ds, "targets"):
            return torch.as_tensor(ds.targets, dtype=torch.long)
        if hasattr(ds, "train_labels"):
            return torch.as_tensor(ds.train_labels, dtype=torch.long)
        if hasattr(ds, "labels"):
            return torch.as_tensor(ds.labels, dtype=torch.long)
        raise AttributeError("Could not extract labels from teacher dataset.")

    def __len__(self):
        return len(self.student_dataset)

    def __getitem__(self, idx):
        student_data = self.student_dataset[idx]
        teacher_data = self.teacher_dataset[idx]

        if not isinstance(student_data, tuple) or len(student_data) < 2:
            raise ValueError("student_dataset must return at least (input, label)")
        if not isinstance(teacher_data, tuple) or len(teacher_data) < 2:
            raise ValueError("teacher_dataset must return at least (input, label)")

        student_input, student_label = student_data[:2]
        teacher_input, teacher_label = teacher_data[:2]

        if int(student_label) != int(teacher_label):
            raise RuntimeError(
                f"Label mismatch at idx={idx}: student={int(student_label)}, teacher={int(teacher_label)}"
            )

        return student_input, teacher_input, student_label


class PairDatasetWithIndex(torch.utils.data.Dataset):
    """Wrap paired dataset to also return index."""

    def __init__(self, dataset: torch.utils.data.Dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        inputs, teacher_inputs, labels = self.dataset[idx]
        return inputs, teacher_inputs, labels, idx


class PairDatasetWithIndexAndContrast(torch.utils.data.Dataset):
    """Wrap paired dataset to also return index and contrast_idx."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        k: int = 4096,
        mode: str = "exact",
        percent: float = 1.0,
    ):
        self.dataset = dataset
        self.k = k
        self.mode = mode

        self.labels = torch.as_tensor(dataset.labels, dtype=torch.long)

        num_classes = int(self.labels.max().item()) + 1

        self.cls_positive = []
        for c in range(num_classes):
            pos_idx = torch.nonzero(self.labels == c, as_tuple=False).squeeze(1)
            self.cls_positive.append(pos_idx)

        self.cls_negative = []
        for c in range(num_classes):
            neg_idx = torch.nonzero(self.labels != c, as_tuple=False).squeeze(1)
            if 0 < percent < 1:
                n = int(neg_idx.numel() * percent)
                perm = torch.randperm(neg_idx.numel())[:n]
                neg_idx = neg_idx[perm]
            self.cls_negative.append(neg_idx)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        inputs, teacher_inputs, labels = self.dataset[idx]
        target_int = int(labels)

        if self.mode == "exact":
            pos_idx = torch.tensor([idx], dtype=torch.long)
        elif self.mode == "relax":
            pos_pool = self.cls_positive[target_int]
            rand_i = torch.randint(0, pos_pool.numel(), (1,))
            pos_idx = pos_pool.index_select(0, rand_i)
        else:
            raise NotImplementedError(self.mode)

        neg_pool = self.cls_negative[target_int]
        replace = self.k > neg_pool.numel()

        if replace:
            rand_i = torch.randint(0, neg_pool.numel(), (self.k,))
            neg_idx = neg_pool.index_select(0, rand_i)
        else:
            perm = torch.randperm(neg_pool.numel())[:self.k]
            neg_idx = neg_pool.index_select(0, perm)

        sample_idx = torch.cat((pos_idx, neg_idx), dim=0)

        return inputs, teacher_inputs, labels, idx, sample_idx


_CIFAR_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
}


def _normalize_dataset_name(dataset_name=None) -> str:
    from cifar_rgb import cifar_task
    return cifar_task(dataset_name)


def _default_cifar_dir(dataset_name: str) -> str:
    name = _normalize_dataset_name(dataset_name)
    return "cifar-10-data"
    # return "cifar-10-data" if name == "cifar10" else "cifar-100-data"


def _is_scan_cifar(img_type: str) -> bool:
    return img_type.lower() in {"scangfi", "cifair"}


def _scan_cifar_input_name(img_type: str, dataset_name: str) -> str:
    dataset_name = _normalize_dataset_name(dataset_name)
    if img_type.lower() == "cifair":
        return "ciFAIR100" if dataset_name == "cifar100" else "ciFAIR10"
    return dataset_name + "_raw"


def _resolve_cifar_data_root(img_type: str, input_name: str) -> Path:
    dataset_name = _normalize_dataset_name(input_name)
    data_input_name = _scan_cifar_input_name(img_type, dataset_name)
    hdf5_names = (f"{data_input_name}.h5", f"{data_input_name}.hdf5")
    env_root = os.getenv("SCANGEN_DATA_ROOT")
    if env_root:
        env_root_path = Path(env_root).expanduser()
        if env_root_path.is_file():
            if env_root_path.name in hdf5_names:
                return env_root_path.parent
            env_root_path = env_root_path.parent
        candidates = [
            env_root_path,
            env_root_path / "scanGFI",
            env_root_path / _default_cifar_dir(dataset_name) / "scanGFI",
        ]
        for candidate in candidates:
            if any((candidate / name).exists() for name in hdf5_names):
                return candidate
        logging.warning(
            "SCANGEN_DATA_ROOT=%s does not contain %s; falling back to project-relative path.",
            env_root,
            data_input_name,
        )
    return Path(__file__).resolve().parent.parent / _default_cifar_dir(dataset_name) / "scanGFI"


class TrainerCiFar(object):
    # Dataset-only extension point; subclasses may supply a non-CIFAR loader.
    normalize_dataset_name = staticmethod(_normalize_dataset_name)

    def __init__(self, model, model_name, save_path,
                 batch_size=512, optim_type="Adam", weight_decay=1e-3,
                 loss_fn=nn.CrossEntropyLoss(), skip_eval_epochs=0,
                 learning_rate=0.01, num_epochs=300, warmup_epoch=1,
                 lr_reduce_on="80,122,150,225,262", test_bs=512, max_norm=None, aug=False, T0=None,
                 eval_every=1, img_type="rgb", dataset_name="cifar10", noise_level=None, noise_type=None,
                 mismatch_levels=None,
                 contrast_method="memory", neg_sample="label", orig_t_inp=False,
                 distill_alpha=0.0, distill_temperature=1.0, teacher_model=None,
                 distill_method="kd", crd_feat_dim=128, crd_k=16384,
                 crd_temperature=0.07, crd_momentum=0.5, crd_beta=0.8,
                 teacher_input_size=224, teacher_center_crop=True,
                 adapt_PIL_teacher=False,
                 input_quant_bits=None, center_student_input=False,
                 normalize_student_input=True,
                 scale_train_recipe=False, ff_train_scale=1.0,
                 fb_train_scale=1.0,
                 pulse_mismatch_training_mode="post_quant_amplitude",
                 final_eval_only=False, health_check_epochs=None,
                 health_check_batches=4, health_check_seed=4096,
                 validation_mode=False, validation_data_root="../data",
                 validation_manifest=None,
                 validation_split_seed=DEFAULT_SPLIT_SEED):
        self.skip_eval_epochs = skip_eval_epochs
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print('----- Using {} device -----'.format(self.device))

        model = model.to(self.device)
        self.model = model
        self.model_name = model_name
        self.scale_train_recipe = bool(scale_train_recipe)
        self.ff_train_scale = float(ff_train_scale)
        self.fb_train_scale = float(fb_train_scale)
        if self.scale_train_recipe and (
                self.ff_train_scale <= 0 or self.fb_train_scale <= 0):
            raise ValueError("Training-recipe dynamics scales must be positive.")
        self.save_path = save_path
        self.optimizer = self._get_optimizer(optim_type, lr=learning_rate, weight_decay=weight_decay)
        # Reuse the LR schedule epoch as before
        if T0 is not None:
            # With restart seems to be better.
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=self.optimizer,
                                                                            T_0=T0, T_mult=2)
            # self.scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=self.optimizer, T_max=num_epochs)
        else:
            self.scheduler = optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer,
                                                            milestones=list(map(int, lr_reduce_on.split(","))))
        self.loss_fn = loss_fn
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.warmup_epoch = warmup_epoch
        self.test_batch_size = test_bs
        self.max_norm = max_norm
        self.aug = aug # use the augmentation in convMixer or not
        self.eval_every = eval_every
        self.validation_mode = bool(validation_mode)
        self.validation_data_root = validation_data_root
        self.validation_manifest = validation_manifest
        self.validation_split_seed = int(validation_split_seed)
        self.validation_split_metadata = None
        self.final_eval_only = bool(final_eval_only)
        if self.validation_mode and self.final_eval_only:
            logging.warning(
                "Validation mode uses the saved 5k split for checkpoint selection; "
                "disabling final_eval_only.")
            self.final_eval_only = False
        if isinstance(health_check_epochs, str):
            health_check_epochs = [
                int(value) for value in health_check_epochs.split(",")
                if value.strip()
            ]
        self.health_check_epochs = set(health_check_epochs or ())
        self.health_check_batches = int(health_check_batches)
        self.health_check_seed = int(health_check_seed)
        if self.health_check_batches < 1:
            raise ValueError("health_check_batches must be positive")
        self.img_type = img_type
        self.dataset_name = self.normalize_dataset_name(dataset_name)
        # Preserve subclass task validation (e.g. MNIST); only ciFAIR aliases
        # need the additional RGB routing contract.
        self.requested_dataset_name = self.dataset_name
        requested = (dataset_name or "cifar10").lower().replace("-", "").replace("_", "")
        if requested in {"cifair10", "cifair100"}:
            from cifar_rgb import require_rgb_alias
            require_rgb_alias(requested, img_type)
            self.requested_dataset_name = requested
        self.distill_alpha = distill_alpha
        self.distill_temperature = distill_temperature
        self.distill_method = (distill_method or "none").lower()
        if self.distill_method not in {"none", "kd", "crd", "kd_crd", "kd+crd"}:
            raise ValueError(f"Unsupported distillation method: {self.distill_method}")
        if self.distill_method == "kd+crd":
            self.distill_method = "kd_crd"
        self.scangen_noise_config = None
        self.scangen_noise_root = None
        self.teacher_eval_loader = None
        self.official_test_loader = None
        self.teacher_model = None
        self.teacher_input_size = teacher_input_size
        self.teacher_center_crop = teacher_center_crop
        # Use only for a teacher trained by the old run_teacher logic with
        # PIL inputs and match_distill_preprocess=false.
        self.adapt_PIL_teacher = bool(adapt_PIL_teacher)
        self.input_quant_bits = input_quant_bits
        self.center_student_input = bool(center_student_input)
        self.normalize_student_input = bool(normalize_student_input)
        if self.adapt_PIL_teacher:
            logging.warning(
                "Adapting distillation teacher inputs through the legacy PIL preprocessing path."
            )
        if teacher_model is not None:
            self.teacher_model = teacher_model.to(self.device)
            self.teacher_model.eval()
            for param in self.teacher_model.parameters():
                param.requires_grad_(False)
        self._kd_enabled = (
            self.teacher_model is not None and self.distill_alpha > 0.0 and "kd" in self.distill_method
        )
        self._crd_enabled = self.teacher_model is not None and "crd" in self.distill_method
        if "crd" in self.distill_method and self.teacher_model is None:
            raise ValueError("CRD distillation requires a teacher model.")
        self.crd_beta = crd_beta
        self.neg_sample = neg_sample
        self.orig_t_inp = orig_t_inp
        self._crd_loss = None
        self._crd_options = CRDOptions(
            contrast_method=contrast_method,
            feat_dim=crd_feat_dim,
            nce_k=crd_k,
            nce_t=crd_temperature,
            nce_m=crd_momentum,
        )
        self._student_feature_module = self._find_last_linear(self.model)
        self._teacher_feature_module = self._find_last_linear(self.teacher_model) if self.teacher_model else None
        if self._crd_enabled:
            if self._student_feature_module is None:
                raise ValueError("CRD requires the student to have a final linear layer.")
            if self._teacher_feature_module is None:
                raise ValueError("CRD requires the teacher to have a final linear layer.")
        self._train_sample_count = 0
        self._crd_initialized = False

        # noise inject training
        self.noisy_model = None
        self.noise_schedule = None
        effective_noise_type = (noise_type or "mul")
        pulse_training = any(
            getattr(module, "supports_pulse_training", False)
            for module in self.model.modules())
        post_quant_mismatch_training = any(
            getattr(module, "supports_post_quant_mismatch", False)
            for module in self.model.modules())
        if mismatch_levels is not None or noise_level is not None:
            levels = []
            if mismatch_levels:
                levels.extend(float(lvl) for lvl in mismatch_levels)
            if noise_level is not None:
                levels.append(float(noise_level))
            levels = [lvl for lvl in levels if lvl >= 0.0]
            if levels:
                # Preserve order while removing duplicates
                unique_levels = list(dict.fromkeys(levels))
                self.noise_schedule = unique_levels
                self.noisy_model = (
                    WrappedNoisyPulseModel(
                        model=self.model,
                        noise_levels=self.noise_schedule,
                        noise_type=effective_noise_type,
                        mismatch_mode=pulse_mismatch_training_mode,
                    ) if pulse_training or post_quant_mismatch_training else WrappedNoisyModel(
                        model=self.model,
                        noise_levels=self.noise_schedule,
                        noise_type=effective_noise_type,
                    )
                )
                logging.warning(
                    "Mismatch-aware training enabled with noise levels %s (%s noise).",
                    self.noise_schedule,
                    effective_noise_type,
                )
        if self.noisy_model is None:
            logging.warning("Mismatch-aware training disabled; proceeding without injected mismatch noise.")

        self._prepare_cifar(img_type, self.dataset_name)
        # Todo: Change the scheduler to some more flexible one
        if warmup_epoch > 0:
            warmup_iters = len(self.train_dataloader) * self.warmup_epoch
            self.warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer=self.optimizer, start_factor=0.01,
                                                                total_iters=warmup_iters)

    def _find_last_linear(self, model):
        if model is None:
            return None
        last_linear = None
        for module in model.modules():
            if isinstance(module, nn.Linear):
                last_linear = module
        return last_linear

    def _student_forward(self, inputs):
        inputs = self._prepare_student_inputs(inputs)
        if self._student_feature_module is None:
            outputs = self.noisy_model(inputs) if self.noisy_model else self.model(inputs)
            return outputs, None

        features = {}

        def hook(_, hook_inputs, __):
            features["feat"] = hook_inputs[0]

        handle = self._student_feature_module.register_forward_hook(hook)
        try:
            outputs = self.noisy_model(inputs) if self.noisy_model else self.model(inputs)
        finally:
            handle.remove()
        student_feat = features.get("feat")
        if student_feat is not None and getattr(self.model, "states_are_physical", False):
            student_feat = self.model.features_for_distillation(student_feat)
        if student_feat is None and self._crd_enabled:
            raise RuntimeError("Failed to capture student features for CRD.")
        return outputs, student_feat

    def _teacher_forward(self, inputs):
        if self.teacher_model is None:
            return None, None
        inputs = self._quantize_inputs(inputs)
        inputs = self._prepare_rgb_teacher_inputs(inputs)
        if self._teacher_feature_module is None:
            with torch.no_grad():
                outputs = self.teacher_model(inputs)
            return outputs, None

        features = {}

        def hook(_, hook_inputs, __):
            features["feat"] = hook_inputs[0]

        handle = self._teacher_feature_module.register_forward_hook(hook)
        try:
            with torch.no_grad():
                normalized_inputs = inputs
                if _is_scan_cifar(self.img_type):
                    normalized_inputs = self._prepare_teacher_inputs(normalized_inputs)
                outputs = self.teacher_model(normalized_inputs)
        finally:
            handle.remove()
        teacher_feat = features.get("feat")
        if teacher_feat is None and self._crd_enabled:
            raise RuntimeError("Failed to capture teacher features for CRD.")
        if teacher_feat is not None:
            teacher_feat = teacher_feat.detach()
        return outputs, teacher_feat

    def teacher_forward_for_distillation(self, inputs):
        """Run the exact teacher path used to produce distillation targets."""
        return self._teacher_forward(inputs)

    def _quantize_inputs(self, inputs):
        return quantize_unit_interval(inputs, self.input_quant_bits)

    def _prepare_student_inputs(self, inputs):
        return prepare_student_input(
            inputs, self.input_quant_bits, self.center_student_input)

    def _prepare_teacher_inputs(self, inputs):
        target_size = self.teacher_input_size
        if self.adapt_PIL_teacher:
            # Preserve the already shared student augmentations, but reproduce
            # legacy teacher preprocessing exactly: float tensor -> PIL/uint8
            # -> resize/crop -> float tensor. The teacher is frozen, so this
            # intentionally non-differentiable conversion is safe.
            transform_steps = [transforms.ToPILImage()]
            if target_size:
                transform_steps.append(transforms.Resize(target_size))
                if self.teacher_center_crop:
                    transform_steps.append(transforms.CenterCrop(target_size))
            transform_steps.append(transforms.ToTensor())
            pil_transform = transforms.Compose(transform_steps)
            source_device = inputs.device
            source_dtype = inputs.dtype
            inputs = torch.stack([
                pil_transform(sample.detach().cpu()) for sample in inputs
            ]).to(device=source_device, dtype=source_dtype)
        else:
            if target_size and inputs.size(-1) != target_size:
                inputs = F.interpolate(inputs, size=(target_size, target_size), mode="bilinear", align_corners=False)
            if self.teacher_center_crop and target_size:
                h, w = inputs.shape[-2:]
                if h >= target_size and w >= target_size:
                    top = (h - target_size) // 2
                    left = (w - target_size) // 2
                    inputs = inputs[..., top:top + target_size, left:left + target_size]
        channels = inputs.size(1)
        mean = torch.full((1, channels, 1, 1), 0.5, device=inputs.device)
        std = torch.full((1, channels, 1, 1), 0.5, device=inputs.device)
        return (inputs - mean) / std

    def _prepare_rgb_teacher_inputs(self, inputs):
        if self.img_type.lower() == 'rgb':
            from rgb_teacher_preprocessing import prepare_rgb_teacher_input
            return prepare_rgb_teacher_input(
                inputs, self.teacher_model, getattr(self, 'dataset_name', 'cifar10'),
                getattr(self, 'normalize_student_input', True))
        return inputs

    def _ensure_crd_initialized(self, student_feat, teacher_feat):
        if not self._crd_enabled or self._crd_initialized:
            return
        if student_feat is None or teacher_feat is None:
            raise RuntimeError("Student and teacher features are required to initialize CRD.")
        s_dim = student_feat.size(1)
        t_dim = teacher_feat.size(1)
        options = CRDOptions(
            contrast_method=self._crd_options.contrast_method,
            feat_dim=self._crd_options.feat_dim,
            nce_k=self._crd_options.nce_k,
            nce_t=self._crd_options.nce_t,
            nce_m=self._crd_options.nce_m,
            n_data=self._train_sample_count,
            s_dim=s_dim,
            t_dim=t_dim,
        )
        self._crd_loss = CRDLoss(options).to(self.device)
        self._crd_loss.train()
        self.optimizer.add_param_group({"params": self._crd_loss.parameters()})
        new_lr = self.optimizer.param_groups[-1]["lr"]
        self.optimizer.param_groups[-1]["initial_lr"] = new_lr
        if getattr(self, "scheduler", None) is not None:
            self.scheduler.base_lrs.append(new_lr)
            if hasattr(self.scheduler, "_last_lr"):
                last_lr = self.scheduler._last_lr[-1] if self.scheduler._last_lr else new_lr
                self.scheduler._last_lr.append(last_lr)
        if getattr(self, "warmup_scheduler", None) is not None:
            self.warmup_scheduler.base_lrs.append(new_lr)
            if hasattr(self.warmup_scheduler, "_last_lr"):
                last_lr = self.warmup_scheduler._last_lr[-1] if self.warmup_scheduler._last_lr else new_lr
                self.warmup_scheduler._last_lr.append(last_lr)
        self._crd_initialized = True

    def _maybe_profile_ode_rhs_checkpointing(self):
        from checkpoint_memory_profiler import maybe_profile_checkpoint_ode_rhs
        return maybe_profile_checkpoint_ode_rhs(self)

    def train(self):
        train_loss_list, val_acc_list = [], []
        best_acc, val_acc, best_epoch = 0.0, 0.0, 0
        best_top5 = None
        val_top5 = None
        best_model_path = None
        recovered = restore_latest(self)
        start_epoch = 0
        if recovered is not None:
            start_epoch, history = recovered
            train_loss_list, val_acc_list = history['train_loss_list'], history['val_acc_list']
            best_acc, val_acc, best_epoch = history['best_acc'], history['val_acc'], history['best_epoch']
            best_top5, val_top5, best_model_path = history['best_top5'], history['val_top5'], history['best_model_path']
        self._maybe_profile_ode_rhs_checkpointing()
        for epoch in range(start_epoch, self.num_epochs):
            print("Training epoch {} / {}".format(epoch, self.num_epochs))
            train_loss = self.train_one_epoch(epoch)
            if self.final_eval_only:
                train_loss_list.append(train_loss)
            if self.final_eval_only and epoch + 1 in self.health_check_epochs:
                health_acc, health_top5 = self._evaluate_training_health()
                if self.dataset_name == "cifar100":
                    print(
                        "Training health check epoch {}: top1={}, top5={} "
                        "(fixed {}-batch training subset)".format(
                            epoch + 1, health_acc, health_top5,
                            self.health_check_batches))
                else:
                    print(
                        "Training health check epoch {}: acc={} "
                        "(fixed {}-batch training subset)".format(
                            epoch + 1, health_acc,
                            self.health_check_batches))
            if (not self.final_eval_only and
                    (epoch + 1) % self.eval_every == 0 and
                    epoch >= self.skip_eval_epochs):
                train_acc, train_top5, _, _ = self.evaluate(self.train_dataloader)
                val_acc, val_top5, _, _ = self.evaluate(self.val_dataloader)
                train_loss_list.append(train_loss)
                val_acc_list.append(val_acc)
                if self.dataset_name == "cifar100":
                    print(
                        "Validation top1: {}, top5: {}; Train top1: {}, top5: {}".format(
                            val_acc, val_top5, train_acc, train_top5
                        )
                    )
                else:
                    print("Validation acc: {}, Train acc: {}".format(val_acc, train_acc))
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_epoch = epoch + 1
                    best_top5 = val_top5
                    best_model_path = self._save_model_ckpt(val_acc, epoch + 1, "_best_ckpt.pth")
            self.scheduler.step()
            save_latest(self, epoch + 1, locals())
        if self.final_eval_only:
            val_acc, val_top5, _, _ = self.evaluate(self.val_dataloader)
            val_acc_list.append(val_acc)
            if self.dataset_name == "cifar100":
                print("Final validation top1: {}, top5: {}".format(
                    val_acc, val_top5))
            else:
                print("Final validation acc: {}".format(val_acc))
        last_model_path = self._save_model_ckpt(
            val_acc, self.num_epochs, "_last_ckpt.pth")
        remove_latest(self)
        print("----- Train finished, Model Name: {} -----".format(self.model_name))
        print("----- Total number of parameters: {} M -----".format(sum(p.numel() for p in self.model.parameters()) / 1e6))
        if self.final_eval_only and self.dataset_name == "cifar100":
            print("----- Final top1: {}, Final top5: {}, Final epoch: {} -----".format(
                val_acc, val_top5, self.num_epochs))
        elif self.final_eval_only:
            print("----- Final acc: {}, Final epoch: {} -----".format(
                val_acc, self.num_epochs))
        elif self.dataset_name == "cifar100":
            print("----- Best top1: {}, Best top5: {}, Best epoch: {} -----".format(best_acc, best_top5, best_epoch))
        else:
            print("----- Best acc: {}, Best epoch: {} -----".format(best_acc, best_epoch))
        print("----- Model path: {} -----".format(
            last_model_path if self.final_eval_only else best_model_path))
        print("--------------------------------------------------------------------------")
        return train_loss_list, val_acc_list

    def train_one_epoch(self, epoch):
        self.model.train()
        running_loss, n_samples = 0.0, 0
        progress_bar = tqdm.tqdm(enumerate(self.train_dataloader),
                            total=len(self.train_dataloader), desc="Training")
        for _i, _data in progress_bar:
            teacher_inputs = None
            contrast_idx = None
            if self.orig_t_inp and isinstance(_data, (list, tuple)):
                if len(_data) == 5:
                    # self.neg_sample = label, y_i != y_j
                    inputs, teacher_inputs, labels, indices, contrast_idx = _data
                elif len(_data) == 4:
                    # self.neg_sample = index, i != j
                    inputs, teacher_inputs, labels, indices = _data
                elif len(_data) == 3:
                    inputs, teacher_inputs, labels = _data
                    indices = None
                else:
                    raise RuntimeError(f"Unexpected batch format with orig_t_inp=True: len={len(_data)}")
            elif isinstance(_data, (list, tuple)) and len(_data) == 4:
                # self.neg_sample = label, y_i != y_j
                inputs, labels, indices, contrast_idx = _data
            elif isinstance(_data, (list, tuple)) and len(_data) == 3:
                # self.neg_sample = index, i != j
                inputs, labels, indices = _data
            else:
                inputs, labels = _data
                indices = None
            n_samples += inputs.size(0)
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            if teacher_inputs is not None:
                teacher_inputs = teacher_inputs.to(self.device)

            # Zero the parameter gradients
            self.optimizer.zero_grad()

            # Forward + backward + optimize
            outputs, student_feat = self._student_forward(inputs)
            teacher_logits, teacher_feat = None, None
            if self.teacher_model is not None and (self._kd_enabled or self._crd_enabled):
                teacher_logits, teacher_feat = self.teacher_forward_for_distillation(
                    teacher_inputs if teacher_inputs is not None else inputs
                )
            loss_logits = logits_for_loss(outputs, self.model)
            ce_loss = self.loss_fn(loss_logits, labels)
            kd_loss = None
            crd_loss = None

            if self._kd_enabled:
                if teacher_logits is None:
                    raise RuntimeError("Teacher logits not available for KD.")
                kd_loss = F.kl_div(
                    F.log_softmax(loss_logits / self.distill_temperature, dim=1),
                    F.softmax(teacher_logits / self.distill_temperature, dim=1),
                    reduction='batchmean',
                ) * (self.distill_temperature ** 2)

            if self._crd_enabled:
                if indices is None:
                    raise RuntimeError("Dataset indices are required for CRD.")
                indices_tensor = indices.to(self.device, dtype=torch.long)
                if teacher_feat is None or student_feat is None:
                    raise RuntimeError("Student and teacher features are required for CRD.")
                self._ensure_crd_initialized(student_feat, teacher_feat)
                crd_loss = self._crd_loss(
                    student_feat,
                    teacher_feat,
                    indices_tensor,
                    None if contrast_idx is None else contrast_idx.to(self.device, dtype=torch.long),
                )
            if self._kd_enabled and kd_loss is None:
                raise RuntimeError("KD loss was not computed despite KD being enabled.")
            if self._crd_enabled and crd_loss is None:
                raise RuntimeError("CRD loss was not computed despite CRD being enabled.")

            if self._kd_enabled and not self._crd_enabled:
                loss = (1.0 - self.distill_alpha) * ce_loss + self.distill_alpha * kd_loss
            elif self._kd_enabled and self._crd_enabled:
                loss = (
                    (1.0 - self.distill_alpha) * ce_loss
                    + self.distill_alpha * kd_loss
                    + self.crd_beta * crd_loss
                )
            elif self._crd_enabled:
                loss = ce_loss + self.crd_beta * crd_loss
            else:
                loss = ce_loss
            loss.backward()
            if self.max_norm is not None:
                grad_params = list(self.model.parameters())
                if self._crd_enabled and self._crd_loss is not None:
                    grad_params += list(self._crd_loss.parameters())
                nn.utils.clip_grad_norm_(grad_params, max_norm=self.max_norm)
            self.optimizer.step()

            # Update running loss and compute average loss
            running_loss += loss.item() * inputs.size(0)
            avg_loss = running_loss / n_samples

            # Update the tqdm progress bar with current iteration and loss
            postfix = {
                "Iter": f"{_i + 1}/{len(self.train_dataloader)}",
                "Loss": f"{avg_loss:.4f}",
                "LR": self.optimizer.param_groups[0]["lr"]
            }
            if self.noisy_model is not None:
                postfix["Noise"] = f"{self.noisy_model.current_noise_level:.3f}"
            progress_bar.set_postfix(postfix)

            if epoch < self.warmup_epoch:
                self.warmup_scheduler.step()

        running_loss /= n_samples
        return running_loss

    def reset_spin_variation_for_inference(self):
        """Clear cached sample-once factors before full-dataset evaluation."""
        corner_sampler = getattr(
            self.model, "_ft_corner_coupled_sampler", None)
        if corner_sampler is not None:
            # Validation draws retain their original all-corner behavior and
            # must not inherit the final training forward's selected corner.
            corner_sampler.clear()
        for module in self.model.modules():
            if getattr(module, "_tc_current_mode", False):
                # New validation realization; retain RNG progression rather
                # than replaying the same realization each epoch.
                module.reset_tc_spin()
                module.reset_tc_curves()
            reset = getattr(module, "reset_spin_variation", None)
            if callable(reset):
                reset()
            reset = getattr(module, "reset_nonlinear_R_variation", None)
            if callable(reset):
                reset()
            reset = getattr(module, "reset_measured_pooling", None)
            if callable(reset):
                reset()
            reset = getattr(module, "reset_dtc_variation", None)
            if callable(reset):
                reset()

    def _evaluate_training_health(self):
        """Evaluate a reproducible augmented training subset without moving RNG."""
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        cuda_state = (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_initialized() else None)
        generator = getattr(self.train_dataloader, "generator", None)
        generator_state = generator.get_state() if generator is not None else None
        hardware_generator_states = []
        from final_linear import AnalogLinear
        modules = list(self.model.modules())
        private_heads = [(m, m._circuit) for m in modules if isinstance(m, AnalogLinear)]
        for _, circuit in private_heads:
            if circuit is not None:
                modules.extend(circuit.modules())
        generator_dicts = []
        for module in modules:
            for name, value in vars(module).items():
                if isinstance(value, torch.Generator):
                    hardware_generator_states.append(
                        (module, name, None, value.get_state()))
                elif isinstance(value, dict):
                    if name.endswith('_generators'):
                        generator_dicts.append((value, dict(value)))
                    for key, item in value.items():
                        if isinstance(item, torch.Generator):
                            hardware_generator_states.append(
                                (module, name, key, item.get_state()))
        try:
            random.seed(self.health_check_seed)
            np.random.seed(self.health_check_seed)
            torch.manual_seed(self.health_check_seed)
            if torch.cuda.is_initialized():
                torch.cuda.manual_seed_all(self.health_check_seed)
            if generator is not None:
                generator.manual_seed(self.health_check_seed)
            acc, top5, _, _ = self.evaluate(
                self.train_dataloader,
                max_batches=self.health_check_batches)
            return acc, top5
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            if generator is not None:
                generator.set_state(generator_state)
            for mapping, original in generator_dicts:
                mapping.clear()
                mapping.update(original)
            for module, name, key, state in hardware_generator_states:
                value = getattr(module, name)
                if key is None:
                    value.set_state(state)
                else:
                    value[key].set_state(state)
            for head, circuit in private_heads:
                if circuit is None:
                    object.__setattr__(head, '_circuit', None)
                    object.__setattr__(head, '_expanded_module', None)

    def evaluate(self, dataloader, max_batches=None):
        correct = 0
        correct_top5 = 0
        total = 0
        running_loss = 0.0
        pred_list, label_list = [], []
        compute_top5 = self.dataset_name == "cifar100"
        with torch.no_grad():
            self.model.eval()
            self.reset_spin_variation_for_inference()
            for batch_index, data in enumerate(dataloader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                if isinstance(data, (list, tuple)):
                    if self.orig_t_inp:
                        if len(data) == 5:
                            inputs, _, labels, _, _ = data
                        elif len(data) == 4:
                            inputs, _, labels, _ = data
                        elif len(data) == 3:
                            inputs, _, labels = data
                        else:
                            inputs, labels = data
                    else:
                        if len(data) == 4:
                            inputs, labels, _, _ = data
                        elif len(data) == 3:
                            inputs, labels, _ = data
                        else:
                            inputs, labels = data
                else:
                    inputs, labels = data

                # move the data to GPU
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                # calculate outputs by running inputs through the network
                outputs = self.model(self._prepare_student_inputs(inputs))

                loss = self.loss_fn(logits_for_loss(outputs, self.model), labels)
                running_loss += loss.item()

                # the class with the highest energy is what we choose as prediction
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                if compute_top5:
                    max_k = min(5, outputs.size(1))
                    topk = outputs.topk(max_k, dim=1).indices
                    correct_top5 += topk.eq(labels.view(-1, 1)).any(dim=1).sum().item()

                pred_list.append(predicted)
                label_list.append(labels)

        accuracy = correct / total
        top5_acc = (correct_top5 / total) if compute_top5 and total > 0 else None
        return accuracy, top5_acc, torch.cat(label_list), torch.cat(pred_list)

    def _save_then_load(self, save_to):
        model_class = self.model.__class__
        tmp_sd = {
            'net': self.model.state_dict(),
            'init_args': self.model.init_args,
        }
        tmp_sp = os.path.join(str(save_to), "__tmp_model.pth")
        torch.save(tmp_sd, tmp_sp)
        tmp_sd = torch.load(tmp_sp, weights_only=False)
        decoupled_model = model_class(
            **{**tmp_sd['init_args']['model_args'], **tmp_sd['init_args']['kwargs']}).to(self.device)
        p_dict = get_parametrized_weight_mods(self.model)
        _ = load_and_register_buffer(decoupled_model, tmp_sd['net'], self.device, p_dict)
        return decoupled_model

    def _save_model_ckpt(self, acc, epoch, suffix=""):
        from input_preprocessing import student_preprocessing_metadata
        from measured_pooling import pooling_metadata
        from voltage_rails import metadata as rail_metadata
        save_to = os.path.join(self.save_path, self.model_name)
        os.makedirs(save_to, exist_ok=True)
        save_pth_path = os.path.join(str(save_to), self.model_name + suffix)

        # Need to save then the load the model to totally decouple the parameterization
        flat_model = self._save_then_load(save_to)
        parametrize_flag = False
        for _mod in flat_model.modules():
            if P.is_parametrized(_mod):
                parametrize_flag = True
                P.remove_parametrizations(_mod, "weight", leave_parametrized=True) # Keep the parametrized res
        if parametrize_flag:
            logging.warning("Model Includes parametrized module, saving the non-parametrized model with param baked in.")
            flat_state = {
                'voltage_rails': rail_metadata(self.model),
                'measured_pooling': pooling_metadata(self.model),
                'student_preprocessing': student_preprocessing_metadata(self),
                'net': flat_model.state_dict(),
                'init_args': self.model.init_args,
                'net_type': self.model.__class__.__name__,
                'acc': acc,
                'epoch': epoch,
                'validation_split': self.validation_split_metadata,
            }
            if self._crd_enabled and self._crd_loss is not None:
                flat_state['crd'] = self._crd_loss.state_dict()
            # save the flat model with the same name as before
            torch.save(flat_state, save_pth_path)
            # modify the model name with "full_param" to save the model with full parametrization
            save_pth_path = os.path.join(str(save_to), self.model_name + "_full_param" + suffix)

        state = {
            'voltage_rails': rail_metadata(self.model),
            'measured_pooling': pooling_metadata(self.model),
            'student_preprocessing': student_preprocessing_metadata(self),
            'net': self.model.state_dict(),
            'init_args': self.model.init_args,
            'net_type': self.model.__class__.__name__,
            'acc': acc,
            'epoch': epoch,
            'validation_split': self.validation_split_metadata,
        }
        if self._crd_enabled and self._crd_loss is not None:
            state['crd'] = self._crd_loss.state_dict()
        torch.save(state, save_pth_path)
        return save_pth_path

    def _optimizer_parameters(
            self, lr, weight_decay, filter_bias_and_bn=False):
        if not self.scale_train_recipe:
            return self.model.parameters()

        skip = set()
        if filter_bias_and_bn and hasattr(self.model, "no_weight_decay"):
            skip = set(self.model.no_weight_decay())
        grouped = {
            (stage, no_decay): []
            for stage in ("other", "ff", "fb", "linear")
            for no_decay in (False, True)
        }
        for name, parameter in self.model.named_parameters():
            if (getattr(self.model, 'final_head_type', 'old_ideal') == 'analog'
                    and name in ('linear.weight', 'linear.bias', 'fc.weight', 'fc.bias')):
                stage = 'linear'
            elif ".FFconv." in name:
                stage = "ff"
            elif ".FBconv." in name:
                stage = "fb"
            elif ".ode_block.conv2." in name:
                # Feedforward conv2 uses the legacy FF training-scale slot.
                stage = "ff"
            elif ".ode_block.conv1." in name:
                # Feedforward conv1 uses the legacy FB training-scale slot.
                stage = "fb"
            else:
                stage = "other"
            no_decay = (
                filter_bias_and_bn and
                (parameter.ndim <= 1 or name.endswith(".bias") or name in skip))
            grouped[(stage, no_decay)].append(parameter)

        parameter_groups = []
        from final_linear import analog_recipe_scale
        for stage, scale in (("other", 1.0), ('linear', analog_recipe_scale(self.model)),
                             ("ff", self.ff_train_scale),
                             ("fb", self.fb_train_scale)):
            for no_decay in (False, True):
                if grouped[(stage, no_decay)]:
                    parameter_groups.append({
                        "params": grouped[(stage, no_decay)],
                        "lr": lr / (scale * scale),
                        "weight_decay": (
                            0.0 if no_decay else
                            weight_decay * scale * scale),
                        "group_name": (
                            stage + "_no_decay" if no_decay else stage)})
        logging.warning(
            "Scaled training recipe optimizer groups: FF lr=%g, wd=%g; "
            "FB lr=%g, wd=%g",
            lr / (self.ff_train_scale ** 2),
            weight_decay * self.ff_train_scale ** 2,
            lr / (self.fb_train_scale ** 2),
            weight_decay * self.fb_train_scale ** 2)
        return parameter_groups

    def _get_optimizer(self, optim_type, lr, weight_decay):
        parameters = self._optimizer_parameters(lr, weight_decay)
        if optim_type == "SGD":
            return optim.SGD(parameters, momentum=0.9, lr=lr, weight_decay=weight_decay, nesterov=False)
        elif optim_type == "Adam":
            return optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError("Unknown optimizer: {}".format(optim_type))

    def _prepare_cifar(self, img_type, dataset_name):
        dataset_name = _normalize_dataset_name(dataset_name)
        validation_source_set = None
        official_test_set = None
        if img_type in {"rgb", "rggb"}:
            from cifar_rgb import rgb_dataset_class, require_rgb_alias
            requested = getattr(self, "requested_dataset_name", dataset_name)
            require_rgb_alias(requested, img_type)
            mean, std = _CIFAR_STATS[dataset_name]
            rgb_normalization = ([transforms.Normalize(mean, std)]
                                 if getattr(self, 'normalize_student_input', True) else [])
            dataset_cls = torchvision.datasets.CIFAR100 if dataset_name == "cifar100" else torchvision.datasets.CIFAR10
            test_dataset_cls = rgb_dataset_class(requested)
            data_root = self.validation_data_root if requested.startswith("cifair") else "../data"
            if self.aug:
                if img_type == "rgb":
                    transform_train = transforms.Compose([
                        transforms.RandomResizedCrop(32, scale=(0.75, 1.0), ratio=(1.0, 1.0)),
                        transforms.RandomHorizontalFlip(p=0.5),
                        transforms.RandAugment(num_ops=1, magnitude=8),
                        transforms.ColorJitter(0.1, 0.1, 0.1),
                        transforms.ToTensor(),
                        *rgb_normalization,
                        transforms.RandomErasing(p=0.25),
                    ])
                else:
                    transform_train = transforms.Compose([
                        transforms.ToTensor(),
                        ToPackedRGGB(return_orig=False),
                        transforms.RandomResizedCrop(16, scale=(0.75, 1.0), ratio=(1.0, 1.0)),
                        transforms.RandomHorizontalFlip(p=0.2),
                        transforms.RandomErasing(p=0.1),
                    ])
            else:
                if img_type == "rgb":
                    transform_train = transforms.Compose([
                        transforms.RandomCrop(32, padding=4),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        *rgb_normalization, ])
                else:
                    # Todo: Normalize rggb data?
                    transform_train = transforms.Compose([
                        transforms.ToTensor(),
                        ToPackedRGGB(return_orig=False),
                        transforms.RandomCrop(16, padding=2),
                        transforms.RandomHorizontalFlip(),
                    ])
            if img_type == "rgb":
                transform_test = transforms.Compose([
                    transforms.ToTensor(),
                    *rgb_normalization, ])
            else:
                transform_test = transforms.Compose([
                    transforms.ToTensor(),
                    ToPackedRGGB(return_orig=False), ])
            self.train_set = dataset_cls(root=data_root, train=True, download=True, transform=transform_train)
            if self.validation_mode:
                validation_source_set = dataset_cls(
                    root=data_root, train=True, download=True, transform=transform_test)
                official_test_set = test_dataset_cls(
                    root=data_root, train=False, download=True, transform=transform_test)
            else:
                self.val_set = test_dataset_cls(
                    root=data_root, train=False, download=True, transform=transform_test)
        elif _is_scan_cifar(img_type):
            with tempfile.TemporaryDirectory() as tmpdir:
                conf_path = Path(os.path.join(tmpdir, "config.json"))
                subprocess.run("uv run scangen create-config --dataset {} {}".format(dataset_name, str(conf_path)), shell=True)
                config_to_use = conf_path
                created_temp_config = True

                with open(config_to_use) as fp:
                    scangen_config = json.load(fp)
            self.scangen_noise_config = scangen_config["noise"]

            noise_data_root = _resolve_cifar_data_root(img_type, dataset_name)
            data_input_name = _scan_cifar_input_name(img_type, dataset_name)
            self.scangen_noise_root = noise_data_root
            self.train_set = MyNoiseCIFARDataset(
                root=noise_data_root,
                input_name=data_input_name,
                train=True,
                noise_config=self.scangen_noise_config,
                device=self.device,
                transform=transforms.Compose([
                    transforms.RandomCrop(16, padding=2),
                    transforms.RandomHorizontalFlip(),
                ])
            )
            if self.validation_mode:
                validation_source_set = MyNoiseCIFARDataset(
                    root=noise_data_root,
                    input_name=data_input_name,
                    train=True,
                    noise_config=self.scangen_noise_config,
                    device=self.device,
                    seed=0,
                )
            if self.orig_t_inp:
                # Use the original cifar data for the teacher model.
                teacher_train_transform_steps = []
                if self.teacher_input_size and self.teacher_input_size > 0:
                    teacher_train_transform_steps.append(transforms.Resize(self.teacher_input_size))
                    if self.teacher_center_crop:
                        teacher_train_transform_steps.append(transforms.CenterCrop(self.teacher_input_size))
                teacher_train_transform_steps.append(transforms.ToTensor())
                teacher_train_transform = transforms.Compose(teacher_train_transform_steps)

                teacher_dataset_cls = torchvision.datasets.CIFAR100 if dataset_name == "cifar100" else torchvision.datasets.CIFAR10
                teacher_train_set = teacher_dataset_cls(
                    root='../data',
                    train=True,
                    download=True,
                    transform=teacher_train_transform,
                )
                self.train_set = StudentTeacherPairDataset(self.train_set, teacher_train_set)

                if self.validation_mode:
                    teacher_validation_transform_steps = []
                    if self.teacher_input_size and self.teacher_input_size > 0:
                        teacher_validation_transform_steps.append(
                            transforms.Resize(self.teacher_input_size))
                        if self.teacher_center_crop:
                            teacher_validation_transform_steps.append(
                                transforms.CenterCrop(self.teacher_input_size))
                    teacher_validation_transform_steps.append(transforms.ToTensor())
                    teacher_validation_set = teacher_dataset_cls(
                        root='../data',
                        train=True,
                        download=True,
                        transform=transforms.Compose(
                            teacher_validation_transform_steps),
                    )
                    validation_source_set = StudentTeacherPairDataset(
                        validation_source_set, teacher_validation_set)

            if not self.validation_mode:
                self.val_set = MyNoiseCIFARDataset(
                    root=noise_data_root,
                    input_name=data_input_name,
                    train=False,
                    noise_config=self.scangen_noise_config,
                    device=self.device,
                    seed=0,
                )
            else:
                official_test_set = MyNoiseCIFARDataset(
                    root=noise_data_root,
                    input_name=data_input_name,
                    train=False,
                    noise_config=self.scangen_noise_config,
                    device=self.device,
                    seed=0,
                )
            if created_temp_config and config_to_use.exists():
                config_to_use.unlink()

            teacher_transform_steps = []
            if self.orig_t_inp:
                # Evaluate the teacher model with the original cifar dataset.
                if self.teacher_input_size and self.teacher_input_size > 0:
                    teacher_transform_steps.append(transforms.Resize(self.teacher_input_size))
                    if self.teacher_center_crop:
                        teacher_transform_steps.append(transforms.CenterCrop(self.teacher_input_size))
                teacher_transform_steps.append(transforms.ToTensor())
                teacher_transform = transforms.Compose(teacher_transform_steps)

                teacher_dataset_cls = torchvision.datasets.CIFAR100 if dataset_name == "cifar100" else torchvision.datasets.CIFAR10
                teacher_dataset = teacher_dataset_cls(
                    root='../data',
                    train=False,
                    download=True,
                    transform=teacher_transform,
                )
            else:
                # Evaluate the teacher model with the scanGFI dataset.
                teacher_dataset = MyNoiseCIFARDataset(
                    root=noise_data_root,
                    input_name=data_input_name,
                    train=False,
                    noise_config=self.scangen_noise_config,
                    device=self.device,
                    seed=0,
                )

            self.teacher_eval_loader = torch.utils.data.DataLoader(
                teacher_dataset,
                batch_size=self.test_batch_size,
                shuffle=False,
                num_workers=getattr(self, "num_workers", 2),
            )
        else:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.RandomCrop(16, padding=2),
                transforms.RandomHorizontalFlip(),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
            ])
            raw_root = Path(__file__).resolve().parent.parent / _default_cifar_dir(dataset_name) / img_type
            self.train_set = RawImgDataset(root=str(raw_root), train=True, transform=transform_train)
            self.val_set = RawImgDataset(root=str(raw_root), train=False, transform=transform_test)

        if self.validation_mode:
            if validation_source_set is None:
                raise ValueError(
                    f"Validation mode is not supported for img_type={img_type!r}")
            if official_test_set is None:
                raise RuntimeError("Validation mode did not construct an official test set")
            train_labels = extract_labels(self.train_set)
            validation_labels = extract_labels(validation_source_set)
            if not np.array_equal(train_labels, validation_labels):
                raise ValueError(
                    "Training and validation-source dataset orders do not match")
            split = load_or_create_validation_split(
                dataset_name=dataset_name,
                labels=train_labels,
                data_root=self.validation_data_root,
                seed=self.validation_split_seed,
                manifest_path=self.validation_manifest,
            )
            self.train_set = IndexedSubset(self.train_set, split.train_indices)
            self.val_set = IndexedSubset(validation_source_set, split.val_indices)
            self.validation_split_metadata = split.checkpoint_metadata()
            self.official_test_loader = torch.utils.data.DataLoader(
                official_test_set,
                batch_size=self.test_batch_size,
                shuffle=False,
                num_workers=getattr(self, "num_workers", 2),
            )
            logging.warning(
                "Validation mode: train=%d validation=%d manifest=%s checksum=%s",
                len(self.train_set), len(self.val_set), split.manifest_path,
                split.manifest_checksum)

        if self._crd_enabled:
            assert self.neg_sample in {"label", "index"}
            if self.orig_t_inp and _is_scan_cifar(img_type):
                if self.neg_sample == "index":
                    # negative samples based on i != j
                    self.train_set = PairDatasetWithIndex(self.train_set)
                elif self.neg_sample == "label":
                    # sampling negative samples with y_i != y_j
                    self.train_set = PairDatasetWithIndexAndContrast(
                        self.train_set,
                        k=self._crd_options.nce_k,
                        mode='exact',
                        percent=1.0,
                    )
                else:
                    raise NotImplementedError
            else:
                if self.neg_sample == "index":
                    # negative samples based on i != j
                    self.train_set = DatasetWithIndex(self.train_set)
                elif self.neg_sample == "label":
                    # sampling negative samples with y_i != y_j
                    self.train_set = DatasetWithIndexAndContrast(
                        self.train_set,
                        k=self._crd_options.nce_k,
                        mode='exact',
                        percent=1.0,
                    )
                else:
                    raise NotImplementedError
        self._train_sample_count = len(self.train_set)

        # Get dataloader
        self.train_dataloader = torch.utils.data.DataLoader(
            self.train_set, batch_size=self.batch_size, shuffle=True,
            num_workers=getattr(self, "num_workers", 2)
        )
        self.val_dataloader = torch.utils.data.DataLoader(self.val_set, batch_size=self.test_batch_size, shuffle=False,
                                                          num_workers=getattr(self, "num_workers", 2))
        if self.validation_mode or self.teacher_eval_loader is None:
            self.teacher_eval_loader = self.val_dataloader


class WrappedNoisyModel(nn.Module):
    """
    Injects multiplicative or additive parameter noise during training to emulate weight mismatch.
    """
    def __init__(self, model: nn.Module, noise_levels, noise_type: str = "mul"):
        super().__init__()
        self.model = model
        if isinstance(noise_levels, (int, float)):
            levels = [float(noise_levels)]
        else:
            levels = [float(lvl) for lvl in noise_levels]
        if not levels:
            raise ValueError("noise_levels must contain at least one value.")
        if any(lvl < 0.0 for lvl in levels):
            raise ValueError("noise_levels must be non-negative.")
        # Preserve ordering while removing duplicates
        self.noise_levels = list(dict.fromkeys(levels))
        if (getattr(model, 'final_head_type', 'old_ideal') == 'analog'
                and any(self.noise_levels)):
            raise NotImplementedError(
                'Nonzero mismatch-aware training with an analog classifier is not '
                'implemented: the private head circuit is outside the trainer\'s '
                'pre/post-quantization mismatch lifecycle. Use zero mismatch.')
        noise_type_lower = (noise_type or "mul").lower()
        if noise_type_lower not in {"mul", "add"}:
            raise ValueError(f"Unsupported noise_type={noise_type}. Expected 'mul' or 'add'.")
        self.noise_type = noise_type_lower
        # Keeps a list of params free from noise
        self.noise_free_params = {"s_w_Param"}
        self.current_noise_level = 0.0

    def _check_noise_free(self, p_name: str) -> bool:
        return any(_nf_p in p_name for _nf_p in self.noise_free_params)

    def _sample_noise_level(self) -> float:
        level = random.choice(self.noise_levels)
        self.current_noise_level = level
        return level

    def gen_noisy_params(self):
        noise_std = self._sample_noise_level()
        noisy_params = {}
        for _name, _param in self.model.named_parameters():
            if self._check_noise_free(_name) or noise_std == 0.0:
                noisy_params[_name] = _param
                continue
            if self.noise_type == "mul":
                noisy_params[_name] = self._apply_noise_mul(_param, noise_std)
            else:
                noisy_params[_name] = self._apply_noise_add(_param, noise_std)
        return noisy_params

    def _apply_noise_mul(self, p: nn.Parameter, std: float):
        noise_ = torch.randn_like(p, device=p.device, requires_grad=False) * std
        # The noise is multiplicative to emulate parameter mismatch.
        return p.mul(1 + noise_)

    def _apply_noise_add(self, p: nn.Parameter, std: float):
        p_max = p.detach().abs().max()
        scale_val = p_max.item() if p_max is not None else 0.0
        if scale_val == 0.0:
            return p
        noise_ = torch.randn_like(p, device=p.device, requires_grad=False) * std * scale_val
        return p.add(noise_)

    def forward(self, x):
        if not self.model.training:
            return self.model(x)
        noisy_params = self.gen_noisy_params()
        return torch.func.functional_call(self.model, noisy_params, (x,))


class WrappedNoisyPulseModel(WrappedNoisyModel):
    """Mismatch-aware wrapper for pulse and averaged post-quantization blocks."""

    MODES = {"post_quant_amplitude", "pre_quant_weight"}

    def __init__(self, model, noise_levels, noise_type="mul",
                 mismatch_mode="post_quant_amplitude"):
        super().__init__(model=model, noise_levels=noise_levels, noise_type=noise_type)
        if mismatch_mode not in self.MODES:
            raise ValueError(
                "Unsupported mismatch mode={}. Expected one of {}.".format(
                    mismatch_mode, sorted(self.MODES)))
        self.mismatch_mode = mismatch_mode
        self.pulse_blocks = [
            module for module in self.model.modules()
            if (getattr(module, "supports_pulse_training", False) or
                getattr(module, "supports_post_quant_mismatch", False))]
        if not self.pulse_blocks:
            raise ValueError(
                "WrappedNoisyPulseModel requires a pulse-training or "
                "post-quantization-mismatch block.")
        self.pulse_parameter_ids = set()
        for block in self.pulse_blocks:
            modules = (
                block.active_convolutions()
                if hasattr(block, "active_convolutions") else
                (block.FFconv, block.FBconv))
            for module in modules:
                if P.is_parametrized(module, "weight"):
                    parameter = module.parametrizations.weight.original
                else:
                    parameter = module.weight
                self.pulse_parameter_ids.add(id(parameter))

    def _gen_noisy_params_at_level(self, noise_std, skip_pulse_weights):
        noisy_params = {}
        for name, parameter in self.model.named_parameters():
            if (self._check_noise_free(name) or noise_std == 0.0 or
                    (skip_pulse_weights and id(parameter) in self.pulse_parameter_ids)):
                noisy_params[name] = parameter
            elif self.noise_type == "mul":
                noisy_params[name] = self._apply_noise_mul(parameter, noise_std)
            else:
                noisy_params[name] = self._apply_noise_add(parameter, noise_std)
        return noisy_params

    def gen_noisy_params(self):
        noise_std = self._sample_noise_level()
        return self._gen_noisy_params_at_level(
            noise_std, self.mismatch_mode == "post_quant_amplitude")

    def forward_with_kwargs(self, x, **kwargs):
        if not self.model.training:
            return self.model(x, **kwargs)

        noise_std = self._sample_noise_level()
        if self.mismatch_mode == "pre_quant_weight":
            noisy_params = self._gen_noisy_params_at_level(
                noise_std, skip_pulse_weights=False)
            return torch.func.functional_call(
                self.model, noisy_params, (x,), kwargs)

        for block in self.pulse_blocks:
            block.begin_training_pulse_mismatch(noise_std, self.noise_type)
        try:
            noisy_params = self._gen_noisy_params_at_level(
                noise_std, skip_pulse_weights=True)
            return torch.func.functional_call(
                self.model, noisy_params, (x,), kwargs)
        finally:
            for block in self.pulse_blocks:
                block.end_training_pulse_mismatch()

    def forward(self, x):
        return self.forward_with_kwargs(x)
