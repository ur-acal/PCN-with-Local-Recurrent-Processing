"""Explicit, epoch-boundary recovery; never used for checkpoint discovery."""
import os
import random
import tempfile

import numpy as np
import torch

from cifar_validation import require_matching_validation_split


HISTORY = ('train_loss_list', 'val_acc_list', 'best_acc', 'val_acc',
           'best_epoch', 'best_top5', 'val_top5', 'best_model_path')


def latest_path(trainer):
    return os.path.join(trainer.save_path, trainer.model_name,
                        trainer.model_name + '_latest_ckpt.pth')


def _runtime(model):
    # These are non-buffer hardware RNGs/assignments. Deterministic convolution
    # caches and transient per-forward tensors need not be serialized.
    names = {'_generator', '_gaussian_curve_samples', '_spin_factor_y',
             '_spin_factor_z', '_nonlinear_R_training_curve_indices',
             '_compute_time_fixed_offsets', '_curve_assignments'}
    modules = list(model.named_modules())
    from final_linear import AnalogLinear
    modules += [(name + '._circuit', module._circuit) for name, module in modules
                if isinstance(module, AnalogLinear) and module._circuit is not None]
    return {name: {**{key: value for key, value in vars(module).items()
                     if key in names or key.endswith('_generators')
                     or isinstance(value, torch.Generator)},
                   **{key: module._buffers[key]
                      for key in module._non_persistent_buffers_set}}
            for name, module in modules}


def save_latest(trainer, epoch, history):
    aux = {}
    for name in ('_feature_kd_loss', '_crd_loss'):
        module = getattr(trainer, name, None)
        if module is not None:
            aux[name] = module.state_dict()
    components = {}
    for name in ('optimizer', 'scheduler', 'warmup_scheduler', 'scaler'):
        component = getattr(trainer, name, None)
        if component is not None:
            components[name] = component.state_dict()
    state = dict(net=trainer.model.state_dict(), epoch=epoch,
                 acc=history['val_acc'], net_type=type(trainer.model).__name__)
    for name in ('dataset_name', 'img_type', 'timm_model_name', 'pretrained',
                 'use_model_data_config', 'timm_input_size', 'timm_mean',
                 'timm_std', 'interpolation'):
        if hasattr(trainer, name):
            state[name] = getattr(trainer, name)
    state['validation_split'] = getattr(
        trainer, 'validation_split_metadata', None)
    from input_preprocessing import student_preprocessing_metadata
    state['student_preprocessing'] = student_preprocessing_metadata(trainer)
    state['final_head'] = dict(type=getattr(trainer.model, 'final_head_type', 'old_ideal'),
                               config=getattr(trainer.model, 'final_head_config', None))
    state['measured_activation_scope'] = getattr(trainer.model, 'measured_activation_scope', 'pc_only')
    from measured_pooling import pooling_metadata
    state['measured_pooling'] = pooling_metadata(trainer.model)
    from voltage_rails import metadata as rail_metadata
    state['voltage_rails'] = rail_metadata(trainer.model)
    if hasattr(trainer.model, 'init_args'):
        state['init_args'] = trainer.model.init_args
    if any('parametrizations.weight.original' in key for key in state['net']):
        state['checkpoint_weight_format'] = 'full_param'
    state['training_recovery'] = dict(
        version=1, history={key: history[key] for key in HISTORY},
        components=components, aux=aux, runtime=_runtime(trainer.model),
        config=getattr(trainer, 'recovery_config', {}),
        rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                 torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None),
        loader_generators={name: generator.get_state()
                           for name in ('train_dataloader', 'val_dataloader')
                           if (loader := getattr(trainer, name, None)) is not None
                           and (generator := getattr(loader, 'generator', None)) is not None})
    path = latest_path(trainer)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.latest-', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def restore_latest(trainer):
    path = getattr(trainer, 'recovery_checkpoint', None)
    if not path:
        return None
    # RNG state tensors must remain on CPU, including pickled Generator states.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    recovery = checkpoint.get('training_recovery')
    if recovery is None:
        return None  # Existing weights-only resume/FT behavior.
    if recovery['version'] != 1:
        raise ValueError('Unsupported training recovery version')
    require_matching_validation_split(
        checkpoint,
        getattr(trainer, 'validation_split_metadata', None),
        'training-recovery checkpoint')
    # Recovery is continuation, not conversion into another physical stage.
    current = getattr(trainer, 'recovery_config', {})
    saved_config = recovery['config']
    from voltage_rails import DEFAULT_SUPPLIES, parse_supplies
    for key, default in (('voltage_rail_mode', 'fixed'),
                         ('corner_supply_voltages', DEFAULT_SUPPLIES)):
        before, after = saved_config.get(key) or default, current.get(key) or default
        if key == 'corner_supply_voltages':
            before, after = parse_supplies(before), parse_supplies(after)
        if before != after:
            raise ValueError(f'Full recovery requires unchanged {key}')
    for key, default in (('measured_pooling_mode', 'resistive'),
                         ('pooling_buffer_source', 'hardware_data/mc_45_corners/pooling_buffer_200')):
        if key == 'pooling_buffer_source' and (current.get('measured_pooling_mode') or 'resistive') != 'buffer':
            continue
        if (current.get(key) or default) != (saved_config.get(key) or default):
            raise ValueError(f'Full recovery requires unchanged {key}; use ordinary FT to change pooling')
    if current.get('tc_nonidealities', False) or current.get('tc_feedforward', False):
        if current.get('tc_curve_top_n', 0) != saved_config.get('tc_curve_top_n', 0):
            raise ValueError('Full recovery requires unchanged tc_curve_top_n')
        # Older TC training ignored the generic empirical selector and used Gaussian.
        def distribution(config):
            return (config.get('nonlinear_R_curve_sampling', 'multivariate_gaussian')
                    if config.get('_tc_distribution_version') else 'multivariate_gaussian')
        if distribution(current) != distribution(saved_config):
            raise ValueError('Full recovery requires unchanged TC curve distribution')
        def convolution(config):
            method = config.get('tc_conv_method', 'shared' if config.get('tc_feedforward') else 'loop')
            if (distribution(config) == 'empirical_with_replacement'
                    and 'tc_curve_top_n' not in config and method == 'shared'):
                return 'per_level'  # Legacy empirical shared meant the full-level loop.
            # Loop/grouped differ only in the convolution backend, not sampling.
            return 'shared' if method == 'shared' else 'per_level'
        if convolution(current) != convolution(saved_config):
            raise ValueError('Full recovery requires unchanged tc_conv_method semantics')
        if distribution(current) == 'empirical_with_replacement':
            for key in ('tc_empirical_curve_bank', '_tc_empirical_identity'):
                if current.get(key) != saved_config.get(key):
                    raise ValueError(f'Full recovery requires unchanged {key}')
    from resistance_guard import saved_floor
    if saved_floor(current) != saved_floor(recovery['config']):
        raise ValueError('Full recovery requires unchanged resistance_floor_ohms; use an ordinary checkpoint for a new stage')
    if current.get('ft_corner_coupled_sampling', False) != recovery['config'].get('ft_corner_coupled_sampling', False):
        raise ValueError('Full recovery requires unchanged ft_corner_coupled_sampling; use an ordinary checkpoint for a new stage')
    for key in ('compute_time_fixed_std', 'compute_time_noise_std'):
        if current.get(key, 0.) != recovery['config'].get(key, 0.):
            raise ValueError(f'Full recovery requires unchanged {key}; use an ordinary checkpoint for a new stage')
    if current.get('timing_noise_scope', 'per_batch') != recovery['config'].get('timing_noise_scope', 'per_batch'):
        raise ValueError('Full recovery requires unchanged timing_noise_scope; use an ordinary checkpoint for a new stage')
    for key in ('physical_pretraining', 'physical_feedforward', 'physical_level',
                'tc_feedforward', 'tc_method', 'tc_tol', 'tc_step_size',
                'tc_num_steps', 'one_shot_conv',
                'toggle_timing_mode', 'toggle_y_time', 'z_over_y_time',
                'scale_train_recipe', 'one_over_q', 'v_dd', 'num_epochs',
                'override', 'distill_method', 'input_quant_bits',
                'center_student_input', 'normalize_student_input', '_teacher_preprocessing',
                'timm_aug_level', 'final_eval_only',
                'activation_random_curve_sharing',
                'health_check_epochs', 'health_check_batches',
                'health_check_seed', 'validation_mode',
                'final_head_type', 'final_repr_bits', 'final_weight_bits',
                'final_bias_bits', 'final_accumulator_bits', 'final_adc_noise_lsb',
                'final_head_quantize', 'final_head_clamp',
                'validation_manifest_checksum'):
        if key in current and key in recovery['config'] and current[key] != recovery['config'][key]:
            raise ValueError(f'Full recovery requires unchanged {key}; use an ordinary checkpoint for a new stage')
    for name in ('train_dataloader', 'val_dataloader'):
        if getattr(getattr(trainer, name, None), 'persistent_workers', False):
            raise ValueError('Exact epoch recovery requires persistent_workers=False')
    trainer.model.load_state_dict(checkpoint['net'], strict=True)
    for name, state in recovery['aux'].items():
        module = getattr(trainer, name, None)
        if name == '_crd_loss' and module is None:
            dims = [state[f'embed_{side}.linear.weight'].shape[1] for side in ('s', 't')]
            trainer._ensure_crd_initialized(*(torch.empty(1, dim, device=trainer.device)
                                              for dim in dims))
            module = trainer._crd_loss
        if module is None:
            raise ValueError(f'Resume requires the saved distillation module: {name}')
        module.load_state_dict(state)
    for name, state in recovery['components'].items():
        component = getattr(trainer, name, None)
        if component is None:
            raise ValueError(f'Resume requires {name}')
        component.load_state_dict(state)
    for name, attributes in recovery['runtime'].items():
        if name.endswith('._circuit'):
            head = trainer.model.get_submodule(name[:-len('._circuit')])
            module = head._circuit or head._build_circuit(head.weight)
        else:
            module = trainer.model.get_submodule(name)
        def to_device(value):
            if isinstance(value, torch.Tensor):
                return value.to(trainer.device)
            if isinstance(value, dict):
                return {key: to_device(item) for key, item in value.items()}
            return value
        for key, value in attributes.items():
            setattr(module, key, to_device(value))
    for name, state in recovery['loader_generators'].items():
        getattr(trainer, name).generator.set_state(state.cpu())
    rng = recovery['rng']
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'].cpu())
    if rng['cuda'] is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in rng['cuda']])
    print(f'Resuming completed epoch {checkpoint["epoch"]} from {path}')
    return checkpoint['epoch'], recovery['history']


def remove_latest(trainer):
    """Called only AFTER the existing final checkpoint writer succeeds."""
    path = latest_path(trainer)
    if os.path.exists(path):
        os.unlink(path)
