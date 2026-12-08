import numpy as np
import torch
import torch.nn as nn
import torchvision
import os
import inspect
import sys
import pickle
import subprocess
import json
import time
import tempfile
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
from copy import deepcopy

from pc_model import PCNet, PCNetWithMiddleConv, PCN_CLASSES
from pc_conv import PCConv, PCConvNoisy, PartialTiedPCConv
from bn_fuse import fuse_bn_recursively
from ode_pc import make_ode_block, wrap_ode_block
from data_utils import ToPackedRGGB, RawImgDataset, load_and_register_buffer, get_quant_model, _CIFAR_STATS
from scangen.data import NoiseCIFARDataset, MyNoiseCIFARDataset
from quant_helper import QUANT_HELPER_CLS, replace_with_quant_layers, QUANT_SCHEME_PC
from input_preprocessing import InputPreprocessedDataset

import logging
log = logging.getLogger(__name__)
log.propagate = False

# attach a handler that only prints the message
handler = logging.StreamHandler(sys.stderr)
handler.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(handler)


def _get_scangfi_location(task, img_type="scanGFI"):
    task_variable = "SCAN_TEST_{}_DATA".format(task.upper())
    data_path = os.environ.get(task_variable) or os.environ.get("SCAN_TEST_DATA")
    if data_path:
        data_path = os.path.abspath(data_path)
        return os.path.dirname(data_path), os.path.splitext(
            os.path.basename(data_path))[0]
    if os.environ.get("SCANGEN_DATA_ROOT"):
        # Share training's resolver; retain explicit evaluation-file precedence.
        from trainer import _resolve_cifar_data_root, _scan_cifar_input_name
        return (str(_resolve_cifar_data_root(img_type, task)),
                _scan_cifar_input_name(img_type, task))
    return (
        os.path.join(
            os.path.abspath(__file__).rpartition("/")[0].rpartition("/")[0],
            "cifar-10-data", "scanGFI"),
        ("ciFAIR100" if task == "cifar100" else "ciFAIR10")
        if img_type.lower() == "cifair" else task + "_raw",
    )


def get_eval_data(test_bs=2048, img_type="rgb", task="cifar10", shuffle=False,
                  input_quant_bits=None, center_student_input=False,
                  train=False, normalize_student_input=True):
    """Build an augmentation-free evaluation loader for either CIFAR split."""
    from cifar_rgb import cifar_task, require_rgb_alias, rgb_dataset_class
    require_rgb_alias(task, img_type)
    requested_task, task = task, cifar_task(task)
    if img_type in {"rgb", "rggb"}:
        if img_type == "rgb":
            mean, std = _CIFAR_STATS[task]
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                *([transforms.Normalize(mean, std)] if normalize_student_input else []), ])
        else:
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                ToPackedRGGB(return_orig=False), ])
        dataset_cls = rgb_dataset_class(requested_task, train=train)
        test_set = dataset_cls(root='../data', train=train, download=True, transform=transform_test)
    elif img_type.lower() in {"scangfi", "cifair"}:
        data_root, input_name = _get_scangfi_location(task, img_type)
        with tempfile.TemporaryDirectory() as tmpdir:
            conf_file = os.path.join(tmpdir, "config.json")
            subprocess.run("uv run scangen create-config --dataset {} {}".format(task, conf_file), shell=True)
            with open("{}".format(conf_file)) as fp:
                scangen_config = json.load(fp)
            test_set = MyNoiseCIFARDataset(
                root=data_root,
                input_name=input_name,
                train=train,
                noise_config=scangen_config["noise"],
                device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
            )
    else:
        transform_test = transforms.Compose([
            transforms.ToTensor(),
        ])
        test_set = RawImgDataset(root=os.path.join("../cifar-10-data", img_type), train=train, transform=transform_test)
    if input_quant_bits is not None or center_student_input:
        test_set = InputPreprocessedDataset(
            test_set, input_quant_bits, center_student_input)
    # Create a DataLoader
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=test_bs,
        shuffle=shuffle,
        num_workers=int(os.environ.get("DATALOADER_NUM_WORKERS", "2")),
    )
    return test_loader


def get_test_data(test_bs=2048, img_type="rgb", task="cifar10", shuffle=False,
                  input_quant_bits=None, center_student_input=False,
                  normalize_student_input=True):
    return get_eval_data(
        test_bs=test_bs, img_type=img_type, task=task, shuffle=shuffle,
        input_quant_bits=input_quant_bits,
        center_student_input=center_student_input, train=False,
        normalize_student_input=normalize_student_input)


def get_bn_calibration_data(bs=128, n_samples=None, img_type="rgb",
                            task="cifar10", input_quant_bits=None,
                            center_student_input=False, noisy_inp=False,
                            normalize_student_input=True):
    """Return augmentation-free training samples, optionally with sensor noise.

    BN recalibration retains its clean-input default. Operating-point selection
    explicitly enables sensor noise to match the training input distribution.
    """
    from cifar_rgb import cifar_task, require_rgb_alias
    require_rgb_alias(task, img_type)
    task = cifar_task(task)
    img_type_lower = img_type.lower()
    if img_type_lower in {"rgb", "rggb"}:
        if img_type_lower == "rgb":
            mean, std = _CIFAR_STATS[task]
            transform = transforms.Compose([
                transforms.ToTensor(),
                *([transforms.Normalize(mean, std)] if normalize_student_input else []),
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                ToPackedRGGB(return_orig=False),
            ])
        dataset_cls = (
            torchvision.datasets.CIFAR100
            if task == "cifar100" else torchvision.datasets.CIFAR10)
        train_set = dataset_cls(
            root="../data", train=True, download=True, transform=transform)
    elif img_type_lower in {"scangfi", "cifair"}:
        data_root, input_name = _get_scangfi_location(task, img_type)
        with tempfile.TemporaryDirectory() as tmpdir:
            conf_file = os.path.join(tmpdir, "config.json")
            subprocess.run(
                "uv run scangen create-config --dataset {} {}".format(
                    task, conf_file), shell=True, check=True)
            with open(conf_file) as fp:
                scangen_config = json.load(fp)
        train_set = MyNoiseCIFARDataset(
            root=data_root,
            input_name=input_name,
            train=True,
            noisy_inp=noisy_inp,
            augment=False,
            noise_config=scangen_config["noise"],
            device=torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"),
        )
    else:
        transform = transforms.Compose([transforms.ToTensor()])
        train_set = RawImgDataset(
            root=os.path.join("../cifar-10-data", img_type),
            train=True, transform=transform)

    if input_quant_bits is not None or center_student_input:
        train_set = InputPreprocessedDataset(
            train_set, input_quant_bits, center_student_input)
    if n_samples is not None:
        n_samples = min(int(n_samples), len(train_set))
        train_set = Subset(train_set, range(n_samples))
    return torch.utils.data.DataLoader(
        train_set, batch_size=bs, shuffle=False, num_workers=2,
        drop_last=False)


def get_calib_loader(bs=128, n_samples=None, img_type="rgb", task="cifar10"):
    if img_type in {"rgb", "rggb"}:
        if img_type == "rgb":
            # Todo: Should we keep the random crop here?
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)), ])
        else:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                ToPackedRGGB(return_orig=False),
                transforms.RandomCrop(16, padding=2),
                transforms.RandomHorizontalFlip(),
            ])
        train_set = torchvision.datasets.CIFAR10(root='../data', train=True, download=True, transform=transform_train)
    elif img_type.lower() in {"scangfi", "cifair"}:
        data_root, input_name = _get_scangfi_location(task, img_type)
        with tempfile.TemporaryDirectory() as tmpdir:
            conf_file = os.path.join(tmpdir, "config.json")
            subprocess.run("uv run scangen create-config --dataset {} {}".format(task, conf_file), shell=True)
            with open("{}".format(conf_file)) as fp:
                scangen_config = json.load(fp)
            train_set = MyNoiseCIFARDataset(
                root=data_root,
                input_name=input_name,
                train=True,
                noise_config=scangen_config["noise"],
                device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
            )
    else:
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomCrop(16, padding=2),
            transforms.RandomHorizontalFlip(),
        ])
        train_set = RawImgDataset(root=os.path.join("../cifar-10-data", img_type), train=True, transform=transform_train)
    if n_samples is not None:
        perm = torch.randperm(len(train_set))
        train_set = Subset(train_set, perm[:n_samples])
    calib_dataloader = torch.utils.data.DataLoader(train_set, batch_size=bs, shuffle=False, num_workers=2)
    return calib_dataloader


def test_once(net, test_dataloader=None, device='cpu', model_name=None, img_type="rgb", task="cifar10", wta=None):
    net = net.to(device)
    net.eval()
    if test_dataloader is None:
        test_dataloader = get_test_data(128, img_type=img_type, task=task)
    _total, _correct = 0, 0
    for batch_idx, (inputs, targets) in tqdm(enumerate(test_dataloader), total=len(test_dataloader), disable=True):
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.no_grad():
            if wta is None:
                output_tensor = net(inputs)
            else:
                output_tensor, wta_result = wta.forward(net, inputs)
        if wta is None:
            _, predicted = torch.max(output_tensor, 1)
        else:
            predicted = wta_result.predicted
            wta.record(wta_result, targets, output_tensor)
        _total += targets.size(0)
        _correct += (predicted == targets).sum().item()
    # Calculate the accuracy
    _acc = 100 * _correct / _total
    logging.warning("model_name: {}, Accuracy: {}".format(model_name, _acc))
    if wta is not None:
        wta.report()

def collect_init_args(module_class):
    all_args = set()
    for cls in module_class.__mro__:
        if cls is object:
            continue
        try:
            sig = inspect.signature(cls.__init__)
        except (ValueError, TypeError):
            continue

        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            all_args.add(name)
    return all_args


def filter_args(module_class, arg_dict):
    if module_class is None:
        return
    arg_set = collect_init_args(module_class)
    remove_args = set()
    for mod_arg in arg_dict:
        if mod_arg not in arg_set:
            log.info(f"{mod_arg} need to be removed for {module_class.__name__}")
            remove_args.add(mod_arg)
    for mod_arg in remove_args:
        arg_dict.pop(mod_arg)


def get_val_scale(model_path, device, model_struct=PCNet, pc_conv_layer=PCConvNoisy,
                  data_parallel=False, noise_to_bn=False, noise_to_linear=False, fuse_bn=True,
                  val_scale_frac=0.0, **kwargs):
    """
    Get the max possible values among all elements in all hidden representations.
    The value is calculated based on val_scale_frac fraction of training samples with model of ideal weights.
    """
    if val_scale_frac <= 0.0:
        return 0.0
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)), ])
    train_set = torchvision.datasets.CIFAR10(root='../data', train=True, download=True, transform=transform_train)
    samples_used = int(len(train_set) * val_scale_frac)
    subset, _ = torch.utils.data.random_split(train_set, [samples_used, len(train_set) - samples_used])
    train_dataloader = torch.utils.data.DataLoader(subset, batch_size=1024, shuffle=True, num_workers=2, drop_last=False)

    net_ = load_and_prepare_model(model_path=model_path, device=device, model_struct=model_struct,
                                  pc_conv_layer=pc_conv_layer, data_parallel=data_parallel,
                                  noise_to_bn=noise_to_bn, noise_to_linear=noise_to_linear,
                                  fuse_bn=fuse_bn, **kwargs)
    net_.eval()
    if not hasattr(net_, "get_max_hidden_val"):
        return 0.0

    val_scale = 0.0
    for (_input, _target) in train_dataloader:
        cur_max = net_.get_max_hidden_val(_input.to(device))
        val_scale = cur_max if cur_max > val_scale else val_scale
    logging.warning("Get val scale using: {} samples, val_scale={}".format(samples_used, val_scale))
    return val_scale


def load_and_prepare_model(model_path, device, model_struct=PCNet, pc_conv_layer=PCConvNoisy,
                           data_parallel=False, noise_to_bn=False, noise_to_linear=False, fuse_bn=True,
                           conv_only=False, ode_params=None, ode_wrapper_params=None, wrappers=None,
                           quant_params=None, **kwargs):
    # Recovery checkpoints contain Generator RNG states that must deserialize
    # on CPU. Model parameters/buffers are moved to `device` below.
    checkpoint_weight = torch.load(model_path, map_location="cpu", weights_only=False)
    model_args = checkpoint_weight["init_args"]["model_args"]
    mod_args = checkpoint_weight["init_args"]["kwargs"]

    # Get model used
    sd_model_struct = checkpoint_weight.get("net_type", None)
    model_struct = PCN_CLASSES[sd_model_struct] if sd_model_struct else model_struct
    log.warning("----- Using :{} model -----".format(model_struct.__name__))

    legacy_measured_activation_scope = (
        "measured_activation_scope" not in model_args)
    # filter out unused init arguments
    filter_args(model_struct, model_args)
    model_arg_names = collect_init_args(model_struct)
    model_overrides = {
        name: value for name, value in kwargs.items()
        if name in model_arg_names}
    if pc_conv_layer is not None:
        filter_args(pc_conv_layer, mod_args)
        filter_args(pc_conv_layer, kwargs)
    else:
        log.info("pc_conv_layer not specified")

    # check if we should use pc_conv_layer defined in the model loaded or the one passed in
    if "pc_conv_layer" in collect_init_args(model_struct) and pc_conv_layer is not None:
        model_args["pc_conv_layer"] = pc_conv_layer

    init_kwargs = {**model_args, **mod_args}
    init_kwargs.update(kwargs) # overwritten the loaded args with passed in kwargs (if overlapping keys exist)
    init_kwargs.update(model_overrides)
    if 'final_head_config' in model_overrides:
        init_kwargs['final_head_config'] = dict(model_args.get('final_head_config') or {},
                                               **model_overrides['final_head_config'])
    if ("measured_activation_scope" in model_arg_names and
            legacy_measured_activation_scope and
            "measured_activation_scope" not in model_overrides):
        init_kwargs["measured_activation_scope"] = "pc_only"

    net_ = model_struct(**init_kwargs)
    net_._measured_pooling_config = checkpoint_weight.get('measured_pooling', {'mode': 'resistive'})
    from voltage_rails import configure_model
    configure_model(net_, checkpoint_weight.get('voltage_rails'))
    net_ = net_.to(device)
    if isinstance(quant_params, dict):
        quant_scheme = get_quant_model(net_, device=device, **quant_params)
        logging.warning("Converted to quantized model with quant scheme: {}".format(quant_scheme))
    recovery_weights = ("training_recovery" in checkpoint_weight and
                        checkpoint_weight.get("checkpoint_weight_format") == "full_param")
    if data_parallel:
        net_ = nn.DataParallel(net_)
        _ = load_and_register_buffer(net_, checkpoint_weight['net'], device, load_weight_only="full_param" in model_path or recovery_weights)
        net_ = net_.module
    else:
        _ = load_and_register_buffer(net_, checkpoint_weight['net'], device, load_weight_only="full_param" in model_path or recovery_weights)

    if conv_only:
        log.warning("Replacing all transposed conv with conv")
        replace_transpose_conv(net_)

    # No batch normalization for each convolutional layers in PcConv layers
    # If there is any, then need to change the _init_noise function
    if fuse_bn:
        net_.eval()
        net_ = fuse_bn_recursively(net_)

    # Add noise
    if hasattr(net_, "add_noise"):
        noise_level = net_.noise_level
        #############################################################################
        # ODE related
        if isinstance(ode_params, dict):
            # Mismatch added later.
            net_ = make_ode_block(net_, noise_level=0.0, **ode_params)
            logging.warning("PcConv converted to ODEBlock, ode_params={}".format(ode_params))
            if isinstance(ode_wrapper_params, dict):
                net_, wrapper_lists = wrap_ode_block(net_, **ode_wrapper_params)
                logging.warning("ODEBlock in network wrapped, ode_wrapper_params={}".format(ode_wrapper_params))
                if isinstance(wrappers, dict):
                    wrappers["wrappers"] = wrapper_lists
            clean_params = {_name: _p.clone() for _name, _p in net_.named_parameters()}
            clean_buffs = {_name: _buf.clone() for _name, _buf in net_.named_buffers()}
            net_.noise_level = noise_level
            for _blk in net_.PcConvs:
                _blk.noise_level = noise_level
            # All mismatch added in this method
            net_.add_noise(noise_to_bn=True, noise_to_linear=True)  # Add noise to linear and bn also
        #############################################################################
        else:
            clean_params = {_name: _p.clone() for _name, _p in net_.named_parameters()}
            clean_buffs = {_name: _buf.clone() for _name, _buf in net_.named_buffers()}
            # When each PcConv is not ode_block, calling this will not add mismatch in-place to conv weights.
            # But will add mismatch to linear layers.
            net_.add_noise(noise_to_bn=noise_to_bn, noise_to_linear=noise_to_linear)
        if isinstance(noise_level, dict) or noise_level > 0.0:
            mean_abs = []
            for _name, _p in net_.named_parameters():
                if _name.startswith('linear.') and getattr(net_, 'final_head_type', 'old_ideal') != 'old_ideal':
                    continue
                if noise_to_bn and "bn" in _name.lower() and "pc" not in _name.lower():
                    assert torch.allclose(_p, torch.zeros_like(_p)) or not torch.allclose(_p, clean_params[_name])
                elif noise_to_linear and "linear" in _name.lower() and "pc" not in _name.lower():
                    assert torch.allclose(_p, torch.zeros_like(_p)) or not torch.allclose(_p, clean_params[_name])

                if isinstance(ode_params, dict):
                    assert torch.allclose(_p, torch.zeros_like(_p)) or not torch.allclose(_p, clean_params[_name]), "param name: {}".format(_name)
                    logging.warning("name: {}, noisy params mean: {}, min: {}, max: {}".format(
                        _name, _p.mean(), _p.min(), _p.max()))

                cur_mean_abs = torch.mean(torch.abs(_p - clean_params[_name]))
                mean_abs.append(cur_mean_abs)
                logging.info("Noise check, name: {}, is equal: {}, abs mean change: {}".format(
                    _name, torch.allclose(_p, clean_params[_name]), cur_mean_abs))
            logging.info("Summed abs mean change: {}".format(sum(mean_abs)))

            if noise_to_bn:
                # adding noise to running mean and variance of batch norm
                for _name, _buf in net_.named_buffers():
                    if _name.endswith(('running_mean', 'running_var')):
                        assert torch.allclose(_buf, torch.zeros_like(_buf)) or not torch.allclose(_buf, clean_buffs[_name])
            logging.warning("----- Noise added, sanity check passed -----")
        else:
            for _name, _p in net_.named_parameters():
                logging.warning("name: {}, clean params mean: {}, median: {}, min: {}, max: {}".format(
                    _name, _p.mean(), _p.median(), _p.min(), _p.max()))
    if hasattr(net_, "measured_activation_scope"):
        logging.warning(
            "Measured activation scope: %s",
            net_.measured_activation_scope)
    logging.warning("----- Model loaded -----")
    return net_


def replace_transpose_conv(module: nn.Module):
    for _name, _child in module.named_children():
        if isinstance(_child, nn.ConvTranspose2d):
            conv2d_fb = nn.Conv2d(in_channels=_child.in_channels, out_channels=_child.out_channels,
                                  kernel_size=_child.kernel_size, stride=_child.stride, padding=_child.padding,
                                  bias=_child.bias)
            conv2d_fb.weight.data = _child.weight.data.permute([1,0,2,3]).flip([2,3])
            setattr(module, "FBconv", conv2d_fb)
        replace_transpose_conv(_child)


def expand_and_save_weights(sample_imgs, model_path, device="cpu", model_struct=PCNet, pc_conv_layer=PCConvNoisy,
                            data_parallel=True, weight_dir="expanded_weights", model_suffix=".pt", model_name=None,
                            noise_to_bn=False, noise_to_linear=False, **kwargs):
    log.warning("----- Start to expand and save weights -----")
    # Load model
    net_ = load_and_prepare_model(model_path, device, model_struct, pc_conv_layer, data_parallel,
                                  noise_to_bn=noise_to_bn, noise_to_linear=noise_to_linear, **kwargs)
    # Save expanded weights
    if model_name is not None:
        weight_path = os.path.join(weight_dir, model_name)
    else:
        weight_path = os.path.join(weight_dir, model_path.split('/')[-1].split(model_suffix)[0])
    if os.path.isdir(weight_path) and any(os.scandir(weight_path)):
        log.warning("When running expand_and_save_weights, found expanded weights under {}".format(weight_path))
        return
    os.makedirs(weight_path, exist_ok=True)
    net_.eval()
    net_.save_expanded_weights(sample_imgs.to(device), weight_path)
    log.warning("----- weights expanded and saved -----")


def plot_layer_pcn_loss(sample_imgs, model_path, device="cpu", model_struct=PCNet, pc_conv_layer=PCConvNoisy,
                        data_parallel=True, loss_plot_dir="loss_plot", model_suffix=".t7", model_name=None,
                        noise_to_bn=False, noise_to_linear=False, **kwargs):
    log.warning("----- Start to plot layer PCN loss -----")
    noise_level = kwargs.get("noise_level", 0.0)
    if model_name is not None:
        loss_plot_dir = os.path.join(loss_plot_dir, model_name, "noise_level_{}".format(noise_level))
    else:
        loss_plot_dir = os.path.join(
            loss_plot_dir, model_path.split('/')[-1].split(model_suffix)[0], "noise_level_{}".format(noise_level))
    os.makedirs(loss_plot_dir, exist_ok=True)
    kwargs.update({"plot_path": loss_plot_dir})
    net_ = load_and_prepare_model(model_path, device, model_struct, pc_conv_layer, data_parallel,
                                  noise_to_bn=noise_to_bn, noise_to_linear=noise_to_linear, **kwargs)
    net_.eval()
    _ = net_(sample_imgs.to(device))
    log.warning("----- Loss is plotted -----")


def run_lr_cls_experiment(model_path, test_loader, noise_level_list, device="cpu", model_struct=PCNet,
                          pc_conv_layer=PCConvNoisy, data_parallel=True, noisy_trials=10, model_name=None,
                          noise_to_bn=False, noise_to_linear=False, fuse_bn=True,
                          scale_factor=None, plot_path="loss_plot/lr_cls_acc", val_scale=0.0,
                          conv_only=False, **kwargs):
    cycles, lr_pc = 5.0, 1.0 # default setting
    if isinstance(model_name, str):
        cycles = float(model_name.split("CLS")[0].split("_")[-1])
        lr_pc = float(model_name.split("LRPC")[0].split("_")[-1])
    log.warning("----- Model cycles: {}, LR PC: {} -----".format(cycles, lr_pc))
    scale_factor = scale_factor if scale_factor is not None else [1, 2, 4, 8, 10, 16, 20, 32, 50]
    sf_acc_dict, cls_list = {}, []
    for _sf in scale_factor:
        params_ = deepcopy(kwargs)
        if _sf == 0:
            log.warning("----- Test without PC recurrent -----")
            params_.update({"call_pc": False})
            cur_cls = 0
        else:
            cur_cls, cur_lr_pc = int(cycles * _sf), lr_pc / _sf
            assert np.allclose(cur_cls * cur_lr_pc, cycles * lr_pc)
            log.warning("----- Current cycles: {}, LR PC: {} -----".format(cur_cls, cur_lr_pc))
            params_.update({"cls": cur_cls, "lr": cur_lr_pc})
        cur_noise_acc = run_noise_experiment(model_path, test_loader, noise_level_list=noise_level_list,
                                 model_struct=model_struct, pc_conv_layer=pc_conv_layer, data_parallel=data_parallel,
                                 device=device, noisy_trials=noisy_trials, model_name=model_name,
                                 noise_to_bn=noise_to_bn, noise_to_linear=noise_to_linear,
                                 fuse_bn=fuse_bn, cls_scale=int(_sf), val_scale=val_scale,
                                 conv_only=conv_only, **params_)
        sf_acc_dict[cur_cls] = [cur_noise_acc[_nl] for _nl in noise_level_list]
        cls_list.append(cur_cls)
    noise_acc_dict = {}
    log.warning("-------- Cycles LR PC Experiment Result --------")
    log.warning("-------- Model name: {} --------".format(model_name))
    for i, _noise_level in enumerate(noise_level_list):
        noise_acc_dict[_noise_level] = (cls_list, [sf_acc_dict[_][i] for _ in cls_list])
        log.warning("Noise level: {}, cycles list: {}, Acc: {}".format(_noise_level, cls_list,
                                                          ["{:.2f}%".format(_) for _ in noise_acc_dict[_noise_level][1]]))
    plot_acc_diff_cls(noise_acc_dict, plot_path, model_name, cycles, lr_pc)
    log.warning("-------- Scaling cycles and lr experiment finished --------")


def plot_acc_diff_cls(noise_acc_dict, plot_path, model_name, cycles, lr_pc):
    save_dir = os.path.join(plot_path, model_name)
    os.makedirs(save_dir, exist_ok=True)
    plt.rcParams['font.family'] = 'Times New Roman'
    fig, ax = plt.subplots(figsize=(8, 4))

    noise_level_list = list(noise_acc_dict.keys())
    cls_list = noise_acc_dict[noise_level_list[0]][0]

    for cur_nl in sorted(noise_level_list):
        cur_tup = noise_acc_dict[cur_nl]
        label = f"pvt noise level = {cur_nl}"
        ax.plot(cur_tup[0], cur_tup[1], label=label)

    ax.set_xlabel("Number of cycles")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True)

    # place legend to the right
    ax.legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0,
        prop={'family': 'Times New Roman'}
    )
    title = "Model trained with cycles = {}, lr pc = {}".format(cycles, lr_pc)
    ax.set_title(title)

    # make room on the right for the legend
    fig.tight_layout(rect=(0.0, 0.0, 0.8, 1.0))
    fig.savefig(os.path.join(str(save_dir), "cls_vs_acc_noiseList_{}_clsList_{}.pdf".format(noise_level_list, cls_list)),
                format="pdf", bbox_inches="tight")
    with open(os.path.join(str(save_dir), "noise_acc_dict.pkl"), "wb") as fp:
        pickle.dump(noise_acc_dict, fp)


def run_cifar_once(net, test_loader, val_scale, device):
    total = 0
    correct = 0

    for batch_idx, (inputs, targets) in tqdm(enumerate(test_loader), total=len(test_loader), disable=False):
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.no_grad():
            if val_scale > 0.0:
                output_tensor = net(inputs / val_scale, False)
            else:
                output_tensor = net(inputs)
            if torch.isnan(output_tensor).any():
                logging.warning("=====> Output tensor contains nan values. <=====")

        # Get the predicted class
        _, predicted = torch.max(output_tensor, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()

    # Calculate the accuracy
    accuracy = 100 * correct / total
    return accuracy


def run_noise_experiment(model_path, test_loader, noise_level_list, device="cpu", model_struct=PCNet,
                         pc_conv_layer=PCConvNoisy, data_parallel=True, noisy_trials=10, model_name=None,
                         noise_to_bn=False, noise_to_linear=False, fuse_bn=True, cls_scale=1, val_scale=0.0,
                         conv_only=False, **kwargs):
    noise_acc, noise_acc_spec = {}, {}
    for noise_level in noise_level_list:
        trials = noisy_trials if noise_level > 0 else 1
        acc_list = []
        for t in range(trials):
            # reinitialize net with different noise during each trial
            params_ = deepcopy(kwargs)
            params_.update({"noise_level": noise_level})
            net_ = load_and_prepare_model(model_path, device, model_struct, pc_conv_layer, data_parallel,
                                          noise_to_bn=noise_to_bn, noise_to_linear=noise_to_linear,
                                          fuse_bn=fuse_bn, conv_only=conv_only, **params_)
            net_.eval()
            accuracy = run_cifar_once(net_, test_loader, val_scale, device)
            acc_list.append(accuracy)
            log.warning(f'Test Accuracy at noise level {noise_level}: {accuracy:.2f}%')
        avg_acc = sum(acc_list) / len(acc_list)
        noise_acc[noise_level] = avg_acc
        noise_acc_spec[noise_level] = acc_list
        log.warning("Average test acc over {} trials is {}".format(trials, avg_acc))
    if cls_scale == 1:
        log.warning("-------- Final Result --------")
    else:
        log.warning("-------- Final Result Cycles LR PC Experiment with scale: {} --------".format(cls_scale))
    log.warning("-------- Model name: {} --------".format(model_name))
    for _nl, _acc in noise_acc.items():
        log.warning("Noise level: {}, Acc:{:.2f}%".format(_nl, _acc))

    # save noise acc spec to a pkl
    spec_path = os.path.join("logs/acc_noisy_test", "{}_{}.pkl".format(model_name, noise_level_list))
    with open(spec_path, "wb") as fp:
        pickle.dump(noise_acc_spec, fp)
    log.warning("-------- Noisy experiment finished, spec saved to {} --------".format(spec_path))
    return noise_acc


def run_quant_experiment(model_path, test_loader, calib_loader, sigma_lsb_list, device="cpu", model_struct=PCNet,
                         pc_conv_layer=PCConvNoisy, data_parallel=True, noisy_trials=10, model_name=None,
                         noise_to_bn=False, noise_to_linear=False, fuse_bn=True, cls_scale=1, val_scale=0.0,
                         conv_only=False, pvt_level=None, quant_cls=None, act_quant_cls=None, act_perc=0.9999,
                         agg_bits=8, w_quant_type="per_tensor", w_bits=4, act_bits=4, qat_model=False, max_inp=None,
                         **kwargs):
    noise_acc, noise_acc_spec = {}, {}
    # Note: noise_level here is the sigma in LSB for modeling activation noise
    for noise_level in sigma_lsb_list:
        trials = noisy_trials if noise_level > 0 else 1
        acc_list = []
        for t in range(trials):
            # reinitialize net with different noise during each trial
            params_ = deepcopy(kwargs)
            params_.update({"noise_level": 0.0})
            quant_params = None
            if qat_model:
                # Convert to quant layers then load state dict
                # Use loaded calibration result, pass calib_loader with None
                quant_params = {"quant_cls": quant_cls, "act_quant_cls": act_quant_cls,
                                "calib_loader": None, "sigma_lsb": noise_level, "max_inp": max_inp,
                                "pvt_level": pvt_level, "agg_bits": agg_bits, "w_quant_type": w_quant_type,
                                "act_perc": act_perc, "w_bits": w_bits, "act_bits": act_bits}
            net_ = load_and_prepare_model(model_path, device, model_struct, pc_conv_layer, data_parallel,
                                          noise_to_bn=noise_to_bn, noise_to_linear=noise_to_linear,
                                          fuse_bn=fuse_bn, conv_only=conv_only, quant_params=quant_params, **params_)
            net_.eval()
            if not qat_model:
                # Load model first, then do quant layer replacement and calibration
                quant_scheme = get_quant_model(net_, quant_cls=quant_cls, act_quant_cls=act_quant_cls,
                                               calib_loader=calib_loader, sigma_lsb=noise_level, max_inp=max_inp,
                                               pvt_level=pvt_level, agg_bits=agg_bits, w_quant_type=w_quant_type,
                                               act_perc=act_perc, w_bits=w_bits, act_bits=act_bits, device=device)
                logging.warning("Converted to quantized model with quant scheme: {}".format(quant_scheme))

            # Calculate the accuracy
            accuracy = run_cifar_once(net_, test_loader, val_scale, device)
            acc_list.append(accuracy)
            log.warning(f'Test Accuracy at activation noise level {noise_level} LSB: {accuracy:.2f}%')
        avg_acc = sum(acc_list) / len(acc_list)
        noise_acc[noise_level] = avg_acc
        noise_acc_spec[noise_level] = acc_list
        logging.warning("Average test acc over {} trials is {}".format(trials, avg_acc))
    if cls_scale == 1:
        logging.warning("-------- Final Result --------")
    else:
        logging.warning("-------- Final Result Cycles LR PC Experiment with scale: {} --------".format(cls_scale))
    logging.warning("-------- Model name: {} --------".format(model_name))
    for _nl, _acc in noise_acc.items():
        logging.warning("Noise level: {}, Acc:{:.2f}%".format(_nl, _acc))

    # save noise acc spec to a pkl
    spec_path = os.path.join("logs/acc_noisy_test", "{}_{}act_noise.pkl".format(model_name, sigma_lsb_list))
    with open(spec_path, "wb") as fp:
        pickle.dump(noise_acc_spec, fp)
    log.warning("-------- Noisy experiment finished, spec saved to {} --------".format(spec_path))
    return noise_acc


if __name__ == '__main__':
    batch_size = 4096 * 2
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log.warning(f'Using device: {device}')

    # Create a DataLoader
    test_loader_ = get_test_data()

    # set different model initialization parameters here
    model_path_ = "checkpoint/PredNetBpD_5_30CLS_FalseNes_0.001WD_FalseTIED_4REP_best_ckpt.t7"
    weight_dir_ = "expanded_weights"
    loss_plot_dir_ = "loss_plot"
    expanded_weight_path = os.path.join(weight_dir_, model_path_.split('/')[-1].split(".t7")[0])

    # save and expand models
    expand_and_save = False
    if expand_and_save:
        model_params = {"num_classes": 10, "cls": 30, "lr": 1e-2, "noise_level": 0, "solver": 'LD',
                        "layer_number": [0, 1, 2, 3, 4], "num_iterations": 30, "train_weight": False}
        expand_and_save_weights(next(iter(test_loader_))[0], model_path=model_path_, device=device,
                                weight_dir=weight_dir_, **model_params)

    # plot noise level 0
    test_no_noise = False
    if test_no_noise:
        model_params = {"num_classes": 10, "cls": 30, "lr": 1e-2, "noise_level": 0, "solver": 'LD',
                        "layer_number": [0, 1, 2, 3, 4], "num_iterations": 30, "train_weight": False,
                        "pcn_weight_type": "fb", "use_relu": False,
                        "pc_weight": expanded_weight_path}
        plot_layer_pcn_loss(next(iter(test_loader_))[0], model_path=model_path_, device=device,
                            loss_plot_dir=loss_plot_dir_, **model_params)
        model_params.update({"solver": "SGD"})
        plot_layer_pcn_loss(next(iter(test_loader_))[0], model_path=model_path_, device=device,
                            loss_plot_dir=loss_plot_dir_, **model_params)

    # noise experiments
    noise_experiment = True
    if noise_experiment:
        model_params = {"num_classes": 10, "cls": 30, "lr": 1e-2, "noise_level": None, "solver": 'LD',
                        "layer_number": [0, 1, 2, 3, 4], "num_iterations": 30, "train_weight": False,
                        "pcn_weight_type": "ff", "use_relu": True,
                        "noise_to_ff": False, "noise_to_bp": False,
                        "pc_weight": expanded_weight_path, "plot_path": None}
        noise_level_list_ = [0, 0.05, 0.1, 0.15, .20, .25, .30, .35, .40]
        run_noise_experiment(model_path_, test_loader_, noise_level_list=noise_level_list_,
                             device=device, noisy_trials=5, **model_params)
