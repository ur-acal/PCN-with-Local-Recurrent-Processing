"""Physical clamp bounds, deliberately independent of the reference v_dd/q.

The context is forward-local, not mutable circuit state. A checkpointed RHS
captures it for replay, so a later batch/validation cannot change its bounds.
No component curve is sampled or reinterpreted here.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import logging
import inspect
import math
import os
import re
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from pc_conv import ReLUX

DEFAULT_SUPPLIES = '1.176:1.200:1.224'
_rail = ContextVar('physical_voltage_rail', default=None)
_tokens = ContextVar('physical_voltage_rail_tokens', default=())


def parse_supplies(value):
    try:
        values = tuple(float(v) for v in str(value).split(':'))
    except (TypeError, ValueError) as error:
        raise ValueError('corner_supply_voltages must be V0:V1:V2 in volts') from error
    if len(values) != 3 or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('corner_supply_voltages requires three finite positive supplies')
    return values


def add_arguments(parser):
    for key, options in (
            ('voltage_rail_mode', dict(choices=('fixed', 'corner'))),
            ('corner_supply_voltages', dict(type=str))):
        if '--' + key not in parser._option_string_actions:
            parser.add_argument('--' + key, default=os.environ.get(key.upper()) or None,
                                **options)


def resolve_args(args, checkpoint=None):
    saved = (checkpoint or {}).get('voltage_rails') or {}
    args.voltage_rail_mode = getattr(args, 'voltage_rail_mode', None) or saved.get('mode', 'fixed')
    args.corner_supply_voltages = (getattr(args, 'corner_supply_voltages', None)
                                  or saved.get('supplies', DEFAULT_SUPPLIES))
    if args.voltage_rail_mode not in ('fixed', 'corner'):
        raise ValueError('Unknown voltage_rail_mode')
    parse_supplies(args.corner_supply_voltages)
    return args


def cli_args(args):
    result = []
    for key in ('voltage_rail_mode', 'corner_supply_voltages'):
        value = getattr(args, key, None)
        if value is not None:
            result.extend(('--' + key, str(value)))
    return result


def options(args, *, evaluation=False):
    corner = None
    if evaluation and not getattr(args, 'selection_training_hardware', False):
        from wta import resolve_evaluation_corner
        # A named network case is authoritative; component substitutions are
        # intentional ablations, not a second declaration of network supply.
        label = str(getattr(args, 'ablation_case_name', '')).upper()
        corner = (label if re.fullmatch(r'(TT|FF|SS|FS|SF)_V[012]_T[012]', label)
                  else resolve_evaluation_corner(args, required=False))
    return dict(voltage_rail_mode=getattr(args, 'voltage_rail_mode', None),
                corner_supply_voltages=getattr(args, 'corner_supply_voltages', None),
                network_corner=corner)


def metadata(model):
    if isinstance(model, nn.DataParallel):
        model = model.module
    return dict(getattr(model, '_voltage_rail_config', None)
                or dict(mode='fixed', supplies=DEFAULT_SUPPLIES))


def corner_rail(config, corner):
    if config['mode'] != 'corner' or corner is None:
        return None
    match = re.fullmatch(r'(TT|FF|SS|FS|SF)_V([012])_T[012]', str(corner).upper())
    if match is None:
        raise ValueError(f'Invalid active network corner: {corner!r}')
    return parse_supplies(config['supplies'])[int(match[2])] / 2


def effective_rail(reference):
    value = _rail.get()
    return reference if value is None else value


def current_rail():
    return _rail.get()


@lru_cache(maxsize=128)
def _rail_tensor(value, device, dtype):
    # Immutable constants: avoid allocating/copying a CPU scalar to the GPU at
    # every measured-activation RHS evaluation. Never mutate these tensors.
    # An evaluation may populate this cache under inference_mode; the same
    # constant must remain usable by autograd in a later training forward.
    with torch.inference_mode(False):
        return torch.tensor(value, device=device, dtype=dtype)


def rail_tensor(reference, inputs):
    value = current_rail()
    return (reference.to(inputs) if value is None
            else _rail_tensor(value, inputs.device, inputs.dtype))


@contextmanager
def rail_context(value):
    token = _rail.set(value)
    try:
        yield
    finally:
        _rail.reset(token)


def _enter_forward(model, inputs):
    token = _rail.set(None)
    _tokens.set((*_tokens.get(), (id(model), token)))
    sampler = getattr(model, '_ft_corner_coupled_sampler', None)
    corner = (sampler.active_corner if sampler is not None and model.training
              else getattr(model, '_voltage_rail_corner', None))
    value = corner_rail(model._voltage_rail_config, corner)
    model._last_voltage_rail = (value if value is not None else
                               getattr(model, '_voltage_rail_reference', None))
    model._last_voltage_rail_corner = corner
    _rail.set(value)


def _leave_forward(model, inputs, output):
    tokens = _tokens.get()
    # A preceding pre-hook may fail before our entry hook ever runs.
    if not tokens or tokens[-1][0] != id(model):
        return
    _rail.reset(tokens[-1][1])
    _tokens.set(tokens[:-1])


def configure_model(model, config=None, *, corner=None):
    config = dict(config or metadata(model))
    checked = resolve_args(SimpleNamespace(), {'voltage_rails': config})
    model._voltage_rail_config = dict(mode=checked.voltage_rail_mode,
                                    supplies=checked.corner_supply_voltages)
    model._voltage_rail_corner = corner
    corner_rail(model._voltage_rail_config, corner)  # validate before any probes
    if not hasattr(model, '_voltage_rail_hooks'):
        # FT's prepend=True coordinator runs first. Ordinary activation hooks
        # and all child modules then see the same rail. Always reset on failure.
        model._voltage_rail_hooks = (
            model.register_forward_pre_hook(_enter_forward),
            model.register_forward_hook(_leave_forward, always_call=True))
    return model


def physical_setup(function):
    """Scope physical construction/probes and install the same forward policy."""
    @wraps(function)
    def setup(*args, **kwargs):
        model = args[0] if args else kwargs[next(iter(inspect.signature(function).parameters))]
        saved = metadata(model)
        mode = kwargs.pop('voltage_rail_mode', None) or saved['mode']
        supplies = kwargs.pop('corner_supply_voltages', None) or saved['supplies']
        corner = kwargs.pop('network_corner', None)
        config = dict(mode=mode, supplies=supplies)
        resolve_args(SimpleNamespace(), {'voltage_rails': config})
        if kwargs.get('physical', True) is False:
            corner = None  # unitless physical pretraining is not corner evaluation
        with rail_context(corner_rail(config, corner)):
            result = function(*args, **kwargs)
        target = result[0] if isinstance(result, tuple) else result
        signature = inspect.signature(function)
        reference = kwargs.get('v_dd')
        if reference is None and 'v_dd' in signature.parameters:
            reference = signature.bind_partial(*args, **kwargs).arguments.get(
                'v_dd', signature.parameters['v_dd'].default)
        if reference is not None:
            target._voltage_rail_reference = float(reference)
        configure_model(target, config, corner=corner)
        bound = corner_rail(config, corner)
        logging.warning('Voltage rails: mode=%s supplies=%s corner=%s reference_v_dd=%s effective_rail=%s',
                        mode, supplies, corner, reference,
                        reference if bound is None else bound)
        return result
    return setup


class RailHardtanh(nn.Hardtanh):
    """Native Hardtanh endpoint gradients with a forward-local physical cap."""
    def __init__(self, reference, cap=None):
        self.reference = float(reference)
        self.cap = None if cap is None else float(cap)
        super().__init__(-float(reference), float(reference))

    @property
    def max_val(self):
        rail = effective_rail(self.reference)
        return rail if self.cap is None else min(self.cap, rail)

    @max_val.setter
    def max_val(self, value):
        pass  # nn.Hardtanh initializes attributes; bounds are resolved above

    @property
    def min_val(self):
        return -self.max_val

    @min_val.setter
    def min_val(self, value):
        pass


class RailReLUX(ReLUX):
    """Preserve legacy ReLUX arithmetic; vary only its physical cap."""
    def __init__(self, reference, cap=None):
        nn.Module.__init__(self)
        self.reference = float(reference)
        self.set_scale(cap)

    def set_scale(self, cap):
        # QAT cap can be a CUDA scalar. Convert once per scale update, as the
        # legacy ReLUX did, not once per RHS call (which would synchronize).
        self.cap = None if cap is None else float(cap)

    @property
    def scale(self):
        rail = effective_rail(self.reference)
        upper = rail if self.cap is None else min(float(self.cap), rail)
        return 6 / float(upper)

    def forward(self, x):
        scale = self.scale
        return F.relu6(x * scale) / scale
