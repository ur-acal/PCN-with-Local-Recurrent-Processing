import hashlib
import logging
import pickle
import types
from functools import wraps
from collections import OrderedDict, deque

import numpy as np
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random
from copy import deepcopy

from tqdm import tqdm

from pc_model import PCNet
from utils import interpolate_R_eff


def mask_set_val(dst_mat, src_val):
    mask = (dst_mat > 0).flatten()
    # print("src_val shape: {}, dst_mat shape: {}, non-zero vals in dst_mat: {}".format(src_val.shape, dst_mat.shape, torch.sum(mask)))
    dst_shape = dst_mat.shape

    dst_mat = dst_mat.flatten()
    src_val_flat = src_val.flatten()

    dst_mat.masked_scatter_(mask, src_val_flat)
    dst_mat = dst_mat.view(dst_shape)

    return dst_mat


def build_unrolled_csr_padded(C_in, H_pad, W_pad, C_out, k_h, k_w,
                              H_out, W_out, rows, stride, kernel):
    device, dtype = kernel.device, kernel.dtype
    out_dim    = C_out * rows
    in_dim_pad = C_in * H_pad * W_pad
    s = stride

    nnz_per_row = C_in * k_h * k_w
    crow = torch.arange(0, out_dim + 1, device=device, dtype=torch.int64) * nnz_per_row

    # base columns per output-spatial row (within one input channel)
    base_cols_per_row = []
    for i in range(H_out):
        for j in range(W_out):
            cols = []
            for ki in range(k_h):
                for kj in range(k_w):
                    ui = i * s + ki
                    vj = j * s + kj
                    cols.append(ui * W_pad + vj)
            base_cols_per_row.append(cols)
    base_cols = torch.tensor(base_cols_per_row, device=device, dtype=torch.int64)  # [rows, k_h*k_w]

    # expand across input channels for ONE oc-block
    ic_offsets = (torch.arange(C_in, device=device, dtype=torch.int64) * (H_pad * W_pad)).view(1, -1, 1)
    cols_one_block = (base_cols.unsqueeze(1) + ic_offsets).reshape(rows, -1)      # [rows, C_in*k_h*k_w]

    # tile for all output channels
    col_indices = cols_one_block.repeat(C_out, 1).reshape(-1)                      # [out_dim * nnz_per_row]

    # values: per row, concat ker[oc, ic].flatten() for ic over 0..C_in-1
    ker_flat = kernel.reshape(C_out, C_in, -1)                                     # [C_out, C_in, k_h*k_w]
    vals_one_row_order = ker_flat.reshape(-1)                                      # oc-major, then ic, then elems
    values = vals_one_row_order.repeat_interleave(rows).to(dtype)

    return torch.sparse_csr_tensor(crow, col_indices, values,
                                   size=(out_dim, in_dim_pad),
                                   dtype=dtype, device=device)


def build_unrolled_csr_trimmed(C_in, H, W, C_out, k_h, k_w,
                               H_out, W_out, rows, stride, padding, kernel):
    device, dtype = kernel.device, kernel.dtype
    out_dim = C_out * rows
    in_dim  = C_in * H * W
    s, p = stride, padding

    crow = [0]
    cols = []
    vals = []

    for oc in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                nnz_row = 0
                for ic in range(C_in):
                    for ki in range(k_h):
                        for kj in range(k_w):
                            ui = i * s + ki
                            vj = j * s + kj
                            # keep only if (ui, vj) lies inside unpadded window
                            if (p <= ui < p + H) and (p <= vj < p + W):
                                raw_col = (ui - p) * W + (vj - p)       # within one input channel
                                cols.append(ic * (H * W) + raw_col)     # global column
                                vals.append(kernel[oc, ic, ki, kj].item())
                                nnz_row += 1
                crow.append(crow[-1] + nnz_row)

    crow = torch.tensor(crow, dtype=torch.int64, device=device)
    cols = torch.tensor(cols, dtype=torch.int64, device=device)
    vals = torch.tensor(vals, dtype=dtype, device=device)

    return torch.sparse_csr_tensor(crow, cols, vals,
                                   size=(out_dim, in_dim),
                                   dtype=dtype, device=device)

def conv2d_to_matrix_fixed_padding(input_shape, kernel, stride=1, padding=0, *,
                                   return_padded_input=False):
    C_in, H, W = input_shape
    C_out, _, k_h, k_w = kernel.shape
    p, s = padding, stride

    # Output dims
    H_out = (H + 2 * p - k_h) // s + 1
    W_out = (W + 2 * p - k_w) // s + 1
    rows = H_out * W_out

    # Work on padded grid first
    H_pad, W_pad = H + 2 * p, W + 2 * p
    in_pad_size = H_pad * W_pad

    # Base mask on padded grid
    base_matrix_pad = torch.zeros((rows, in_pad_size), dtype=kernel.dtype, device=kernel.device)
    for i in range(H_out):
        for j in range(W_out):
            r = i * W_out + j
            for ki in range(k_h):
                for kj in range(k_w):
                    ui = i * s + ki
                    vj = j * s + kj
                    c = ui * W_pad + vj
                    base_matrix_pad[r, c] = 1

    # Label on padded grid
    B_labeled_pad = np.full((rows, in_pad_size), "", dtype=object)
    for i in range(H_out):
        for j in range(W_out):
            r = i * W_out + j
            for ki in range(k_h):
                for kj in range(k_w):
                    ui = i * s + ki
                    vj = j * s + kj
                    c = ui * W_pad + vj
                    if base_matrix_pad[r, c] != 0:
                        B_labeled_pad[r, c] = f"{ki + 1}{kj + 1}"

    if not return_padded_input and p > 0:
        # trimmed (unpadded) CSR
        kernel_matrix = build_unrolled_csr_trimmed(
            C_in, H, W, C_out, k_h, k_w, H_out, W_out, rows, s, p, kernel
        )

        # keep mask for labels/mask (unchanged behavior)
        keep = torch.zeros((H_pad, W_pad), dtype=torch.bool, device=kernel.device)
        keep[p:H_pad - p, p:W_pad - p] = True
        keep = keep.flatten()

        base_matrix = base_matrix_pad[:, keep]
        B_labeled = B_labeled_pad[:, keep.cpu().numpy()]
    else:
        # padded CSR
        kernel_matrix = build_unrolled_csr_padded(
            C_in, H_pad, W_pad, C_out, k_h, k_w, H_out, W_out, rows, s, kernel
        )
        base_matrix = base_matrix_pad
        B_labeled = B_labeled_pad

    return kernel_matrix, base_matrix, B_labeled


def build_unrolled_dtc_metadata(mat, input_shape, meta):
    """Map each expanded CSR value back to its original convolution kernel output."""
    inp_chan, inp_h, inp_w = (int(v) for v in input_shape)
    out_chan = int(meta["out_chan"])
    ker_h, ker_w = int(meta["ker_h"]), int(meta["ker_w"])
    stride, padding = int(meta["stride"]), int(meta["padding"])
    out_h = (inp_h + 2 * padding - ker_h) // stride + 1
    out_w = (inp_w + 2 * padding - ker_w) // stride + 1
    spatial_rows = out_h * out_w

    crow = mat.crow_indices()
    row_ids = torch.arange(
        mat.shape[0], device=crow.device, dtype=torch.int64).repeat_interleave(
            crow[1:] - crow[:-1])
    cols = mat.col_indices()

    output_channel = torch.div(row_ids, spatial_rows, rounding_mode="floor")
    output_spatial = row_ids.remainder(spatial_rows)
    output_row = torch.div(output_spatial, out_w, rounding_mode="floor")
    output_col = output_spatial.remainder(out_w)

    input_channel = torch.div(cols, inp_h * inp_w, rounding_mode="floor")
    input_spatial = cols.remainder(inp_h * inp_w)
    input_row = torch.div(input_spatial, inp_w, rounding_mode="floor")
    input_col = input_spatial.remainder(inp_w)

    kernel_row = input_row + padding - output_row * stride
    kernel_col = input_col + padding - output_col * stride
    valid = (
        (output_channel >= 0) & (output_channel < out_chan) &
        (input_channel >= 0) & (input_channel < inp_chan) &
        (kernel_row >= 0) & (kernel_row < ker_h) &
        (kernel_col >= 0) & (kernel_col < ker_w)
    )
    if not bool(valid.all()):
        raise RuntimeError("Could not map every expanded CSR value to a DTC output.")

    dtc_block_ids = output_channel * inp_chan + input_channel
    dtc_output_ids = kernel_row * ker_w + kernel_col
    return dtc_block_ids, dtc_output_ids

@torch.no_grad()
def expanded_weight_cache_fingerprint(model, input_shape):
    """Fingerprint the effective convolutions that Validator will expand."""
    digest = hashlib.sha256()
    digest.update(b"validator-expanded-weights-v1\0")
    digest.update(repr(tuple(int(v) for v in input_shape)).encode("utf-8"))
    digest.update(b"\0")
    num_convs = 0
    for layer_idx, layer in enumerate(model.PcConvs):
        for module_name, module in layer.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue
            num_convs += 1
            geometry = (
                int(layer_idx), module_name, int(module.in_channels),
                int(module.out_channels), tuple(module.kernel_size),
                tuple(module.stride), tuple(module.padding),
                tuple(module.dilation), int(module.groups),
                str(module.padding_mode),
            )
            digest.update(repr(geometry).encode("utf-8"))
            digest.update(b"\0")
            weight = module.weight.detach().cpu().contiguous()
            digest.update(str(weight.dtype).encode("utf-8"))
            digest.update(repr(tuple(weight.shape)).encode("utf-8"))
            digest.update(weight.view(torch.uint8).numpy().tobytes())
            digest.update(b"\0")
    if num_convs == 0:
        raise ValueError("Validator could not find any Conv2d weights to expand.")
    return digest.hexdigest()[:16]


@torch.no_grad()
def cached_unrolled_weight_matches(entry, conv, input_shape):
    """Validate a legacy expanded entry against the current effective weight."""
    if not isinstance(entry, dict) or "weight" not in entry or "meta" not in entry:
        return False
    mat, meta = entry["weight"], entry["meta"]
    if not getattr(mat, "is_sparse_csr", False):
        return False
    if conv.groups != 1 or tuple(conv.dilation) != (1, 1):
        return False

    inp_chan, inp_h, inp_w = (int(v) for v in input_shape)
    stride = conv.stride[0] if isinstance(conv.stride, tuple) else conv.stride
    padding = conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding
    ker_h, ker_w = (
        conv.kernel_size if isinstance(conv.kernel_size, tuple)
        else (conv.kernel_size, conv.kernel_size))
    expected_meta = {
        "padding": int(padding),
        "stride": int(stride),
        "ker_h": int(ker_h),
        "ker_w": int(ker_w),
        "inp_chan": int(conv.in_channels),
        "out_chan": int(conv.out_channels),
    }
    if any(int(meta.get(name, -1)) != value
           for name, value in expected_meta.items()):
        return False
    if inp_chan != conv.in_channels:
        return False

    out_h = (inp_h + 2 * int(padding) - int(ker_h)) // int(stride) + 1
    out_w = (inp_w + 2 * int(padding) - int(ker_w)) // int(stride) + 1
    expected_shape = (
        conv.out_channels * out_h * out_w,
        conv.in_channels * inp_h * inp_w,
    )
    if tuple(mat.shape) != expected_shape:
        return False

    try:
        block_ids, output_ids = build_unrolled_dtc_metadata(
            mat, input_shape, meta)
    except (RuntimeError, ValueError):
        return False
    input_channel = block_ids.remainder(conv.in_channels)
    output_channel = torch.div(
        block_ids, conv.in_channels, rounding_mode="floor")
    kernel_row = torch.div(output_ids, int(ker_w), rounding_mode="floor")
    kernel_col = output_ids.remainder(int(ker_w))
    expected_values = conv.weight[
        output_channel, input_channel, kernel_row, kernel_col]
    return torch.equal(mat.values(), expected_values)


def _save_expanded_weight_cache(stored, path):
    temporary_path = "{}.tmp.{}".format(path, os.getpid())
    torch.save(stored, temporary_path)
    os.replace(temporary_path, path)


def snapshot_clean_mvm_mat_values(net):
    clean_vals = OrderedDict()
    for mod_name, m in net.named_modules():
        if isinstance(m, MVMConv):
            # Cache the clean expanded weights in MVMConv for pulse-based implementation.
            if not hasattr(m, "clean_mat_values"):
                m.clean_mat_values = m.mat.values().detach().clone()
            clean_vals[mod_name] = m.clean_mat_values
    return clean_vals

def assert_mvm_mats_all_values_noised(net, clean_vals, max_print=10, allow_unchanged_frac=1e-4):
    """
    allow_unchanged_frac:
      - 0.0 => fail if ANY unchanged nonzero entry exists
      - e.g. 1e-6 => allow up to 1e-6 fraction unchanged among nonzero entries
    Notice:
     with nnz ~= 0.6M each layer and 20 layers in total, it COULD happen that at least 1 random
     noise is sampled as zero such that the most strict assertion will fail.
    """
    for mod_name, m in net.named_modules():
        if not isinstance(m, MVMConv):
            continue

        cur = m.mat.values()
        ref = clean_vals[mod_name]

        assert cur.numel() == ref.numel(), f"{mod_name}.mat: nnz changed"

        # Multiplicative noise leaves ref==0 unchanged; ignore those.
        nz = (ref != 0)
        total = int(nz.sum().item())
        if total == 0:
            continue

        unchanged_mask = (cur == ref) & nz
        n_unchanged = int(unchanged_mask.sum().item())
        frac_unchanged = n_unchanged / total

        if frac_unchanged > allow_unchanged_frac:
            idx = unchanged_mask.nonzero(as_tuple=False).flatten()
            k = min(max_print, idx.numel())
            idx_s = idx[:k]

            ref_s  = ref[idx_s]
            cur_s  = cur[idx_s]
            diff_s = cur_s - ref_s

            msg = (
                f"{mod_name}.mat: unchanged(nonzero)={n_unchanged}/{total} "
                f"({frac_unchanged:.6g}), allowed_frac={allow_unchanged_frac:.6g}\n"
                f"  dtype={cur.dtype}, device={cur.device}, nnz={cur.numel()}\n"
                f"  Showing {k} unchanged indices (out of {n_unchanged}): {idx_s.tolist()}\n"
                f"  ref:  {ref_s.tolist()}\n"
                f"  cur:  {cur_s.tolist()}\n"
                f"  diff: {diff_s.tolist()}\n"
            )
            raise AssertionError(msg)


class MVMConv(nn.Module):
    def __init__(self, mat, meta):
        super().__init__()
        self.mat = mat
        self.meta = meta
        for _k, _v in meta.items():
            setattr(self, _k, _v)

        self.csv_enabled = False
        self.code_idx_mat = None
        self.v_grid, self.R_codes, self.R_left, self.R_slope = None, None, None, None
        self.proj_fn = None
        self.R = None

        self.mismatch_mat = None
        self.pulse_noisy_values = None
        self._shared_curve_noisy_mat = None
        self.mismatch_type = "mul"
        self.mul_mismatch_mode = None

        self.nonlinear_R_curve_sharing = "shared"
        self.nonlinear_R_curve_seed = None
        self.nonlinear_R_curve_edge_chunk_size = 65536
        self.nonlinear_R_curve_assignment = None
        self.nonlinear_R_curve_group_ids = None
        self.nonlinear_R_curve_row_ids = None
        self.nonlinear_R_curve_group_count = 0
        self.nonlinear_R_curve_bank_v_grid = None
        self.nonlinear_R_curve_bank_R_left = None
        self.nonlinear_R_curve_bank_R_slope = None
        self.nonlinear_R_curve_bank_lengths = None
        self.nonlinear_R_curve_sampling = "empirical_with_replacement"
        self.nonlinear_R_curve_gaussian_v_grid = None
        self.nonlinear_R_curve_gaussian_mean = None
        self.nonlinear_R_curve_gaussian_factor = None
        self.nonlinear_R_curve_gaussian_value_scale = None
        self.nonlinear_R_curve_gaussian_quantity = None
        self.nonlinear_R_curve_gaussian_R_normalized = None
        self._gaussian_curve_cpu = None

    @torch.no_grad()
    def offload_gaussian_curves_to_cpu(self, copy_stream=None):
        """Move one static Gaussian curve tensor to CPU.

        A CUDA source returned by this method must be retained until the caller's
        copy-stream event completes.  Pinned allocation is best effort: systems
        that cannot pin the complete curve set retain the safe synchronous path.
        """
        curves = self.nonlinear_R_curve_gaussian_R_normalized
        if curves is None:
            return None
        if (self.nonlinear_R_curve_sampling != "multivariate_gaussian" or
                self.nonlinear_R_curve_sharing != "per_coupler"):
            return None
        source = curves.detach()
        asynchronous = False
        if source.device.type == "cuda" and copy_stream is not None:
            try:
                cpu_curves = torch.empty_like(
                    source, device="cpu", pin_memory=True)
            except RuntimeError:
                cpu_curves = None
            if cpu_curves is not None:
                copy_stream.wait_stream(torch.cuda.current_stream(source.device))
                with torch.cuda.stream(copy_stream):
                    cpu_curves.copy_(source, non_blocking=True)
                    source.record_stream(copy_stream)
                asynchronous = True
        if not asynchronous:
            cpu_curves = source.cpu()
        self._gaussian_curve_cpu = cpu_curves
        self.nonlinear_R_curve_gaussian_R_normalized = None
        return source if asynchronous else False

    @torch.no_grad()
    def stage_gaussian_curves(self, copy_stream=None):
        """Stage one expanded convolution's saved curves beside its CSR matrix."""
        if self._gaussian_curve_cpu is None:
            return False
        if self.nonlinear_R_curve_gaussian_R_normalized is None:
            asynchronous = (
                self.mat.device.type == "cuda" and copy_stream is not None and
                self._gaussian_curve_cpu.is_pinned())
            stream = copy_stream if asynchronous else None
            if stream is None:
                staged = self._gaussian_curve_cpu.to(
                    self.mat.device, dtype=self.mat.dtype)
            else:
                with torch.cuda.stream(stream):
                    staged = self._gaussian_curve_cpu.to(
                        self.mat.device, dtype=self.mat.dtype,
                        non_blocking=True)
                    staged.record_stream(stream)
            self.nonlinear_R_curve_gaussian_R_normalized = staged
            return asynchronous
        return False

    def release_staged_gaussian_curves(self):
        if self._gaussian_curve_cpu is not None:
            self.nonlinear_R_curve_gaussian_R_normalized = None

    def clear_gaussian_curve_storage(self):
        self.nonlinear_R_curve_gaussian_R_normalized = None
        self._gaussian_curve_cpu = None

    def set_dtc_metadata(self, dtc_block_ids, dtc_output_ids):
        if dtc_block_ids.numel() != self.mat.values().numel():
            raise ValueError("DTC block metadata must align with every CSR value.")
        if dtc_output_ids.numel() != self.mat.values().numel():
            raise ValueError("DTC output metadata must align with every CSR value.")
        self.register_buffer(
            "dtc_block_ids", dtc_block_ids.to(dtype=torch.int64), persistent=False)
        self.register_buffer(
            "dtc_output_ids", dtc_output_ids.to(dtype=torch.int64), persistent=False)

    def enable_csv(self, v_grid, R_codes, R_left, R_slope, proj_fn, R,
                   mul_mismatch_mode="scale_mismatch", curve_bank=None,
                   nonlinear_R_curve_sharing="shared",
                   nonlinear_R_curve_seed=None,
                   nonlinear_R_curve_edge_chunk_size=65536,
                   nonlinear_R_curve_assignment=None,
                   nonlinear_R_curve_sampling="empirical_with_replacement",
                   curve_gaussian=None, tc_curve_package=None, resistance_floor_ohms=None):
        self.csv_enabled = True
        from resistance_guard import resistance_floor
        self.resistance_floor_ohms = resistance_floor(resistance_floor_ohms)
        # Reconfiguration starts a new curve realization and must not retain an
        # offloaded tensor from the preceding trial/configuration.
        self.clear_gaussian_curve_storage()

        self.v_grid = v_grid
        self.R_codes = R_codes
        self.R_left = R_left
        self.R_slope = R_slope
        self.proj_fn = proj_fn
        self.R = R
        self._tc_curve_row_index = None

        if tc_curve_package is not None:
            if nonlinear_R_curve_edge_chunk_size <= 0:
                raise ValueError("TC curve chunk size must be positive.")
            self._tc_curve_package = tc_curve_package
            self.nonlinear_R_curve_sharing = "per_coupler"
            self.nonlinear_R_curve_sampling = "multivariate_gaussian"
            self.nonlinear_R_curve_seed = nonlinear_R_curve_seed
            self.nonlinear_R_curve_edge_chunk_size = int(nonlinear_R_curve_edge_chunk_size)
            self.R_codes = tc_curve_package.programmed_resistances.to(self.mat)
            self.nonlinear_R_curve_gaussian_v_grid = tc_curve_package.v_grid.to(self.mat)
            self._build_nonlinear_R_curve_groups()
            # Keep CSR connectivity/ordering, but encode magnitude only in R(V).
            self._tc_signed_mat = torch.sparse_csr_tensor(
                self.mat.crow_indices(), self.mat.col_indices(),
                self.mat.values().sign(), size=self.mat.shape,
                device=self.mat.device, dtype=self.mat.dtype)
            bank = getattr(tc_curve_package, 'empirical_bank', None)
            if bank is not None and bank.get('native_layout'):
                from tc_empirical import empirical_bank_on
                bank = empirical_bank_on(bank, self.mat.device, self.mat.dtype)
            if bank is None:
                self.sample_nonlinear_R_gaussian_curves()
            else:
                self.nonlinear_R_curve_sampling = 'empirical_with_replacement'
                self.set_nonlinear_R_curve_bank(bank)
                self.sample_nonlinear_R_curve_assignment()
            return

        self.mul_mismatch_mode = mul_mismatch_mode
        assert self.mul_mismatch_mode in {"scale_mismatch", "static_mismatch"}

        sharing = str(nonlinear_R_curve_sharing).lower()
        aliases = {
            "per_input_element": "per_input",
            "per_input_output_channel": "per_input_output",
        }
        sharing = aliases.get(sharing, sharing)
        supported = {"shared", "per_coupler", "per_input", "per_input_output"}
        if sharing not in supported:
            raise ValueError(
                "Unknown nonlinear-R curve sharing mode: {}.".format(sharing))
        self.nonlinear_R_curve_sharing = sharing
        self.nonlinear_R_curve_seed = nonlinear_R_curve_seed
        self.nonlinear_R_curve_edge_chunk_size = int(
            nonlinear_R_curve_edge_chunk_size)
        if self.nonlinear_R_curve_edge_chunk_size <= 0:
            raise ValueError(
                "nonlinear_R_curve_edge_chunk_size must be positive.")
        sampling = str(nonlinear_R_curve_sampling).lower()
        aliases = {
            "empirical": "empirical_with_replacement",
            "gaussian": "multivariate_gaussian",
        }
        sampling = aliases.get(sampling, sampling)
        supported_sampling = {
            "empirical_with_replacement", "multivariate_gaussian"}
        if sampling not in supported_sampling:
            raise ValueError(
                "Unknown nonlinear-R curve sampling mode: {}.".format(
                    sampling))
        self.nonlinear_R_curve_sampling = sampling
        if (sharing != "shared" or curve_bank is not None or
                curve_gaussian is not None):
            if sharing == "shared":
                self.nonlinear_R_curve_group_count = 1
            else:
                self._build_nonlinear_R_curve_groups()
            if sampling == "multivariate_gaussian":
                if curve_gaussian is None:
                    raise ValueError(
                        "A nonlinear-R Gaussian fit is required for "
                        "multivariate_gaussian sampling.")
                self.set_nonlinear_R_curve_gaussian(curve_gaussian)
                self.sample_nonlinear_R_gaussian_curves()
            else:
                if curve_bank is None:
                    raise ValueError(
                        "A nonlinear-R curve bank is required for {} sharing."
                        .format(sharing))
                self.set_nonlinear_R_curve_bank(curve_bank)
                if nonlinear_R_curve_assignment is None:
                    self.sample_nonlinear_R_curve_assignment()
                else:
                    self.set_nonlinear_R_curve_assignment(
                        nonlinear_R_curve_assignment)

    def set_nonlinear_R_curve_gaussian(self, curve_gaussian):
        """Install a direct full-covariance fit for static curve sampling."""
        required = {"v_grid", "mean", "factor", "value_scale", "quantity"}
        missing = required.difference(curve_gaussian)
        if missing:
            raise ValueError(
                "Curve Gaussian fit is missing {}.".format(sorted(missing)))
        device, dtype = self.mat.device, self.mat.dtype
        self.nonlinear_R_curve_gaussian_v_grid = curve_gaussian["v_grid"].to(
            device=device, dtype=dtype)
        self.nonlinear_R_curve_gaussian_mean = curve_gaussian["mean"].to(
            device=device, dtype=dtype)
        self.nonlinear_R_curve_gaussian_factor = curve_gaussian["factor"].to(
            device=device, dtype=dtype)
        self.nonlinear_R_curve_gaussian_value_scale = float(
            curve_gaussian["value_scale"])
        self.nonlinear_R_curve_gaussian_quantity = str(
            curve_gaussian["quantity"]).lower()
        n_points = self.nonlinear_R_curve_gaussian_v_grid.numel()
        if (self.nonlinear_R_curve_gaussian_v_grid.ndim != 1 or
                self.nonlinear_R_curve_gaussian_mean.shape != (n_points,) or
                self.nonlinear_R_curve_gaussian_factor.shape !=
                (n_points, n_points)):
            raise ValueError("Nonlinear-R Gaussian tensors do not align.")
        if self.nonlinear_R_curve_gaussian_quantity not in {
                "conductance", "resistance"}:
            raise ValueError("Gaussian curve quantity is invalid.")

    def sample_nonlinear_R_gaussian_curves(self):
        """Sample one independent, fixed full curve for every sharing group."""
        # A new draw invalidates any CPU copy from a previous hardware trial.
        self._gaussian_curve_cpu = None
        if getattr(self, "_tc_curve_package", None) is not None:
            package = self._tc_curve_package
            # Existing resistance-code lookup; zero codes become sampler code 0.
            codes = self._values_to_code_idx(self.mat.values()) + 1
            generator = None
            if self.nonlinear_R_curve_seed is not None:
                generator = torch.Generator(device=package.means.device).manual_seed(
                    int(self.nonlinear_R_curve_seed))
            active = codes != 0
            # Preserve physical CSR slots, but give open circuits no curve row.
            # Sampling retains the original active-edge order and RNG chunks.
            self._tc_curve_row_index = active.long().cumsum(0).sub_(1)
            self._tc_curve_row_index.masked_fill_(~active, -1)
            curves = package.sample(codes[active].to(package.means.device), generator=generator,
                                    chunk_size=self.nonlinear_R_curve_edge_chunk_size)
            # Existing interpolation multiplies by nominal_R. Normalize only
            # for that interface, not by each code's mean or nominal value.
            # sample() returns an owned tensor; reuse its storage rather than
            # retaining a second full per-edge curve array during normalization.
            curves = curves.to(self.mat)
            self.nonlinear_R_curve_gaussian_R_normalized = curves.div_(self.R)
            return self.nonlinear_R_curve_gaussian_R_normalized
        n_groups = self.nonlinear_R_curve_group_count
        n_points = self.nonlinear_R_curve_gaussian_v_grid.numel()
        generator = None
        if self.nonlinear_R_curve_seed is not None:
            generator = torch.Generator(device=self.mat.device)
            generator.manual_seed(int(self.nonlinear_R_curve_seed))
        sampled_R_normalized = torch.empty(
            (n_groups, n_points), device=self.mat.device,
            dtype=self.mat.dtype)
        chunk_size = self.nonlinear_R_curve_edge_chunk_size
        mean = self.nonlinear_R_curve_gaussian_mean
        factor_t = self.nonlinear_R_curve_gaussian_factor.t()
        value_scale = self.nonlinear_R_curve_gaussian_value_scale
        quantity = self.nonlinear_R_curve_gaussian_quantity
        with torch.no_grad():
            for start in range(0, n_groups, chunk_size):
                stop = min(start + chunk_size, n_groups)
                eps = torch.randn(
                    (stop - start, n_points), device=self.mat.device,
                    dtype=self.mat.dtype, generator=generator)
                sampled = (mean + eps @ factor_t) * value_scale
                from resistance_guard import gaussian_resistance
                sampled_R_normalized[start:stop] = gaussian_resistance(
                    sampled, quantity, value_scale,
                    getattr(self, 'resistance_floor_ohms', None)) / self.R
        self.nonlinear_R_curve_gaussian_R_normalized = sampled_R_normalized
        return self.nonlinear_R_curve_gaussian_R_normalized


    def set_nonlinear_R_curve_bank(self, curve_bank):
        """Install evaluated curves without imposing a sampling model."""
        required = {"v_grid", "R_left", "R_slope", "lengths"}
        missing = required.difference(curve_bank)
        if missing:
            raise ValueError(
                "Curve bank is missing {}.".format(sorted(missing)))
        self.nonlinear_R_curve_bank_v_grid = curve_bank["v_grid"].to(
            device=self.mat.device, dtype=self.mat.dtype)
        self.nonlinear_R_curve_bank_R_left = curve_bank["R_left"].to(
            device=self.mat.device, dtype=self.mat.dtype)
        self.nonlinear_R_curve_bank_R_slope = curve_bank["R_slope"].to(
            device=self.mat.device, dtype=self.mat.dtype)
        self.nonlinear_R_curve_bank_lengths = curve_bank["lengths"].to(
            device=self.mat.device, dtype=torch.int64)
        if self.nonlinear_R_curve_bank_v_grid.ndim != 2:
            raise ValueError("Nonlinear-R curve grids must be two-dimensional.")
        n_curves = self.nonlinear_R_curve_bank_v_grid.shape[0]
        if n_curves <= 0:
            raise ValueError("The nonlinear-R curve bank is empty.")
        expected_intervals = self.nonlinear_R_curve_bank_v_grid.shape[1] - 1
        if (self.nonlinear_R_curve_bank_R_left.shape !=
                (n_curves, expected_intervals) or
                self.nonlinear_R_curve_bank_R_slope.shape !=
                (n_curves, expected_intervals) or
                self.nonlinear_R_curve_bank_lengths.numel() != n_curves):
            raise ValueError("Nonlinear-R curve-bank tensors do not align.")
        if bool((self.nonlinear_R_curve_bank_lengths < 2).any()) or bool(
                (self.nonlinear_R_curve_bank_lengths >
                 self.nonlinear_R_curve_bank_v_grid.shape[1]).any()):
            raise ValueError("Nonlinear-R curve lengths are invalid.")

    def _build_nonlinear_R_curve_groups(self):
        nnz = self.mat.values().numel()
        sharing = self.nonlinear_R_curve_sharing
        if sharing == "per_input":
            self.nonlinear_R_curve_group_ids = None
            self.nonlinear_R_curve_row_ids = None
            self.nonlinear_R_curve_group_count = int(self.mat.shape[1])
            return

        crow = self.mat.crow_indices()
        row_ids = torch.arange(
            self.mat.shape[0], device=crow.device,
            dtype=torch.int64).repeat_interleave(crow[1:] - crow[:-1])
        self.nonlinear_R_curve_row_ids = row_ids
        if sharing == "per_coupler":
            group_ids = None
            group_count = nnz
        elif sharing == "per_input_output":
            cols = self.mat.col_indices()
            spatial_rows = self.mat.shape[0] // int(self.meta["out_chan"])
            output_channel = torch.div(
                row_ids, spatial_rows, rounding_mode="floor")
            raw_group_ids = output_channel * self.mat.shape[1] + cols
            _, group_ids = torch.unique(
                raw_group_ids, sorted=True, return_inverse=True)
            group_count = int(group_ids.max().item()) + 1 if nnz else 0
        else:
            raise RuntimeError(
                "Curve groups are only built for non-shared modes.")
        self.nonlinear_R_curve_group_ids = group_ids
        self.nonlinear_R_curve_group_count = int(group_count)

    def set_nonlinear_R_curve_assignment(self, curve_indices):
        """Set externally sampled group-to-curve indices for this hardware."""
        indices = torch.as_tensor(
            curve_indices, device=self.mat.device, dtype=torch.int64).reshape(-1)
        if indices.numel() != self.nonlinear_R_curve_group_count:
            raise ValueError(
                "Expected {} nonlinear-R curve assignments, received {}."
                .format(self.nonlinear_R_curve_group_count, indices.numel()))
        n_curves = self.nonlinear_R_curve_bank_v_grid.shape[0]
        if indices.numel() and (indices.min() < 0 or indices.max() >= n_curves):
            raise ValueError("Nonlinear-R curve assignment is out of range.")
        self.nonlinear_R_curve_assignment = indices

    def sample_nonlinear_R_curve_assignment(self, sampler=None):
        """Sample once; callers may supply any compatible assignment sampler."""
        n_groups = self.nonlinear_R_curve_group_count
        n_curves = self.nonlinear_R_curve_bank_v_grid.shape[0]
        generator = None
        if self.nonlinear_R_curve_seed is not None:
            generator = torch.Generator(device=self.mat.device)
            generator.manual_seed(int(self.nonlinear_R_curve_seed))
        if sampler is None:
            bank = getattr(getattr(self, '_tc_curve_package', None), 'empirical_bank', None)
            if bank is None:
                indices = torch.randint(
                    n_curves, (n_groups,), device=self.mat.device, generator=generator)
            else:
                codes = self._values_to_code_idx(self.mat.values())
                active = self.mat.values() != 0
                count = bank['draws_per_code']
                indices = torch.zeros(n_groups, dtype=torch.long, device=self.mat.device)
                indices[active] = codes[active] * count + torch.randint(
                    count, (int(active.sum()),), device=self.mat.device, generator=generator)
        else:
            indices = sampler(
                n_groups=n_groups, n_curves=n_curves,
                device=self.mat.device, generator=generator)
        self.set_nonlinear_R_curve_assignment(indices)
        return self.nonlinear_R_curve_assignment

    def _values_to_code_idx(self, values):
        # The input values is the weight matrix values.
        # This function converts that to the column index in self.R_table.
        w_abs = values.abs()
        zero_mask = w_abs <= 0
        w_abs = w_abs.clamp(min=1e-12)

        # R_ij = R / W_ij
        # W must be quantized before such that R_ij can correspond to one column in the R_table
        R_hat = self.R / w_abs
        code_idx = (R_hat[:, None] - self.R_codes[None, :]).abs().argmin(dim=1)
        code_idx[zero_mask] = -1
        return code_idx

    def _build_code_idx_mat(self, val_sign_and_noise=None):
        # Returns a list of tuples
        # The first element of the tuple is code idx
        # The second element of the tuple is a sparse matrix storing:
        #   no mismatch: sign(weight)
        #   mul mismatch: sign(weight) * (1 + eps)
        # When combining the non-linearity with multiplicative mismatch,
        # if mul_mismatch_mode = "scale_mismatch", the noisy weight is
        # w_noisy = w * (1 + eps). We played a math trick and put the (1 + eps)
        # part along with the sign. So the original weights are left untouched.
        # The mismatch is applied after we get the interpolated weights.
        mat_coo = self.mat.to_sparse_coo().coalesce()
        idx = mat_coo.indices()
        vals = mat_coo.values()

        code_idx_vals = self._values_to_code_idx(vals)  # (nnz,); Get the column index in the R_table.
        sign_vals = vals.sign() if val_sign_and_noise is None else val_sign_and_noise

        mats = []
        uniq = torch.unique(code_idx_vals)
        for j in uniq.tolist():
            if j < 0:
                continue
            sel = (code_idx_vals == j)
            if sel.any():
                idx_j = idx[:, sel]
                val_j = sign_vals[sel].to(vals.dtype)
                mat_j = torch.sparse_coo_tensor(
                    idx_j, val_j,
                    size=self.mat.shape,
                    device=self.mat.device,
                    dtype=self.mat.dtype
                ).coalesce().to_sparse_csr()
                mats.append((int(j), mat_j))
        return mats

    # Three helper functions to support different mismatch levels for
    # different quantization levels
    def _get_quant_magnitude_levels(self, values, q_hi, weight_scale):
        # Maps the weight values to quantization levels.
        k = torch.arange(q_hi + 1, device=values.device, dtype=values.dtype)

        if weight_scale == 1.0:
            levels = k / q_hi
        else:
            first = weight_scale / q_hi
            delta = (1.0 - first) / (q_hi - 1)

            levels = torch.zeros_like(k)
            mask = k > 0
            levels[mask] = first + (k[mask] - 1.0) * delta

        return levels

    def _values_to_level_idx(self, values, q_hi, weight_scale):
        # Get level idx.
        levels = self._get_quant_magnitude_levels(values, q_hi, weight_scale)
        v_abs = values.abs().reshape(-1, 1)
        dist = (v_abs - levels.reshape(1, -1)).abs()
        level_idx = dist.argmin(dim=1).to(torch.long)
        return level_idx.reshape_as(values)

    def _get_sparse_sigma_tensor(self, values, noise_level, q_hi, weight_scale):
        # Get different mismatch levels for each element in the values,
        # depending on the quantization level of each element.
        if not isinstance(noise_level, dict):
            return noise_level

        level_idx = self._values_to_level_idx(values, q_hi, weight_scale)

        # Same as ODEBlockPC: missing keys default to max sigma.
        sigma_lut = torch.full(
            (q_hi + 1,),
            max(noise_level.values()),
            device=values.device,
            dtype=values.dtype
        )
        for _k, _sigma in noise_level.items():
            sigma_lut[_k] = _sigma

        sigma = sigma_lut[level_idx]
        return sigma

    @torch.no_grad()
    def add_noise(self, noise_level, mismatch_type="mul", q_hi=None, weight_scale=1.0):
        if noise_level is None:
            return
        if not isinstance(noise_level, dict) and noise_level <= 0:
            return

        if getattr(self, "_tc_curve_package", None) is not None:
            raise ValueError("TC sampled curves replace separate scalar weight mismatch.")

        self.mismatch_type = mismatch_type

        if q_hi is None and isinstance(noise_level, dict):
            raise ValueError("q_hi is required when noise_level is a dict.")

        if not self.csv_enabled:
            # Now if not using nonlinear_R, we add mismatch here. Copying the same
            # logic in ODEBlockPC.
            v_ = self.mat.values()
            sigma_ = self._get_sparse_sigma_tensor(v_, noise_level, q_hi, weight_scale)

            if mismatch_type == "mul":
                noise_ = torch.randn_like(v_, device=v_.device, requires_grad=False) * sigma_
                v_.mul_(1 + noise_)
            else:
                max_abs = v_.abs().max()
                noise_ = torch.randn_like(v_, device=v_.device, requires_grad=False) * (sigma_ * max_abs)
                v_.add_(noise_)
            return

        mat_coo = self.mat.to_sparse_coo().coalesce()
        idx = mat_coo.indices()
        vals = mat_coo.values()

        sigma_ = self._get_sparse_sigma_tensor(vals, noise_level, q_hi, weight_scale)
        self._shared_curve_noisy_mat = None

        if mismatch_type == "mul":
            noise_ = torch.randn_like(vals, device=vals.device, requires_grad=False) * sigma_
            self.pulse_noisy_values = vals * (1 + noise_)

            # In this case we sample a fixed val_sign_and_noise, the actual mismatch scales
            # with the input dependent resistance value.
            if self.mul_mismatch_mode == "scale_mismatch":
                val_sign_and_noise = vals.sign() * (1 + noise_)
                self.code_idx_mat = self._build_code_idx_mat(
                    val_sign_and_noise=val_sign_and_noise
                )
                self._shared_curve_noisy_mat = torch.sparse_coo_tensor(
                    idx, self.pulse_noisy_values, size=self.mat.shape,
                    device=self.mat.device, dtype=self.mat.dtype
                ).coalesce().to_sparse_csr()
                self.mismatch_mat = None

            # In this case, we keep a fixed mismatch.
            elif self.mul_mismatch_mode == "static_mismatch":
                # Static conductance mismatch based on the selected CSV column name.
                # clean self.mat decides the nominal programmed resistance column.
                # mismatch is a fixed extra conductance/weight term and does NOT depend on input voltage.

                self.code_idx_mat = self._build_code_idx_mat()

                clean_code_idx = self._values_to_code_idx(vals)
                valid_mask = clean_code_idx >= 0

                mismatch_vals = torch.zeros_like(vals)

                # calculate R_ij, non-distorted by non-linearity
                clean_R_code = self.R_codes[clean_code_idx[valid_mask]]
                # Compensate the 1/self.R in the wrapper's transform method.
                clean_W_code_abs = self.R / clean_R_code

                # Multiplicative conductance mismatch:
                # real_mismatch = G_ij * sigma * N(0,1) = 1 / R_ij * sigma * N(0,1)
                # The wrapper will divide the result by R, thus we calculate
                # mismatch = R * real_mismatch in this function.
                mismatch_vals[valid_mask] = vals.sign()[valid_mask] * clean_W_code_abs * noise_[valid_mask]

                self.mismatch_mat = torch.sparse_coo_tensor(
                    idx,
                    mismatch_vals,
                    size=self.mat.shape,
                    device=self.mat.device,
                    dtype=self.mat.dtype
                ).coalesce().to_sparse_csr()
            else:
                raise ValueError("Unknown mismatch mode.")

        else:
            max_abs = vals.abs().max()
            noise_ = torch.randn_like(vals, device=vals.device, requires_grad=False) * (sigma_ * max_abs)
            self.pulse_noisy_values = vals + noise_

            # Keep nonlinear-R nominal path unchanged.
            self.code_idx_mat = self._build_code_idx_mat()

            # Additive mismatch path: out += delta_w @ x
            # For additive mismatch, we store it in an extra class attributes.
            self.mismatch_mat = torch.sparse_coo_tensor(
                idx,
                noise_,
                size=self.mat.shape,
                device=self.mat.device,
                dtype=self.mat.dtype
            ).coalesce().to_sparse_csr()

    def _get_R_eff(self, v, code_idx):
        return interpolate_R_eff(
            v, self.v_grid, self.R_codes, self.R_left, self.R_slope,
            code_idx, proj_fn=getattr(self, "proj_fn", None))

    def _get_gaussian_curve_R_eff(self, v, group_index, nominal_R):
        """Evaluate fixed Gaussian-sampled curves on their shared voltage grid."""
        if self.proj_fn is not None:
            v = self.proj_fn(v)
        group_index = torch.as_tensor(
            group_index, device=v.device, dtype=torch.int64).reshape(-1)
        if v.ndim != 2 or group_index.numel() != v.shape[0]:
            raise ValueError(
                "Curve groups must provide one sampled curve per voltage row.")

        grid = self.nonlinear_R_curve_gaussian_v_grid
        query = v.clamp(min=grid[0], max=grid[-1])
        interval = torch.searchsorted(
            grid.contiguous(), query.contiguous(), right=False) - 1
        interval.clamp_(min=0, max=grid.numel() - 2)
        row_index = getattr(self, '_tc_curve_row_index', None)
        if row_index is not None:
            group_index = row_index[group_index]
        curves = self.nonlinear_R_curve_gaussian_R_normalized[group_index]
        left = curves.gather(1, interval)
        right = curves.gather(1, interval + 1)
        left_v = grid[interval]
        right_v = grid[interval + 1]
        fraction = (query - left_v) / (right_v - left_v)
        result = nominal_R * (left + fraction * (right - left))
        from resistance_guard import guard_resistance
        floor = getattr(self, 'resistance_floor_ohms', None)
        return guard_resistance(result, floor) if floor is not None else result


    def _get_curve_bank_R_eff(self, v, curve_index):
        """Evaluate one selected piecewise-linear R(V) curve per source row."""
        if (getattr(self, '_toggle_pulse_edges', False)
                and getattr(self, '_toggle_fused_lookup', True)):
            from toggle_edge_inference import empirical_resistance
            fused = empirical_resistance(self, v, curve_index)
            if fused is not None:
                return fused
        if self.proj_fn is not None:
            v = self.proj_fn(v)
        curve_index = torch.as_tensor(
            curve_index, device=v.device, dtype=torch.int64).reshape(-1)
        if v.ndim != 2 or curve_index.numel() != v.shape[0]:
            raise ValueError(
                "Curve indices must provide one curve for each voltage row.")

        grid = self.nonlinear_R_curve_bank_v_grid[curve_index]
        lengths = self.nonlinear_R_curve_bank_lengths[curve_index]
        last_grid = grid.gather(1, (lengths - 1)[:, None])
        query = torch.maximum(v, grid[:, :1])
        query = torch.minimum(query, last_grid)
        interval = torch.searchsorted(
            grid.contiguous(), query.contiguous(), right=False) - 1
        interval.clamp_(min=0)
        interval = torch.minimum(interval, (lengths - 2)[:, None])
        left_v = grid.gather(1, interval)
        left_R = self.nonlinear_R_curve_bank_R_left[
            curve_index].gather(1, interval)
        slope = self.nonlinear_R_curve_bank_R_slope[
            curve_index].gather(1, interval)
        return left_R + slope * (query - left_v)

    def _forward_pulse_per_input(self, x_flat, pulse_weight, nominal_R):
        if self.nonlinear_R_curve_sampling == "multivariate_gaussian":
            group = torch.arange(
                x_flat.shape[0], device=x_flat.device, dtype=torch.int64)
            R_eff = self._get_gaussian_curve_R_eff(
                x_flat, group, nominal_R)
        else:
            curve_index = self.nonlinear_R_curve_assignment
            R_eff = self._get_curve_bank_R_eff(x_flat, curve_index)
        return torch.sparse.mm(
            pulse_weight, x_flat * nominal_R / R_eff)

    def _forward_pulse_per_edge(self, x_flat, pulse_weight, nominal_R):
        package = getattr(self, '_tc_curve_package', None)
        if (getattr(self, '_toggle_pulse_edges', False)
                or (package is not None and package.empirical_bank is not None)):
            from toggle_edge_inference import empirical_edge_forward
            fused = empirical_edge_forward(self, x_flat, pulse_weight, nominal_R)
            if fused is not None:
                return fused
        if self.nonlinear_R_curve_sampling == 'multivariate_gaussian':
            from tc_edge_inference import gaussian_edge_forward
            fused = gaussian_edge_forward(self, x_flat, pulse_weight, nominal_R)
            if fused is not None:
                return fused
        if pulse_weight.layout != torch.sparse_csr:
            raise TypeError(
                "Per-edge nonlinear-R pulse evaluation requires a CSR matrix.")
        pulse_values = pulse_weight.values()
        if pulse_values.numel() != self.mat.values().numel():
            raise ValueError(
                "Pulse values must align with the expanded physical couplers.")

        active_edges = torch.nonzero(
            pulse_values != 0, as_tuple=False).reshape(-1)
        out = x_flat.new_zeros((self.mat.shape[0], x_flat.shape[1]))
        measure_power = getattr(self, "_tc_measure_coupler_energy", False)
        total_power = x_flat.new_zeros(x_flat.shape[1]) if measure_power else None
        if measure_power:
            self._tc_last_coupler_power = None
        chunk_size = self.nonlinear_R_curve_edge_chunk_size
        for start in range(0, active_edges.numel(), chunk_size):
            edge = active_edges[start:start + chunk_size]
            cols = self.mat.col_indices()[edge]
            rows = self.nonlinear_R_curve_row_ids[edge]
            if self.nonlinear_R_curve_sharing == "per_coupler":
                group = edge
            else:
                group = self.nonlinear_R_curve_group_ids[edge]
            source = x_flat[cols]
            if self.nonlinear_R_curve_sampling == "multivariate_gaussian":
                R_eff = self._get_gaussian_curve_R_eff(
                    source, group, nominal_R)
            else:
                curve = self.nonlinear_R_curve_assignment[group]
                R_eff = self._get_curve_bank_R_eff(source, curve)
            contribution = (
                pulse_values[edge, None] * source * nominal_R / R_eff)
            out.index_add_(0, rows, contribution)
            if measure_power:
                total_power.add_((source.square() / R_eff).sum(dim=0))
        if measure_power:
            self._tc_last_coupler_power = total_power
        return out

    def forward_pulse(self, x, pulse_weight, nominal_R=None):
        """Apply an externally generated pulse matrix with configured R(V) sharing."""
        batch_size, _, input_h, input_w = x.shape
        output_h = (input_h + 2 * self.meta["padding"] - self.meta["ker_h"]) // self.meta["stride"] + 1
        output_w = (input_w + 2 * self.meta["padding"] - self.meta["ker_w"]) // self.meta["stride"] + 1
        x_flat = x.reshape(batch_size, -1).t()

        if self.csv_enabled:
            nominal_R = self.R if nominal_R is None else nominal_R
            if self.nonlinear_R_curve_sharing == "shared":
                # One sampled curve is shared by this expanded convolution only.
                # Validator gives every FF/FB module a distinct sampling seed.
                if self.nonlinear_R_curve_gaussian_R_normalized is not None:
                    group = torch.zeros(
                        x_flat.shape[0], device=x_flat.device,
                        dtype=torch.int64)
                    R_eff = self._get_gaussian_curve_R_eff(
                        x_flat, group, nominal_R)
                elif self.nonlinear_R_curve_bank_v_grid is not None:
                    curve = self.nonlinear_R_curve_assignment[0].expand(
                        x_flat.shape[0])
                    R_eff = self._get_curve_bank_R_eff(x_flat, curve)
                else:
                    nominal_idx = (self.R_codes - nominal_R).abs().argmin()
                    R_eff = self._get_R_eff(x_flat, nominal_idx)
                out = torch.sparse.mm(
                    pulse_weight, x_flat * nominal_R / R_eff)
            elif self.nonlinear_R_curve_sharing == "per_input":
                out = self._forward_pulse_per_input(
                    x_flat, pulse_weight, nominal_R)
            else:
                out = self._forward_pulse_per_edge(
                    x_flat, pulse_weight, nominal_R)
        else:
            out = torch.sparse.mm(pulse_weight, x_flat)
        return out.t().reshape(
            batch_size, self.meta["out_chan"], output_h, output_w)

    def forward(self, x):
        batch_size, input_channels, input_h, input_w = x.shape
        x = x.view(batch_size, -1).t()
        output_h = (input_h + 2 * self.meta["padding"] - self.meta["ker_h"]) // self.meta["stride"] + 1
        output_w = (input_w + 2 * self.meta["padding"] - self.meta["ker_w"]) // self.meta["stride"] + 1

        if not self.csv_enabled:
            return torch.sparse.mm(self.mat, x).t().view(batch_size, self.meta["out_chan"], output_h, output_w)

        if getattr(self, "_tc_curve_package", None) is not None:
            out = self._forward_pulse_per_edge(x, self._tc_signed_mat, self.R)
            return out.t().reshape(batch_size, self.meta["out_chan"], output_h, output_w)

        if self.nonlinear_R_curve_sharing == "shared":
            if self.nonlinear_R_curve_gaussian_R_normalized is not None:
                group = torch.zeros(
                    x.shape[0], device=x.device, dtype=torch.int64)
                R_eff = self._get_gaussian_curve_R_eff(x, group, self.R)
            elif self.nonlinear_R_curve_bank_v_grid is not None:
                curve = self.nonlinear_R_curve_assignment[0].expand(x.shape[0])
                R_eff = self._get_curve_bank_R_eff(x, curve)
            else:
                R_eff = None
            if R_eff is not None:
                active_mat = (
                    self._shared_curve_noisy_mat
                    if self._shared_curve_noisy_mat is not None else self.mat)
                out = torch.sparse.mm(active_mat, x * self.R / R_eff)
                if self.mismatch_mat is not None:
                    out = out + torch.sparse.mm(self.mismatch_mat, x)
                return out.t().view(
                    batch_size, self.meta["out_chan"], output_h, output_w)

        if self.code_idx_mat is None:
            self.code_idx_mat = self._build_code_idx_mat()
        out = None
        # If with scaled multiplicative mismatch, it is already in self.code_idx_mat and mat_j.
        for (j, mat_j) in self.code_idx_mat:
            R_eff_j = self._get_R_eff(x, j)
            x_j = x / R_eff_j
            y_j = torch.sparse.mm(mat_j, x_j)
            out = y_j if out is None else out + y_j

        if out is None:
            out = torch.sparse.mm(self.mat, x)
            return out.t().view(batch_size, self.meta["out_chan"], output_h, output_w)

        ################################################################################
        # This is to compensate the self.R in the transform method of ODEWrapper1State
        # so that we are using R_eff instead of R in the ODE.
        ################################################################################
        out = out * self.R

        # Add additive mismatch or static multiplicative mismatch part.
        if self.mismatch_mat is not None:
            out = out + torch.sparse.mm(self.mismatch_mat, x)

        return out.t().view(batch_size, self.meta["out_chan"], output_h, output_w)

    @property
    def weight(self):
        return self.mat

    def inp_param_sum(self, x):
        _, input_channels, input_h, input_w = x.shape
        output_h = (input_h + 2 * self.meta["padding"] - self.meta["ker_h"]) // self.meta["stride"] + 1
        output_w = (input_w + 2 * self.meta["padding"] - self.meta["ker_w"]) // self.meta["stride"] + 1
        inp_summed = torch.sparse.sum(self.mat.abs().to_sparse_coo(), dim=1).to_dense()
        out_chan = self.meta["out_chan"]
        # inp_summed = inp_summed.view(out_chan, output_h, output_w).sum(dim=1)
        return inp_summed.sqrt().view(1, out_chan, output_h, output_w)


class ExpandedGaussianCurveStager:
    """Own static expanded Gaussian curves outside GPU computation windows.

    Initialization permits at most two complete owners' curve tensors on the
    GPU.  Runtime first uses a safe one-owner pass, then enables cyclic
    two-owner prefetch only when pinned memory and conservative GPU headroom
    are both available.
    """

    _PREFETCH_MEMORY_FRACTION = 0.90

    def __init__(self, model, owners, device):
        self.model = model
        self.owners = list(dict.fromkeys(owners))
        self.device = torch.device(device)
        self.initializing = True
        self.closed = False
        self._in_forward = False
        self._forward_failed = False
        self._completed_forwards = 0
        self._init_order = []
        self._init_seen = set()
        self._init_pending = deque()
        self._active_owners = []
        self._active_index = {}
        self._runtime_seen = []
        self._ready_events = {}
        self._double_buffer = False
        self._peak_before_first_forward = None
        self._first_forward_peak = None
        self._async_capable = self.device.type == "cuda" and torch.cuda.is_available()
        self.copy_stream = (
            torch.cuda.Stream(device=self.device) if self._async_capable else None)
        self.handles = [
            self.model.register_forward_pre_hook(self._model_pre_hook),
            self.model.register_forward_hook(
                self._model_post_hook, always_call=True),
        ]
        for owner in self.owners:
            self.handles.append(owner.register_forward_pre_hook(
                self._owner_pre_hook))
            self.handles.append(owner.register_forward_hook(
                self._owner_post_hook, always_call=True))

    @staticmethod
    def _owner_modules(owner):
        modules, seen = [], set()
        for module in owner.modules():
            if isinstance(module, MVMConv) and id(module) not in seen:
                modules.append(module)
                seen.add(id(module))
        # AnalogLinear intentionally keeps its runtime MVM unregistered so it
        # cannot duplicate trainable parameters or checkpoint keys.
        private = getattr(owner, "_expanded_module", None)
        if isinstance(private, MVMConv) and id(private) not in seen:
            modules.append(private)
        return modules

    @staticmethod
    def _eligible(module):
        return (
            module.nonlinear_R_curve_sampling == "multivariate_gaussian" and
            module.nonlinear_R_curve_sharing == "per_coupler" and
            (module.nonlinear_R_curve_gaussian_R_normalized is not None or
             module._gaussian_curve_cpu is not None))

    def _eligible_modules(self, owner):
        return [module for module in self._owner_modules(owner)
                if self._eligible(module)]

    def _model_pre_hook(self, _model, _inputs):
        if self.initializing or self.closed:
            return
        if self._in_forward:
            raise RuntimeError(
                "Expanded Gaussian curve offload does not support reentrant "
                "or concurrent model forwards.")
        self._in_forward = True
        self._forward_failed = False
        self._runtime_seen = []
        if self._async_capable and self._completed_forwards == 0:
            # The process-wide peak may include expansion or an unrelated prior
            # workload. Measure only this synchronous safety forward when
            # deciding whether a second curve owner fits.
            self._peak_before_first_forward = torch.cuda.max_memory_allocated(
                self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def _model_post_hook(self, _model, _inputs, output):
        if self.initializing or self.closed:
            return
        try:
            if output is None:
                self._forward_failed = True
            if (not self._forward_failed and
                    self._runtime_seen != self._active_owners):
                self._release_all_runtime_curves()
                raise RuntimeError(
                    "Expanded Gaussian curve owners executed in an unexpected "
                    "order; asynchronous staging was disabled.")
            if self._forward_failed:
                self._release_all_runtime_curves()
                return
            self._completed_forwards += 1
            if self._completed_forwards == 1:
                self._double_buffer = self._prefetch_is_safe()
                if self._double_buffer:
                    for owner in self._active_owners[:2]:
                        if not self._stage_owner(owner, asynchronous=True):
                            self._disable_prefetch()
                            break
        finally:
            self._in_forward = False

    def _owner_pre_hook(self, owner, _inputs):
        if self.closed:
            return
        if self.initializing:
            owner_id = id(owner)
            if owner_id in self._init_seen:
                raise RuntimeError(
                    "Expanded Gaussian initialization requires each curve "
                    "owner to execute once during shape discovery.")
            self._init_seen.add(owner_id)
            self._init_order.append(owner)
            self._reap_initialization(wait=False)
            while len(self._init_pending) >= 2:
                self._reap_initialization(wait=True, count=1)
            return
        if owner not in self._active_index:
            return
        expected_index = len(self._runtime_seen)
        if (expected_index >= len(self._active_owners) or
                self._active_owners[expected_index] is not owner):
            self._forward_failed = True
            raise RuntimeError(
                "Expanded Gaussian curve owners executed in an unexpected order.")
        self._runtime_seen.append(owner)
        if owner not in self._ready_events and not self._owner_is_staged(owner):
            if not self._stage_owner(owner, asynchronous=False):
                self._forward_failed = True
                raise RuntimeError(
                    "Expanded Gaussian curves could not be staged for an active owner.")
        self._wait_until_ready(owner)

    def _owner_post_hook(self, owner, _inputs, output):
        if self.closed:
            return
        if self.initializing:
            self._begin_initialization_offload(owner)
            return
        if owner not in self._active_index:
            return
        if output is None:
            self._forward_failed = True
        self._release_owner(owner)
        if self._double_buffer and not self._forward_failed:
            index = self._active_index[owner]
            target = self._active_owners[(index + 2) % len(self._active_owners)]
            if not self._owner_is_staged(target):
                if not self._stage_owner(target, asynchronous=True):
                    self._disable_prefetch()

    def _begin_initialization_offload(self, owner):
        sources = []
        for module in self._eligible_modules(owner):
            source = module.offload_gaussian_curves_to_cpu(self.copy_stream)
            if torch.is_tensor(source):
                sources.append(source)
        if sources:
            event = torch.cuda.Event()
            event.record(self.copy_stream)
            self._init_pending.append((event, sources))

    def _reap_initialization(self, wait, count=None):
        retired = 0
        while self._init_pending and (count is None or retired < count):
            event, sources = self._init_pending[0]
            if wait:
                event.synchronize()
            elif not event.query():
                break
            self._init_pending.popleft()
            sources.clear()
            retired += 1

    def finish_initialization(self):
        if not self.initializing:
            return
        self._reap_initialization(wait=True)
        self._active_owners = [
            owner for owner in self._init_order
            if any(module._gaussian_curve_cpu is not None
                   for module in self._owner_modules(owner))]
        if not self._active_owners:
            raise ValueError(
                "Expanded Gaussian curve CPU offload found no static "
                "per-coupler Gaussian curve tensors.")
        self._active_index = {
            owner: index for index, owner in enumerate(self._active_owners)}
        self.initializing = False
        cpu_bytes = sum(self._owner_curve_bytes(owner)
                        for owner in self._active_owners)
        pinned_bytes = sum(
            module._gaussian_curve_cpu.numel() *
            module._gaussian_curve_cpu.element_size()
            for owner in self._active_owners
            for module in self._eligible_modules(owner)
            if module._gaussian_curve_cpu.is_pinned())
        self._async_capable = (
            self._async_capable and pinned_bytes == cpu_bytes)
        logging.warning(
            "Expanded Gaussian curve CPU offload enabled: %.3f GiB on CPU "
            "(%.3f GiB pinned); initialization retained at most two owners.",
            cpu_bytes / (1024 ** 3), pinned_bytes / (1024 ** 3))

    def _owner_curve_bytes(self, owner):
        return sum(
            module._gaussian_curve_cpu.numel() *
            module._gaussian_curve_cpu.element_size()
            for module in self._eligible_modules(owner)
            if module._gaussian_curve_cpu is not None)

    def _owner_is_staged(self, owner):
        modules = self._eligible_modules(owner)
        return bool(modules) and all(
            module.nonlinear_R_curve_gaussian_R_normalized is not None
            for module in modules)

    def _stage_owner(self, owner, asynchronous):
        modules = self._eligible_modules(owner)
        if not modules:
            return False
        if self._owner_is_staged(owner):
            return True
        stream = self.copy_stream if asynchronous and self._async_capable else None
        try:
            copied_async = False
            for module in modules:
                copied_async = module.stage_gaussian_curves(stream) or copied_async
            if copied_async:
                event = torch.cuda.Event()
                event.record(stream)
                self._ready_events[owner] = event
            else:
                self._ready_events.pop(owner, None)
            return self._owner_is_staged(owner)
        except torch.cuda.OutOfMemoryError:
            self._release_owner(owner)
            logging.warning(
                "Two-owner curve prefetch did not fit; using synchronous "
                "one-owner staging.")
            return False

    def _wait_until_ready(self, owner):
        event = self._ready_events.pop(owner, None)
        current = None
        if event is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(event)
        if self.device.type == "cuda":
            current = current or torch.cuda.current_stream(self.device)
            for module in self._eligible_modules(owner):
                curves = module.nonlinear_R_curve_gaussian_R_normalized
                if curves is not None:
                    curves.record_stream(current)

    def _release_owner(self, owner):
        self._ready_events.pop(owner, None)
        if self.device.type == "cuda":
            current = torch.cuda.current_stream(self.device)
        else:
            current = None
        for module in self._eligible_modules(owner):
            curves = module.nonlinear_R_curve_gaussian_R_normalized
            if curves is not None and current is not None:
                curves.record_stream(current)
            module.release_staged_gaussian_curves()

    def _release_all_runtime_curves(self):
        for owner in self._active_owners:
            self._release_owner(owner)

    def _prefetch_is_safe(self):
        if not self._async_capable or len(self._active_owners) < 2:
            logging.warning(
                "Expanded Gaussian asynchronous prefetch unavailable; "
                "using synchronous one-owner staging.")
            return False
        properties = torch.cuda.get_device_properties(self.device)
        peak = torch.cuda.max_memory_allocated(self.device)
        self._first_forward_peak = peak
        largest_next = max(self._owner_curve_bytes(owner)
                           for owner in self._active_owners)
        safe = peak + largest_next <= (
            self._PREFETCH_MEMORY_FRACTION * properties.total_memory)
        logging.warning(
            "Expanded Gaussian prefetch check: observed peak %.3f GiB + "
            "largest next owner %.3f GiB %s %.0f%% of %.3f GiB; %s.",
            peak / (1024 ** 3), largest_next / (1024 ** 3),
            "<=" if safe else ">",
            100 * self._PREFETCH_MEMORY_FRACTION,
            properties.total_memory / (1024 ** 3),
            "enabling two-owner prefetch" if safe else
            "using synchronous one-owner staging")
        if self._peak_before_first_forward is not None:
            logging.warning(
                "Expanded Gaussian prefetch ignored the earlier process peak "
                "of %.3f GiB.",
                self._peak_before_first_forward / (1024 ** 3))
        return safe

    def _disable_prefetch(self):
        self._double_buffer = False
        self._release_all_runtime_curves()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._reap_initialization(wait=True)
        self._release_all_runtime_curves()
        for owner in self._active_owners:
            for module in self._owner_modules(owner):
                module.clear_gaussian_curve_storage()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

class Validator(nn.Module):
    def __init__(self, model: PCNet, expanded_weight_dir, device, test_dataloader, result_path, wrapper=None,
                 record_full_traj=False, t_end_sf=1.0,
                 expanded_gaussian_curve_cpu_offload=False,
                 tc_curve_cpu_offload=None, **kwargs):
        """
        Do weight unroll_or_load in the init method. The mismatch to weight is added later on
        after unroll_or_load is finished. Make sure the model passed in to init method has
        noise_level=0.0. Otherwise, we will save the unrolled noisy weights.
        """
        super().__init__()
        # The model should contain conv layers only. All transposed conv layers should be converted to conv layers.
        # The model needs to be converted to ode blocks and wrapped with wrapper before.
        self.model = model
        self.model.eval()
        from final_linear import AnalogLinear
        if isinstance(getattr(model, 'linear', None), AnalogLinear):
            model.linear.begin_evaluation_trial()
        self.device = device
        self.dataloader = test_dataloader
        self._unroll_sample_inputs = next(iter(self.dataloader))[0][:2].to(
            self.device)
        self.expanded_weight_cache_fingerprint = (
            expanded_weight_cache_fingerprint(
                self.model, self._unroll_sample_inputs.shape[1:]))
        self.legacy_exp_w_path = os.path.join(
            expanded_weight_dir, "expanded_weights_{}.pth")
        expanded_weight_dir = os.path.join(
            expanded_weight_dir,
            "cache_{}".format(self.expanded_weight_cache_fingerprint))
        self.exp_w_path = os.path.join(
            expanded_weight_dir, "expanded_weights_{}.pth")
        os.makedirs(expanded_weight_dir, exist_ok=True)
        logging.warning(
            "Expanded-weight cache fingerprint: %s (%s)",
            self.expanded_weight_cache_fingerprint, expanded_weight_dir)
        self.wrappers = wrapper
        self.record_full_traj = record_full_traj
        self.t_end_sf = t_end_sf
        if tc_curve_cpu_offload is not None:
            if (expanded_gaussian_curve_cpu_offload and
                    not tc_curve_cpu_offload):
                raise ValueError("Conflicting expanded Gaussian offload options.")
            expanded_gaussian_curve_cpu_offload = tc_curve_cpu_offload
        self.expanded_gaussian_curve_cpu_offload = bool(
            expanded_gaussian_curve_cpu_offload)
        self._gaussian_curve_stager = None

        self.unroll_or_load()
        self.result_path = result_path

    @torch.no_grad()
    def _register_hook_for_unroll(self, layer_idx, layer):
        exp_w_path = self.exp_w_path.format(layer_idx)
        legacy_exp_w_path = self.legacy_exp_w_path.format(layer_idx)
        if os.path.exists(exp_w_path):
            stored = torch.load(exp_w_path, map_location=self.device)
            # logging.warning("Found existing expanded weights. Load directly.")
        else:
            stored = {}
            # logging.warning("Needs unrolling...")
        legacy_stored = {}
        if not stored and os.path.exists(legacy_exp_w_path):
            legacy_stored = torch.load(
                legacy_exp_w_path, map_location=self.device)

        # For an empirical shared-curve bank, sample without replacement across
        # the convolutions in this layer. Each expanded convolution then shares
        # its selected curve across all of its physical couplers.
        shared_curve_assignment = {}
        nonlinear_R_pkg = getattr(layer, "_nonlinear_R_pkg", None)
        if (nonlinear_R_pkg is not None and
                nonlinear_R_pkg.get("nonlinear_R_curve_sharing") == "shared" and
                nonlinear_R_pkg.get("curve_bank") is not None):
            conv_names = [
                name for name, module in layer.named_modules()
                if isinstance(module, nn.Conv2d)]
            n_curves = int(nonlinear_R_pkg["curve_bank"]["v_grid"].shape[0])
            generator = None
            curve_seed = nonlinear_R_pkg.get("nonlinear_R_curve_seed")
            if curve_seed is not None:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(
                    int(curve_seed) + 1009 * int(layer_idx))
            if n_curves >= len(conv_names):
                sampled = torch.randperm(
                    n_curves, generator=generator)[:len(conv_names)].tolist()
            else:
                sampled = torch.randint(
                    n_curves, (len(conv_names),),
                    generator=generator).tolist()
            shared_curve_assignment.update(zip(conv_names, sampled))

        def make_hook(parent, mod_name, m):
            hook_handlers = {}
            def pre_hook(mod, inputs):
                # Register hook to unroll the conv weights
                # If the unrolled weights are already stored, load it
                # Otherwise perform unrolling
                if mod_name in stored:
                    return
                legacy_entry = legacy_stored.get(mod_name)
                if legacy_entry is not None and cached_unrolled_weight_matches(
                        legacy_entry, mod, inputs[0].shape[1:]):
                    stored[mod_name] = legacy_entry
                    _save_expanded_weight_cache(stored, exp_w_path)
                    logging.warning(
                        "Migrated matching legacy expanded weights for "
                        "layer %s module %s into cache %s.",
                        layer_idx, mod_name,
                        self.expanded_weight_cache_fingerprint)
                    return
                _, inp_channels, inp_h, inp_w = inputs[0].shape
                stride = mod.stride[0] if isinstance(mod.stride, tuple) else mod.stride
                padding = mod.padding[0] if isinstance(mod.padding, tuple) else mod.padding
                unroll = getattr(layer, "unroll_convolution", conv2d_to_matrix_fixed_padding)
                unrolled, _, _ = unroll(
                    (inp_channels, inp_h, inp_w), mod.weight.detach(), stride=stride, padding=padding)
                k_h, k_w = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
                stored[mod_name] = {
                    "weight": unrolled,
                    "meta": {
                        "padding": padding,
                        "stride": stride,
                        "ker_h": int(k_h),
                        "ker_w": int(k_w),
                        "inp_chan": int(mod.in_channels),
                        "out_chan": int(mod.out_channels),
                    }
                }
                _save_expanded_weight_cache(stored, exp_w_path)

            def post_hook(mod, inputs, output):
                # Replace plain conv with unrolled weights
                unrolled, meta = stored[mod_name]["weight"], stored[mod_name]["meta"]
                mvm_conv = MVMConv(unrolled, meta)
                dtc_block_ids, dtc_output_ids = build_unrolled_dtc_metadata(
                    unrolled, inputs[0].shape[1:], meta)
                mvm_conv.set_dtc_metadata(dtc_block_ids, dtc_output_ids)
                mvm_conv.clean_mat_values = mvm_conv.mat.values().detach().clone()
                if hasattr(parent, "_nonlinear_R_pkg"):
                    nonlinear_R_pkg = dict(parent._nonlinear_R_pkg)
                    curve_seed = nonlinear_R_pkg.get(
                        "nonlinear_R_curve_seed")
                    if curve_seed is not None:
                        module_key = "{}:{}".format(
                            layer_idx, mod_name).encode("utf-8")
                        seed_offset = int.from_bytes(
                            hashlib.sha256(module_key).digest()[:8],
                            byteorder="little", signed=False)
                        nonlinear_R_pkg["nonlinear_R_curve_seed"] = (
                            int(curve_seed) + seed_offset) % (2 ** 63 - 1)
                    if mod_name in shared_curve_assignment:
                        nonlinear_R_pkg["nonlinear_R_curve_assignment"] = [
                            shared_curve_assignment[mod_name]]
                    mvm_conv.enable_csv(**nonlinear_R_pkg)
                    package = getattr(mvm_conv, '_tc_curve_package', None)
                    if package is not None and package.empirical_bank is not None:
                        # New children do not inherit eval mode automatically.
                        # Allow empirical fusion during shape-discovery solves too.
                        mvm_conv.train(parent.training)
                setattr(parent, mod_name, mvm_conv)
                hook_handlers["pre_hook"].remove()
                hook_handlers["post_hook"].remove()

            hook_handlers["pre_hook"] = m.register_forward_pre_hook(pre_hook)
            hook_handlers["post_hook"] = m.register_forward_hook(post_hook)

        for _name, _mod in layer.named_modules():
            if isinstance(_mod, nn.Conv2d):
                make_hook(parent=layer, mod_name=_name, m=_mod)

    def _find_unscaled_point(self, steps):
        if np.allclose(self.t_end_sf, 1.0):
            return -1
        t_end_scaled = steps[-1]
        t_end_gt = t_end_scaled / self.t_end_sf
        gt_pos = torch.argmin((steps - t_end_gt).abs()).item()
        return gt_pos

    @torch.no_grad()
    def unroll_or_load(self):
        from ode_pc import TogglePulseFFFB
        for _idx, _layer in enumerate(self.model.PcConvs):
            self._register_hook_for_unroll(_idx, _layer)

        # One forward pass to trigger the hooks and unroll the weights
        tc_layers = [layer for layer in self.model.PcConvs
                     if getattr(layer, "_tc_current_mode", False)]
        pulse_layers = [layer for layer in self.model.PcConvs
                        if isinstance(layer, TogglePulseFFFB)]
        if self.expanded_gaussian_curve_cpu_offload:
            owners = list(self.model.PcConvs)
            from final_linear import AnalogLinear
            head = getattr(self.model, "linear", None)
            if isinstance(head, AnalogLinear) and head.expanded:
                owners.append(head)
            self._gaussian_curve_stager = ExpandedGaussianCurveStager(
                self.model, owners, self.device)
        # The dense masked-convolution path uses F.conv2d, which intentionally
        # bypasses module hooks. This shape-only pass must trigger those hooks.
        for layer in tc_layers:
            layer._tc_unrolling = True
        for layer in pulse_layers:
            layer._pulse_unrolling = True
        try:
            _ = self.model(self._unroll_sample_inputs)
        finally:
            for layer in tc_layers:
                layer._tc_unrolling = False
            for layer in pulse_layers:
                del layer._pulse_unrolling
        for idx, layer in enumerate(self.model.PcConvs):
            if isinstance(layer, TogglePulseFFFB) and not layer.return_init:
                for name in ("FFconv", "FBconv"):
                    if not isinstance(getattr(layer, name), MVMConv):
                        raise RuntimeError(
                            f"Level-3 pulse expansion incomplete: layer {idx} {name}")
                    getattr(layer, name)._toggle_pulse_edges = True
        if self._gaussian_curve_stager is not None:
            self._gaussian_curve_stager.finish_initialization()
        # Expansion installs fresh MVMConv modules after the model entered eval
        # mode. Reapply eval so inference-only fused kernels remain eligible.
        self.model.eval()
        self._unroll_sample_inputs = None

        # If record full trajectory, use forward_full_steps of odeblocks.
        if self.record_full_traj:
            assert self.wrappers is not None
            for _idx, _layer in enumerate(self.model.PcConvs):
                if isinstance(_layer, TogglePulseFFFB):
                    # Observe the real PWM forward; never replace it with the
                    # inherited continuous-ODE forward_full_steps implementation.
                    _layer._record_pulse_traj = True
                    continue
                _w = self.wrappers[_idx]
                orig_forward = _layer.forward

                def forward_use_full(x, *args, _layer=_layer, w=_w, **kwargs):
                    x_traj = w.wrap_input(x)
                    traj, steps = _layer.forward_full_steps(x_traj)

                    # stash for hooks
                    # should record the exact ode traj; scale output is for accuracy purpose.
                    if isinstance(traj, (tuple, list)):
                        _layer._last_full_traj = tuple(
                            _t.contiguous().reshape(_t.shape[0], _t.shape[1], -1).detach().cpu().numpy()
                            for _t in traj
                        )
                    else:
                        _layer._last_full_traj = traj.contiguous().reshape(traj.shape[0], traj.shape[1],
                                                                     -1).detach().cpu().numpy()
                    _layer._last_full_steps = steps.detach().cpu().numpy() if torch.is_tensor(steps) else steps

                    traj = w.unwrap_output(traj)
                    traj_main = traj[0] if isinstance(traj, (tuple, list)) else traj
                    gt_pos = self._find_unscaled_point(steps)
                    y_last = traj_main[gt_pos]
                    return y_last

                _layer.forward = forward_use_full
                _layer._orig_forward = orig_forward

    def close_curve_stager(self):
        if self._gaussian_curve_stager is not None:
            self._gaussian_curve_stager.close()
            self._gaussian_curve_stager = None

    @torch.no_grad()
    def test_unroll(self):
        _total, _correct = 0, 0
        for batch_idx, (inputs, targets) in tqdm(enumerate(self.dataloader), total=len(self.dataloader), disable=False):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            with torch.no_grad():
                output_tensor = self.model(inputs)
            _, predicted = torch.max(output_tensor, 1)
            _total += targets.size(0)
            _correct += (predicted == targets).sum().item()
        # Calculate the accuracy
        _acc = 100 * _correct / _total
        logging.warning("Accuracy using unrolled weights: {}".format(_acc))

    @staticmethod
    def patch_init_y_for_capture(mod, update_init_y):
        if getattr(mod, "_init_y_wrapped_for_capture", False):
            return
        # Todo: Do we need to bind all patched functions in the wrapper
        orig_init_y = mod.init_y

        @wraps(orig_init_y)
        def patched_init_y(x, *args, **kwargs):
            # if getattr(orig_init_y, "__self__", None) is not None:
            #     bound_orig = orig_init_y
            # else:
            #     bound_orig = types.MethodType(orig_init_y, mod)
            # return update_init_y(bound_orig, x, *args, **kwargs)
            return update_init_y(orig_init_y, x, *args, **kwargs)

        mod.init_y = patched_init_y
        setattr(mod, "_init_y_wrapped_for_capture", True)

    @staticmethod
    def _get_csr_data(mat):
        mat = mat.detach().to_sparse_csr().cpu()
        return {
            "shape": tuple(mat.size()),
            "row_ptr": mat.crow_indices().numpy(),
            "col_idx": mat.col_indices().numpy(),
            "val": mat.values().numpy(),
        }

    @torch.no_grad()
    def _register_hook_for_record(self, wrappers):
        res = {}
        handlers = []
        for _idx, _layer in enumerate(self.model.PcConvs):
            # dict_keys(['R', 'q', 'kernel_0', 'kernel_1', 'kernel_2', 'kernel_3'])
            # dict_keys(['inp', 'init_res', 'out', 'init_time', 'compute_time', 'FF_mat', 'FB_mat', 'C_ff', 'C_fb'])
            cur_name = "layer_{}".format(_idx)
            res[cur_name] = {}
            res[cur_name]["init_time"] = getattr(_layer, "option_init", {}).get("t1", torch.tensor(0.0)).cpu().item()
            res[cur_name]["compute_time"] = _layer.option_aca["t1"].cpu().item()
            res[cur_name]["FF_mat"] = self._get_csr_data(_layer.FFconv.mat)
            res[cur_name]["FB_mat"] = self._get_csr_data(_layer.FBconv.mat)
            res[cur_name]["s_R"] = getattr(wrappers[_idx], "s_R", None)
            res[cur_name]["R_max"] = getattr(wrappers[_idx], "R_max", None)
            res[cur_name]["R"] = wrappers[_idx].R if res[cur_name]["s_R"] is None else None
            res[cur_name]["k"] = getattr(wrappers[_idx], "k", None)
            res[cur_name]["beta_c"] = wrappers[_idx].beta_c.cpu().item() if hasattr(wrappers[_idx], "beta_c") else None
            res[cur_name]["C"] = wrappers[_idx].C
            res[cur_name]["C_ff"] = wrappers[_idx].C_ff.cpu().item() if hasattr(wrappers[_idx], "C_ff") else None
            res[cur_name]["C_fb"] = wrappers[_idx].C_fb if hasattr(wrappers[_idx], "C_fb") else None
            res[cur_name]["q"] = wrappers[_idx].q
            if hasattr(wrappers[_idx], "beta"):
                res[cur_name]["beta"] = wrappers[_idx].beta.cpu().item() if isinstance(wrappers[_idx].beta, torch.Tensor) else wrappers[_idx].beta
            else:
                res[cur_name]["beta"] = None

            _inp_scale = getattr(wrappers[_idx], "inp_scale", wrappers[_idx].q)
            _out_scale = getattr(wrappers[_idx], "out_scale", wrappers[_idx].q)

            def make_capture_init_res(key=cur_name):
                def capture_init_res(orig_init_y, x, *args, **kwargs):
                    yz = orig_init_y(x, *args, **kwargs)
                    if isinstance(yz, tuple):
                        res[key]["init_res"] = yz[-1].view(yz[-1].shape[0], -1).contiguous().detach().cpu().numpy()
                    else:
                        res[key]["init_res"] = yz.view(yz.shape[0], -1).contiguous().detach().cpu().numpy()
                    return yz
                return capture_init_res

            def pre_hook(mod, inputs, key=cur_name, inp_scale=_inp_scale):
                # Here the input captured hasn't been scaled by inp_scale, thus to
                # match the input to the ode solver, we need to multiple inp_scale
                res[key]["inp"] = inputs[0].view(inputs[0].shape[0], -1).contiguous().detach().cpu().numpy() * inp_scale
                update_init_y = make_capture_init_res(key)
                self.patch_init_y_for_capture(mod, update_init_y)

            def post_hook(mod, inputs, output, key=cur_name, out_scale=_out_scale):
                # res[key]["init_res"] = mod.init_y(inputs[0])[-1]
                # Here the output captured has already been scaled by 1 / out_scale, thus to
                # match the output of the ode solver, we need to multiple out_scale
                res[key]["out"] = output.view(output.shape[0], -1).contiguous().detach().cpu().numpy() * out_scale

                if self.record_full_traj:
                    traj = getattr(mod, "_last_full_traj", None)
                    steps = getattr(mod, "_last_full_steps", None)
                    if traj is not None and steps is not None:
                        res[key]["traj"] = traj
                        res[key]["steps"] = steps
                        if getattr(mod, '_record_pulse_traj', False):
                            # Pulse trajectories provide an initial state even without an init_y hook.
                            res[key].setdefault('init_res', traj[0][0].copy())
                            res[key]['compute_time'] = float(steps[-1])

            handlers.append(_layer.register_forward_pre_hook(pre_hook))
            handlers.append(_layer.register_forward_hook(post_hook))
        return res, handlers

    @torch.no_grad()
    def capture_validate_data(self, wrappers, inputs):
        """Return one legacy-format layer dictionary without writing a file."""
        initializers = [(layer, layer.init_y,
                         getattr(layer, '_init_y_wrapped_for_capture', False))
                        for layer in self.model.PcConvs]
        res, handlers = self._register_hook_for_record(wrappers)
        try:
            output = self.model(inputs.to(self.device))
        finally:
            for handler in handlers:
                handler.remove()
            for layer, init_y, already_wrapped in initializers:
                if not already_wrapped:
                    layer.init_y = init_y
                    if hasattr(layer, '_init_y_wrapped_for_capture'):
                        del layer._init_y_wrapped_for_capture
        return res, output

    @torch.no_grad()
    def gen_validate_data(self, wrappers, solver, n_samples=20, sample_inp=None, select_layer=6):
        res, handlers = self._register_hook_for_record(wrappers)

        if sample_inp is None:
            _inp, _targets = next(iter(self.dataloader))
            _inp = _inp.to(self.device)
            _targets = _targets.to(self.device)
            _ = self.model(_inp)
            select_key = "layer_{}".format(select_layer)
            if select_key not in res:
                raise ValueError("{} not found in validation results".format(select_key))
            if "traj" not in res[select_key]:
                raise ValueError("{} does not have full trajectory data".format(select_key))
            selected_idx = self._select_top_changed_samples(res[select_key]["traj"], n_samples)
            selected_idx = torch.as_tensor(selected_idx, device=self.device)
            _inp = _inp[selected_idx].contiguous()
            _targets = _targets[selected_idx].contiguous()
            output_tensor = self.model(_inp)
            _, predicted = torch.max(output_tensor, 1)
            _acc = 100 * (predicted == _targets).sum().item() / _targets.size(0)
            logging.warning("Accuracy using selected top changed validation samples: {}".format(_acc))
            save_name = "{}samples_{}.pkl"
        else:
            sample_bs = sample_inp.shape[0]
            shape_target = next(iter(self.dataloader))[0][:sample_bs].to(self.device)
            sample_inp = sample_inp.to(self.device).reshape_as(shape_target) / wrappers[0].inp_scale
            _ = self.model(sample_inp)
            save_name = "{}samples_spec_inp_{}.pkl"

        # Save res and remove hooks via handlers
        os.makedirs(self.result_path, exist_ok=True)
        sample_path = os.path.join(self.result_path, save_name.format(n_samples, solver))
        with open(sample_path, "wb") as fp:
            pickle.dump(res, fp)
        for _h in handlers:
            _h.remove()

        logging.warning("Validation samples dumped to: {}".format(sample_path))


    @staticmethod
    def _select_top_changed_samples(traj, n_samples):
        traj_main = traj[0] if isinstance(traj, (tuple, list)) else traj
        start = traj_main[0]
        end = traj_main[-1]
        denom = np.maximum(np.abs(start), np.finfo(start.dtype).eps)
        change_ratio = np.mean(np.abs(start - end) / denom, axis=1)
        return np.argsort(-change_ratio)[:n_samples]
