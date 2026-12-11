"""Optimized GPU memory benchmark for deformable TransMorph (batch_size = 1).

Tests whether the exact TransMorph architecture (Chen et al., 2022) fits on
16 GB GPUs (Quadro RTX 5000) with batch_size=1, using all lossless PyTorch
memory optimizations (no change to model layers, channels, or math):
  - Automatic Mixed Precision (FP16 Tensor Cores + GradScaler), keeping
    InstanceNorm3d, SpatialTransformer coordinates, and loss in FP32;
  - Full Gradient Checkpointing across Swin blocks, conv skips (c1, c2), AND
    all decoder blocks (up0..up4, with conv1 and conv2 checkpointed separately);
  - Split-cat Conv3d inside DecoderBlock: computes
    conv3d(up_x, W1) + conv3d(skip, W2) instead of allocating torch.cat([up_x,
    skip]) (mathematically identical, saves 4.88 GiB FP16 / 9.77 GiB FP32 in
    up4 at 64x800x800);
  - On-the-fly 1D-broadcast SpatialTransformer (no permanent 468 MiB grid
    buffer, no full 3D meshgrid copy);
  - Axis-by-axis Grad3d (l2) diffusion loss (saves ~2.3 GiB vs holding all 6
    full-res difference tensors at once);
  - No redundant x.clone(), optimizer.zero_grad(set_to_none=True), and
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 to reduce fragmentation;
  - Rebalanced 2-GPU Model Parallelism (Test 3): puts Swin + up0..up3 + c1/c2
    on GPU 0, leaving GPU 1 almost exclusively for up4 + reg_head + warp + loss.

Four sequential tests are executed (with CUDA cleanup and OOM catching between
tests so an OOM in one test does not stop the others):
  1. Original TransMorph at full resolution (64x800x800) on 1 GPU (optimized).
  2. Current OrCaScore TransMorph (64x256x256 + full-res val warp) on 1 GPU.
  3. Original TransMorph at full resolution (64x800x800) on 2 GPUs (rebalanced
     Model Parallelism + optimized).
  4. Intermediate High-Res TransMorph (64x512x512, ~0.49 mm XY + full-res val
     warp) on 1 GPU (optimized) — Plan B with 2x sharper XY than 256x256.

===============================================================================
BEGINNER-FRIENDLY GUIDE TO THE PARAMETERS (on the server, just run
`CUDA_VISIBLE_DEVICES=0,1 python -u benchmark_memory.py` with NO flags — all
optimizations and 64x800x800 defaults are already enabled!):

- --tests (default: 1 2 3 4)
    Which tests to run. For example, "--tests 1 3" runs only the two full-res
    (64x800x800) tests.

- --no_amp (default: AMP FP16 is ON)
    By default, the script uses Mixed Precision (FP16), which cuts activation
    VRAM roughly in half on RTX GPUs while keeping sensitive ops (InstanceNorm,
    grid coordinates, loss) in FP32. Pass "--no_amp" only if you want to
    disable FP16 and compare against pure FP32.

- --no_checkpointing (default: full checkpointing is ON)
    By default, gradient checkpointing is ON for Swin, conv skips, and all
    decoder blocks (trades a little extra compute time for huge VRAM savings).
    Pass "--no_checkpointing" to turn it off.

- --full_size (default: 64 800 800)
    Size (Z, Y, X) of the simulated 3D volume (64 slices of 800x800). Keep the
    default on the server.

- --orig_window_size (default: 2 5 5)
    Swin attention window for 64x800x800 (Tests 1 and 3). Divides all 4 Swin
    stages (16x200x200, 8x100x100, 4x50x50, 2x25x25) cleanly without padding.

- --orcascore_img_size / --orcascore_window_size (defaults: 64 256 256 / 2 8 8)
    Network input size and window for Test 2 (current OrCaScore setup).

- --mid_img_size / --mid_window_size (defaults: 64 512 512 / 2 8 8)
    Network input size and window for Test 4 (intermediate high-res Plan B).

- --device (default: cuda)
    "cuda" for GPU (server), "cpu" only for syntax/smoke testing without GPU.

- --skip_val_warp (default: off)
    Skips the full-resolution validation warp simulation in Tests 2 and 4.
===============================================================================
"""

import os

# Reduce CUDA memory allocator fragmentation for large 3D tensors (PyTorch 2.0)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import argparse
import gc
import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as nnf
import torch.utils.checkpoint as cp

import models.configs_TransMorph as configs
from models.TransMorph import (
    Conv3dReLU,
    DecoderBlock,
    RegistrationHead,
    SwinTransformer,
)

GIB = 1024 ** 3


def _gaussian_kernel_1d(
    sigma: float, device: torch.device, dtype: torch.dtype, truncate: float = 4.0
) -> torch.Tensor:
    """Builds a normalized 1D Gaussian kernel for anti-aliased downsampling."""
    radius = max(1, int(math.ceil(truncate * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / kernel.sum()


def _resize_antialias(
    x: torch.Tensor, size: Tuple[int, int, int]
) -> torch.Tensor:
    """Resamples a 5D volume (B, C, D, H, W) to `size` with Gaussian
    anti-aliasing on each reduced axis and trilinear interpolation.
    """
    in_size = tuple(x.shape[2:])
    size = tuple(size)
    if in_size == size:
        return x
    batch_size, channels = x.shape[:2]
    x = x.reshape(batch_size * channels, 1, *in_size)
    for axis, (n_in, n_out) in enumerate(zip(in_size, size)):
        factor = n_in / n_out
        if factor <= 1:
            continue
        kernel = _gaussian_kernel_1d((factor - 1) / 2, x.device, x.dtype)
        radius = (kernel.numel() - 1) // 2
        kernel_shape = [1, 1, 1, 1, 1]
        kernel_shape[2 + axis] = kernel.numel()
        pad = [0] * 6
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = radius
        x = nnf.conv3d(
            nnf.pad(x, pad, mode="replicate"), kernel.view(kernel_shape)
        )
    x = nnf.interpolate(x, size=size, mode="trilinear", align_corners=False)
    return x.reshape(batch_size, channels, *size)


def _upsample_flow(
    flow: torch.Tensor, size: Tuple[int, int, int]
) -> torch.Tensor:
    """Upsamples a displacement field to `size` and rescales voxel magnitudes."""
    in_size = tuple(flow.shape[2:])
    size = tuple(size)
    if in_size == size:
        return flow
    flow_up = nnf.interpolate(
        flow.float(), size=size, mode="trilinear", align_corners=False
    )
    scales = torch.tensor(
        [n_out / n_in for n_out, n_in in zip(size, in_size)],
        device=flow.device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1, 1)
    return flow_up * scales


def _spatial_transform_lowmem(
    src: torch.Tensor, flow: torch.Tensor, mode: str = "bilinear"
) -> torch.Tensor:
    """Memory-efficient equivalent of SpatialTransformer.forward.

    Avoids storing a permanent 468 MiB grid buffer and uses 1D broadcasting
    instead of building a full 3D meshgrid. Always runs in FP32 so sampling
    coordinates keep full precision at 800x800.
    """
    flow_f = flow.float()
    src_f = src.float()
    d_sz, h_sz, w_sz = flow_f.shape[2:]
    dev = flow_f.device

    # flow channels are (z, y, x); grid_sample expects (x, y, z) in [-1, 1]
    gz = torch.arange(d_sz, device=dev, dtype=torch.float32).view(
        1, d_sz, 1, 1
    )
    gy = torch.arange(h_sz, device=dev, dtype=torch.float32).view(
        1, 1, h_sz, 1
    )
    gx = torch.arange(w_sz, device=dev, dtype=torch.float32).view(
        1, 1, 1, w_sz
    )
    loc_x = 2.0 * ((gx + flow_f[:, 2]) / (w_sz - 1) - 0.5)
    loc_y = 2.0 * ((gy + flow_f[:, 1]) / (h_sz - 1) - 0.5)
    loc_z = 2.0 * ((gz + flow_f[:, 0]) / (d_sz - 1) - 0.5)
    grid = torch.stack((loc_x, loc_y, loc_z), dim=-1)
    del loc_x, loc_y, loc_z
    return nnf.grid_sample(src_f, grid, align_corners=True, mode=mode)


def _warp_full(
    src: torch.Tensor, flow: torch.Tensor, mode: str = "bilinear"
) -> torch.Tensor:
    """Upsamples `flow` to `src` full resolution and warps `src`."""
    flow_full = _upsample_flow(flow, tuple(src.shape[2:]))
    return _spatial_transform_lowmem(src, flow_full, mode=mode)


def _grad3d_l2_lowmem(flow: torch.Tensor) -> torch.Tensor:
    """Memory-efficient equivalent of losses.Grad3d(penalty='l2').

    Computes the squared finite differences one axis at a time instead of
    holding all six 3D difference tensors in VRAM simultaneously (saves ~2.3
    GiB at 64x800x800).
    """
    flow_f = flow.float()
    dz = flow_f[:, :, 1:, :, :] - flow_f[:, :, :-1, :, :]
    loss_z = torch.mean(dz * dz)
    del dz

    dy = flow_f[:, :, :, 1:, :] - flow_f[:, :, :, :-1, :]
    loss_y = torch.mean(dy * dy)
    del dy

    dx = flow_f[:, :, :, :, 1:] - flow_f[:, :, :, :, :-1]
    loss_x = torch.mean(dx * dx)
    del dx

    return (loss_z + loss_y + loss_x) / 3.0


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Optimized TransMorph batch_size=1 GPU memory benchmark."
    )
    parser.add_argument(
        "--tests",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4],
        choices=[1, 2, 3, 4],
        help="which tests to run (default: 1 2 3 4)",
    )
    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="disable FP16 Automatic Mixed Precision (run pure FP32)",
    )
    parser.add_argument(
        "--no_checkpointing",
        action="store_true",
        help="disable gradient checkpointing across Swin, conv skips, decoder",
    )
    parser.add_argument(
        "--full_size",
        type=int,
        nargs=3,
        default=[64, 800, 800],
        metavar=("Z", "Y", "X"),
        help="simulated full volume size (default: 64 800 800)",
    )
    parser.add_argument(
        "--orig_window_size",
        type=int,
        nargs=3,
        default=[2, 5, 5],
        metavar=("WZ", "WY", "WX"),
        help="Swin window_size for 64x800x800 Tests 1 and 3 (default: 2 5 5)",
    )
    parser.add_argument(
        "--orcascore_img_size",
        type=int,
        nargs=3,
        default=[64, 256, 256],
        metavar=("Z", "Y", "X"),
        help="reduced network input size for Test 2 (default: 64 256 256)",
    )
    parser.add_argument(
        "--orcascore_window_size",
        type=int,
        nargs=3,
        default=[2, 8, 8],
        metavar=("WZ", "WY", "WX"),
        help="Swin window_size for Test 2 (default: 2 8 8)",
    )
    parser.add_argument(
        "--mid_img_size",
        type=int,
        nargs=3,
        default=[64, 512, 512],
        metavar=("Z", "Y", "X"),
        help="intermediate high-res input size for Test 4 (default: 64 512 512)",
    )
    parser.add_argument(
        "--mid_window_size",
        type=int,
        nargs=3,
        default=[2, 8, 8],
        metavar=("WZ", "WY", "WX"),
        help="Swin window_size for Test 4 (default: 2 8 8)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="execution device (default: cuda)",
    )
    parser.add_argument(
        "--skip_val_warp",
        action="store_true",
        help="skip the full-resolution validation warp in Tests 2 and 4",
    )
    return parser.parse_args()


def _gpu_mem_str(gpu_indices: List[int]) -> str:
    """Formats allocated, reserved, and peak VRAM for the given GPU indices."""
    if not gpu_indices:
        return "CPU mode"
    parts = []
    for idx in gpu_indices:
        torch.cuda.synchronize(idx)
        alloc = torch.cuda.memory_allocated(idx) / GIB
        res = torch.cuda.memory_reserved(idx) / GIB
        peak = torch.cuda.max_memory_allocated(idx) / GIB
        total = torch.cuda.get_device_properties(idx).total_memory / GIB
        pct = 100.0 * peak / total if total > 0 else 0.0
        parts.append(
            f"GPU{idx}: alloc={alloc:.2f} GiB, res={res:.2f} GiB, "
            f"peak={peak:.2f}/{total:.2f} GiB ({pct:.1f}%)"
        )
    return " | ".join(parts)


def _log_step(
    label: str,
    start_time: float,
    gpu_indices: List[int],
    detail: str = "",
) -> None:
    """Prints one timestamped progress line with current VRAM stats."""
    elapsed = time.perf_counter() - start_time
    mem_str = _gpu_mem_str(gpu_indices)
    detail_str = f" {detail}" if detail else ""
    print(
        f"  [{elapsed:6.2f}s] {label:<28}{detail_str} | {mem_str}",
        flush=True,
    )


def _cleanup_cuda(gpu_indices: List[int]) -> None:
    """Frees Python objects, clears CUDA cache, and resets peak counters."""
    gc.collect()
    if gpu_indices and torch.cuda.is_available():
        for idx in gpu_indices:
            torch.cuda.synchronize(idx)
            torch.cuda.reset_peak_memory_stats(idx)
        torch.cuda.empty_cache()


def _peak_summary(gpu_indices: List[int]) -> Dict[int, Tuple[float, float]]:
    """Returns {gpu_idx: (peak_gib, total_gib)} for each monitored GPU."""
    summary: Dict[int, Tuple[float, float]] = {}
    if not gpu_indices or not torch.cuda.is_available():
        return summary
    for idx in gpu_indices:
        torch.cuda.synchronize(idx)
        peak = torch.cuda.max_memory_allocated(idx) / GIB
        total = torch.cuda.get_device_properties(idx).total_memory / GIB
        summary[idx] = (peak, total)
    return summary


def _simulate_volume_pair(
    full_size: Tuple[int, int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulates reading a paired CTAI (moving) and CTI (fixed) volume on CPU.

    Matches orcascore/dataset.py (PairedCTDataset), which loads ctai.nii.gz
    and cti.nii.gz and casts both to float32 in [0, 1] with shape
    (1, 1, Z, Y, X) for batch_size=1.
    """
    shape = (1, 1, *full_size)
    moving = torch.rand(shape, dtype=torch.float32)
    fixed = torch.rand(shape, dtype=torch.float32)
    return moving, fixed


def _run_conv_relu(
    module: Conv3dReLU,
    x: torch.Tensor,
    use_amp: bool,
    full_ckpt: bool,
) -> torch.Tensor:
    """Runs Conv3dReLU with optional checkpointing and FP16 output cast.

    InstanceNorm3d always computes statistics in FP32 under autocast; casting
    its output back to FP16 keeps downstream Upsample/skip tensors at half size.
    """

    def _fn(inp: torch.Tensor) -> torch.Tensor:
        out = module(inp)
        if use_amp:
            out = out.to(torch.float16)
        return out

    if full_ckpt:
        return cp.checkpoint(_fn, x, use_reentrant=False)
    return _fn(x)


def _run_decoder_block(
    block: DecoderBlock,
    x: torch.Tensor,
    skip: Optional[torch.Tensor],
    use_amp: bool,
    full_ckpt: bool,
) -> torch.Tensor:
    """Runs DecoderBlock with split-cat conv1 and per-conv checkpointing.

    Mathematically identical to DecoderBlock.forward:
      conv3d(cat([up(x), skip]), W) == conv3d(up(x), W[:, :C]) +
                                       conv3d(skip, W[:, C:])
    Avoids allocating the concatenated tensor (saves 4.88 GiB FP16 / 9.77 GiB
    FP32 inside up4 at 64x800x800).
    """

    def _part1(inp: torch.Tensor, sk: Optional[torch.Tensor]) -> torch.Tensor:
        up_x = block.up(inp)
        conv = block.conv1[0]
        if sk is not None:
            c_up = up_x.shape[1]
            out = nnf.conv3d(
                up_x,
                conv.weight[:, :c_up],
                conv.bias,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
            )
            del up_x
            out = out + nnf.conv3d(
                sk,
                conv.weight[:, c_up:],
                None,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
            )
        else:
            out = conv(up_x)
            del up_x
        out = block.conv1[1](out)  # InstanceNorm3d (FP32 under AMP)
        out = block.conv1[2](out)  # LeakyReLU(inplace=True)
        if use_amp:
            out = out.to(torch.float16)
        return out

    def _part2(inp: torch.Tensor) -> torch.Tensor:
        out = block.conv2(inp)
        if use_amp:
            out = out.to(torch.float16)
        return out

    if full_ckpt:
        if skip is not None:
            h = cp.checkpoint(_part1, x, skip, use_reentrant=False)
        else:
            h = cp.checkpoint(lambda t: _part1(t, None), x, use_reentrant=False)
        return cp.checkpoint(_part2, h, use_reentrant=False)
    h = _part1(x, skip)
    return _part2(h)


class OptimizedTransMorph(nn.Module):
    """Exact TransMorph architecture with lossless memory optimizations.

    Supports both single-GPU (`dev_enc == dev_dec`) and rebalanced 2-GPU Model
    Parallelism (`dev_enc='cuda:0'`, `dev_dec='cuda:1'`).

    DESIGN DECISION NOTE (NEEDS ATTENTION LATER IF TEST 1 OR TEST 3 FITS):
    - In 2-GPU mode (Test 3), batch_size=1 cannot be split by DataParallel, so
      this wrapper places Swin + up0..up3 + avg_pool + c1 + c2 on GPU 0 and
      gives GPU 1 exclusively to up4 + reg_head + spatial_trans + loss (which
      is the single largest memory spike at 64x800x800).
    - Also uses FP16 AMP, full checkpointing (Swin + c1/c2 + decoder),
      split-cat Conv3d, and on-the-fly SpatialTransformer.
    - If full 64x800x800 fits here, these optimizations (and the 2-GPU split,
      if needed) will need to be cleanly integrated into train_TransMorph.py
      and infer_TransMorph.py before real training.
    """

    def __init__(
        self,
        config,
        dev_enc: torch.device,
        dev_dec: torch.device,
        use_amp: bool,
        full_ckpt: bool,
    ) -> None:
        super().__init__()
        self.dev_enc = dev_enc
        self.dev_dec = dev_dec
        self.use_amp = use_amp
        self.full_ckpt = full_ckpt
        self.if_convskip = config.if_convskip
        self.if_transskip = config.if_transskip
        embed_dim = config.embed_dim

        # Stage 1 device (GPU 0): Swin encoder + up0..up3 + conv skips c1, c2
        self.transformer = SwinTransformer(
            patch_size=config.patch_size,
            in_chans=config.in_chans,
            embed_dim=config.embed_dim,
            depths=config.depths,
            num_heads=config.num_heads,
            window_size=config.window_size,
            mlp_ratio=config.mlp_ratio,
            qkv_bias=config.qkv_bias,
            drop_rate=config.drop_rate,
            drop_path_rate=config.drop_path_rate,
            ape=config.ape,
            spe=config.spe,
            rpe=config.rpe,
            patch_norm=config.patch_norm,
            use_checkpoint=config.use_checkpoint,
            out_indices=config.out_indices,
            pat_merg_rf=config.pat_merg_rf,
        ).to(self.dev_enc)

        self.up0 = DecoderBlock(
            embed_dim * 8,
            embed_dim * 4,
            skip_channels=embed_dim * 4 if self.if_transskip else 0,
            use_batchnorm=False,
        ).to(self.dev_enc)
        self.up1 = DecoderBlock(
            embed_dim * 4,
            embed_dim * 2,
            skip_channels=embed_dim * 2 if self.if_transskip else 0,
            use_batchnorm=False,
        ).to(self.dev_enc)
        self.up2 = DecoderBlock(
            embed_dim * 2,
            embed_dim,
            skip_channels=embed_dim if self.if_transskip else 0,
            use_batchnorm=False,
        ).to(self.dev_enc)
        self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1).to(self.dev_enc)
        self.c1 = Conv3dReLU(
            2, embed_dim // 2, 3, 1, use_batchnorm=False
        ).to(self.dev_enc)
        self.c2 = Conv3dReLU(
            2, config.reg_head_chan, 3, 1, use_batchnorm=False
        ).to(self.dev_enc)
        self.up3 = DecoderBlock(
            embed_dim,
            embed_dim // 2,
            skip_channels=embed_dim // 2 if self.if_convskip else 0,
            use_batchnorm=False,
        ).to(self.dev_enc)

        # Stage 2 device (GPU 1 in 2-GPU mode, or GPU 0 in 1-GPU mode):
        # dedicated to full-resolution up4 + reg_head + on-the-fly warp
        self.up4 = DecoderBlock(
            embed_dim // 2,
            config.reg_head_chan,
            skip_channels=config.reg_head_chan if self.if_convskip else 0,
            use_batchnorm=False,
        ).to(self.dev_dec)
        self.reg_head = RegistrationHead(
            in_channels=config.reg_head_chan,
            out_channels=3,
            kernel_size=3,
        ).to(self.dev_dec)

    def forward_logged(
        self,
        x_in: torch.Tensor,
        source_dec: torch.Tensor,
        start_time: float,
        gpu_indices: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with per-stage VRAM logging (no duplicate hook fires)."""
        use_amp = self.use_amp
        full_ckpt = self.full_ckpt

        # 1. Swin Transformer encoder (on dev_enc)
        out_feats = self.transformer(x_in)
        if use_amp:
            out_feats = [f.to(torch.float16) for f in out_feats]
        _log_step(
            label="swin.encoder (all 4 stages)",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"last={tuple(out_feats[-1].shape)}",
        )

        if self.if_transskip:
            f1, f2, f3 = out_feats[-2], out_feats[-3], out_feats[-4]
        else:
            f1 = f2 = f3 = None

        # 2. Transformer decoder stages up0..up2 (on dev_enc)
        x = _run_decoder_block(self.up0, out_feats[-1], f1, use_amp, full_ckpt)
        del f1
        _log_step(
            label="decoder.up0",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"out={tuple(x.shape)}",
        )

        x = _run_decoder_block(self.up1, x, f2, use_amp, full_ckpt)
        del f2
        _log_step(
            label="decoder.up1",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"out={tuple(x.shape)}",
        )

        x = _run_decoder_block(self.up2, x, f3, use_amp, full_ckpt)
        del f3, out_feats
        _log_step(
            label="decoder.up2",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"out={tuple(x.shape)}",
        )

        # 3. Conv skip c1 + decoder up3 (half resolution, on dev_enc)
        if self.if_convskip:
            x_s1 = self.avg_pool(x_in)
            f4 = _run_conv_relu(self.c1, x_s1, use_amp, full_ckpt)
            del x_s1
            _log_step(
                label="conv_skip.c1",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"out={tuple(f4.shape)}",
            )
        else:
            f4 = None

        x = _run_decoder_block(self.up3, x, f4, use_amp, full_ckpt)
        del f4
        _log_step(
            label="decoder.up3",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"out={tuple(x.shape)}",
        )

        # 4. Conv skip c2 (full resolution, on dev_enc -> moved to dev_dec)
        if self.if_convskip:
            f5 = _run_conv_relu(self.c2, x_in, use_amp, full_ckpt)
            _log_step(
                label="conv_skip.c2",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"out={tuple(f5.shape)}",
            )
        else:
            f5 = None

        # 5. Transfer up3 output + f5 to dev_dec (no-op if single GPU)
        if self.dev_dec != self.dev_enc:
            x = x.to(self.dev_dec)
            if f5 is not None:
                f5 = f5.to(self.dev_dec)
            _log_step(
                label="transfer GPU0 -> GPU1",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"up3={tuple(x.shape)}",
            )

        # 6. Full-resolution up4 + reg_head + on-the-fly spatial warp (dev_dec)
        x = _run_decoder_block(self.up4, x, f5, use_amp, full_ckpt)
        del f5
        _log_step(
            label="decoder.up4",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"out={tuple(x.shape)}",
        )

        flow = self.reg_head(x)
        del x
        _log_step(
            label="reg_head",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"out={tuple(flow.shape)} {flow.dtype}",
        )

        if full_ckpt:
            out = cp.checkpoint(
                _spatial_transform_lowmem,
                source_dec,
                flow,
                use_reentrant=False,
            )
        else:
            out = _spatial_transform_lowmem(source_dec, flow, mode="bilinear")
        _log_step(
            label="spatial_trans (lowmem)",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"out={tuple(out.shape)} {out.dtype}",
        )
        return out, flow


def _run_benchmark_case(
    title: str,
    config,
    full_size: Tuple[int, int, int],
    dev_enc: torch.device,
    dev_dec: torch.device,
    gpu_indices: List[int],
    use_amp: bool,
    full_ckpt: bool,
    simulate_val_warp: bool = False,
) -> dict:
    """Runs one full training step (and optional val warp) and logs VRAM."""
    use_cuda = dev_enc.type == "cuda"
    amp_active = use_amp and use_cuda

    print(f"\n{'=' * 78}")
    print(f"{title}")
    print(
        f"  full_size={full_size} | net img_size={tuple(config.img_size)} | "
        f"window_size={tuple(config.window_size)}"
    )
    print(
        f"  AMP(FP16)={amp_active} | full_ckpt={full_ckpt} | "
        f"split_cat_conv=True | lowmem_warp=True | "
        f"devices=({dev_enc} -> {dev_dec})"
    )
    if dev_enc != dev_dec:
        print(
            "  2-GPU split: GPU0 = Swin + up0..up3 + c1/c2 | "
            "GPU1 = up4 + reg_head + spatial_trans + loss"
        )
    print(f"{'=' * 78}", flush=True)

    _cleanup_cuda(gpu_indices)
    start_time = time.perf_counter()
    model = None
    optimizer = None

    try:
        # 1. Simulate reading NIfTI pair on CPU
        moving_cpu, fixed_cpu = _simulate_volume_pair(full_size=full_size)
        _log_step(
            label="1. simulated_read (CPU)",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"moving={tuple(moving_cpu.shape)} float32",
        )

        # 2. Build model and optimizer
        model = OptimizedTransMorph(
            config=config,
            dev_enc=dev_enc,
            dev_dec=dev_dec,
            use_amp=amp_active,
            full_ckpt=full_ckpt,
        )
        model.train()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        _log_step(
            label="2. model_to_device",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"params={n_params:.2f}M",
        )

        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-4, amsgrad=True
        )
        scaler = torch.cuda.amp.GradScaler(enabled=amp_active)
        similarity = nn.MSELoss()

        # 3. Move inputs and downsample if net_img_size != full_size
        net_img_size = tuple(config.img_size)
        x_in = torch.cat((moving_cpu, fixed_cpu), dim=1).to(dev_enc)
        if full_size != net_img_size:
            x_net = _resize_antialias(x_in, net_img_size)
            del x_in
            source_dec = x_net[:, 0:1].to(dev_dec)
            fixed_target = x_net[:, 1:2].to(dev_dec)
            _log_step(
                label="3. input_downsampled",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"{full_size} -> {net_img_size}",
            )
        else:
            x_net = x_in
            source_dec = moving_cpu.to(dev_dec)
            fixed_target = fixed_cpu.to(dev_dec)
            _log_step(
                label="3. input_to_device",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"x_net={tuple(x_net.shape)}",
            )

        if amp_active:
            x_net = x_net.to(torch.float16)

        # 4. Forward pass under AMP
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_active, dtype=torch.float16):
            warped_net, flow = model.forward_logged(
                x_in=x_net,
                source_dec=source_dec,
                start_time=start_time,
                gpu_indices=gpu_indices,
            )

        # 5. Loss in FP32 (matching train_TransMorph.py: MSE + 0.02 * Grad3d)
        sim_loss = similarity(warped_net.float(), fixed_target.float())
        if full_ckpt:
            reg_raw = cp.checkpoint(
                _grad3d_l2_lowmem, flow, use_reentrant=False
            )
        else:
            reg_raw = _grad3d_l2_lowmem(flow)
        reg_loss = reg_raw * 0.02
        loss = sim_loss + reg_loss
        _log_step(
            label="4. loss_computed (FP32)",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"loss={loss.item():.5f}",
        )

        # Free unneeded references before backward peak
        del warped_net, fixed_target, source_dec

        # 6. Backward pass + Adam step
        scaler.scale(loss).backward()
        _log_step(
            label="5. backward_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
        )

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        _log_step(
            label="6. optimizer_step_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
        )

        # 7. Optional validation warp at full resolution (no_grad)
        if simulate_val_warp:
            with torch.no_grad():
                moving_full = moving_cpu.to(dev_dec)
                warped_full = _warp_full(
                    moving_full, flow.detach(), mode="bilinear"
                )
                del moving_full
            _log_step(
                label="7. val_warp_full (no_grad)",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"out={tuple(warped_full.shape)}",
            )
            del warped_full

        elapsed = time.perf_counter() - start_time
        peaks = _peak_summary(gpu_indices)
        print(f"  >>> RESULT: OK (elapsed {elapsed:.2f}s)", flush=True)
        return {
            "name": title,
            "status": "OK",
            "peaks": peaks,
            "elapsed": elapsed,
            "error": "",
        }

    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        elapsed = time.perf_counter() - start_time
        peaks = _peak_summary(gpu_indices)
        first_line = str(exc).splitlines()[0] if str(exc) else "CUDA OOM"
        print(f"  >>> RESULT: OOM after {elapsed:.2f}s!", flush=True)
        print(f"  >>> {first_line}", flush=True)
        return {
            "name": title,
            "status": "OOM",
            "peaks": peaks,
            "elapsed": elapsed,
            "error": first_line,
        }

    finally:
        del model, optimizer
        _cleanup_cuda(gpu_indices)


def _print_summary(results: List[dict]) -> None:
    """Prints a compact comparison table of all executed tests."""
    print(f"\n{'=' * 78}")
    print("SUMMARY")
    print(f"{'=' * 78}")
    for res in results:
        peaks = res["peaks"]
        if peaks:
            peak_str = " | ".join(
                f"GPU{idx}: {p:.2f}/{t:.2f} GiB ({100.0 * p / t:.1f}%)"
                for idx, (p, t) in sorted(peaks.items())
            )
        else:
            peak_str = "N/A"
        print(
            f"- {res['name']}\n"
            f"    status={res['status']} | time={res['elapsed']:.2f}s | "
            f"peak={peak_str}"
        )
        if res["error"]:
            print(f"    detail={res['error']}")
    print(f"{'=' * 78}", flush=True)


def main() -> None:
    """Runs the selected optimized memory benchmark tests."""
    args = parse_args()
    full_size = tuple(args.full_size)
    orig_window = tuple(args.orig_window_size)
    orcascore_img_size = tuple(args.orcascore_img_size)
    orcascore_window = tuple(args.orcascore_window_size)
    mid_img_size = tuple(args.mid_img_size)
    mid_window = tuple(args.mid_window_size)

    use_amp = not args.no_amp
    full_ckpt = not args.no_checkpointing
    use_cuda = args.device == "cuda"

    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested (--device cuda) but no GPU is available. "
            "Use --device cpu for a local smoke test."
        )

    print("TransMorph Optimized GPU Memory Benchmark (batch_size = 1)")
    print(f"  PyTorch: {torch.__version__}")
    print(
        f"  PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}"
    )
    if use_cuda:
        n_gpus = torch.cuda.device_count()
        print(f"  CUDA GPUs available: {n_gpus}")
        for idx in range(n_gpus):
            props = torch.cuda.get_device_properties(idx)
            print(
                f"    cuda:{idx} -> {props.name} "
                f"({props.total_memory / GIB:.2f} GiB)"
            )
    else:
        n_gpus = 0
        print("  Running in CPU smoke-test mode (VRAM stats disabled).")

    dev0 = torch.device("cuda:0" if use_cuda else "cpu")
    gpu_single = [0] if use_cuda else []
    results: List[dict] = []

    if 1 in args.tests:
        cfg1 = configs.get_3DTransMorph_config()
        cfg1.img_size = full_size
        cfg1.window_size = orig_window
        cfg1.use_checkpoint = full_ckpt
        results.append(
            _run_benchmark_case(
                title=(
                    "TEST 1: Original TransMorph "
                    "(64x800x800, 1 GPU, MAX OPTIMIZED)"
                ),
                config=cfg1,
                full_size=full_size,
                dev_enc=dev0,
                dev_dec=dev0,
                gpu_indices=gpu_single,
                use_amp=use_amp,
                full_ckpt=full_ckpt,
                simulate_val_warp=False,
            )
        )

    if 2 in args.tests:
        cfg2 = configs.get_3DTransMorph_config()
        cfg2.img_size = orcascore_img_size
        cfg2.window_size = orcascore_window
        cfg2.use_checkpoint = full_ckpt
        results.append(
            _run_benchmark_case(
                title=(
                    "TEST 2: OrCaScore TransMorph "
                    "(64x256x256, 1 GPU, OPTIMIZED)"
                ),
                config=cfg2,
                full_size=full_size,
                dev_enc=dev0,
                dev_dec=dev0,
                gpu_indices=gpu_single,
                use_amp=use_amp,
                full_ckpt=full_ckpt,
                simulate_val_warp=not args.skip_val_warp,
            )
        )

    if 3 in args.tests:
        title3 = (
            "TEST 3: Original TransMorph "
            "(64x800x800, 2 GPUs Rebalanced, MAX OPTIMIZED)"
        )
        if not use_cuda or n_gpus < 2:
            msg = (
                f"Skipped: requires 2 CUDA GPUs, found {n_gpus}. "
                "On the server, check CUDA_VISIBLE_DEVICES=0,1."
            )
            print(f"\n{'=' * 78}\n{title3}\n  >>> {msg}\n{'=' * 78}")
            results.append(
                {
                    "name": title3,
                    "status": "SKIPPED",
                    "peaks": {},
                    "elapsed": 0.0,
                    "error": msg,
                }
            )
        else:
            cfg3 = configs.get_3DTransMorph_config()
            cfg3.img_size = full_size
            cfg3.window_size = orig_window
            cfg3.use_checkpoint = full_ckpt
            results.append(
                _run_benchmark_case(
                    title=title3,
                    config=cfg3,
                    full_size=full_size,
                    dev_enc=torch.device("cuda:0"),
                    dev_dec=torch.device("cuda:1"),
                    gpu_indices=[0, 1],
                    use_amp=use_amp,
                    full_ckpt=full_ckpt,
                    simulate_val_warp=False,
                )
            )

    if 4 in args.tests:
        cfg4 = configs.get_3DTransMorph_config()
        cfg4.img_size = mid_img_size
        cfg4.window_size = mid_window
        cfg4.use_checkpoint = full_ckpt
        results.append(
            _run_benchmark_case(
                title=(
                    "TEST 4: High-Res TransMorph "
                    "(64x512x512, 1 GPU, OPTIMIZED)"
                ),
                config=cfg4,
                full_size=full_size,
                dev_enc=dev0,
                dev_dec=dev0,
                gpu_indices=gpu_single,
                use_amp=use_amp,
                full_ckpt=full_ckpt,
                simulate_val_warp=not args.skip_val_warp,
            )
        )

    _print_summary(results)


if __name__ == "__main__":
    main()
