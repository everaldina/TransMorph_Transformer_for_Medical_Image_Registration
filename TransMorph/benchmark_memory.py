"""GPU memory benchmark for deformable TransMorph (batch_size = 1).

Simulates reading a 3D CT pair (CTAI moving + CTI fixed, 64x800x800, float32)
and running one full training step (forward, MSE + Grad3d loss, backward, and
Adam(amsgrad=True).step()), printing VRAM usage at every stage of the network.

Three sequential tests are executed (with CUDA cleanup and OOM catching between
tests so an OOM in Test 1 does not stop Tests 2 and 3):
  1. Original TransMorph at full resolution (64x800x800) on 1 GPU (cuda:0).
  2. Current OrCaScore TransMorph (downsampled to 64x256x256 + full-res
     validation warp) on 1 GPU (cuda:0).
  3. Original TransMorph at full resolution (64x800x800) split across 2 GPUs
     (cuda:0 + cuda:1) via Model Parallelism.

===============================================================================
BEGINNER-FRIENDLY GUIDE TO THE PARAMETERS (you don't need to pass any of them
on the server; the defaults are already set for 64x800x800 on CUDA):

- --tests (default: 1 2 3)
    Which tests to run. For example, "--tests 2" runs only Test 2.

- --full_size (default: 64 800 800)
    Size (Z, Y, X) of the simulated 3D medical image (64 slices of 800x800).
    Keep the default on the server. Smaller values are only for quick smoke
    tests on a laptop CPU without CUDA.

- --orig_window_size (default: 2 5 5)
    The Swin Transformer splits the 3D image into small 3D blocks ("windows")
    to compute attention without exploding memory. For 64x800x800, the 4
    encoder stages have sizes 16x200x200, 8x100x100, 4x50x50, and 2x25x25.
    (2, 5, 5) divides all 4 stages cleanly without extra zero-padding. You can
    pass "--orig_window_size 5 6 7" to test the paper's original window size.

- --orcascore_img_size / --orcascore_window_size (defaults: 64 256 256 / 2 8 8)
    The reduced network input size and window size used in Test 2 (matching
    CONFIGS['TransMorph-OrCaScore']). Keep the defaults on the server.

- --use_checkpointing (default: off)
    Turns on "gradient checkpointing" inside the Swin Transformer blocks.
    Instead of keeping all intermediate activations in VRAM until backward(),
    PyTorch discards them and recomputes them during backward(). This saves
    VRAM at the cost of a slightly slower training step.

- --device (default: cuda)
    "cuda" runs on GPU (use this on the server). "cpu" is only for verifying
    the script runs without syntax/runtime errors on a machine without GPU.

- --skip_val_warp (default: off)
    In Test 2, after the training step, the script also simulates validation
    by warping the full 64x800x800 image with the predicted field (warp_full).
    Pass this flag if you want to skip that validation step.
===============================================================================
"""

import argparse
import gc
import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as nnf

import losses
import models.configs_TransMorph as configs
from models.TransMorph import (
    Conv3dReLU,
    DecoderBlock,
    RegistrationHead,
    SpatialTransformer,
    SwinTransformer,
    TransMorph,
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
    anti-aliasing on each reduced axis and trilinear interpolation
    (align_corners=False).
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
        x = nnf.conv3d(nnf.pad(x, pad, mode="replicate"), kernel.view(kernel_shape))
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
        flow, size=size, mode="trilinear", align_corners=False
    )
    scales = torch.tensor(
        [n_out / n_in for n_out, n_in in zip(size, in_size)],
        device=flow.device,
        dtype=flow.dtype,
    ).view(1, 3, 1, 1, 1)
    return flow_up * scales


def _warp_full(
    src: torch.Tensor, flow: torch.Tensor, mode: str = "bilinear"
) -> torch.Tensor:
    """Upsamples `flow` to `src` full resolution and warps `src`."""
    shape = tuple(src.shape[2:])
    flow_full = _upsample_flow(flow, shape)
    vectors = [
        torch.arange(0, dim, device=flow_full.device, dtype=flow_full.dtype)
        for dim in shape
    ]
    grid = torch.stack(torch.meshgrid(vectors, indexing="ij")).unsqueeze(0)
    new_locs = grid + flow_full
    new_locs = torch.stack(
        [2 * (new_locs[:, i] / (shape[i] - 1) - 0.5) for i in range(3)],
        dim=-1,
    )
    return nnf.grid_sample(
        src, new_locs[..., [2, 1, 0]], align_corners=True, mode=mode
    )


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Simulate TransMorph batch_size=1 training and log VRAM "
        "per layer across 3 test scenarios."
    )
    parser.add_argument(
        "--tests",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        choices=[1, 2, 3],
        help="which tests to run (default: 1 2 3)",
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
        help="Swin window_size for Tests 1 and 3 (default: 2 5 5)",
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
        "--use_checkpointing",
        action="store_true",
        help="enable gradient checkpointing in Swin blocks to save VRAM",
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
        help="skip the full-resolution validation warp simulation in Test 2",
    )
    return parser.parse_args()


def _format_shape(output) -> str:
    """Returns a readable tensor shape string for hook outputs."""
    if isinstance(output, torch.Tensor):
        return str(tuple(output.shape))
    if isinstance(output, (tuple, list)) and len(output) > 0:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return str(tuple(first.shape))
    return type(output).__name__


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


def _register_stage_hooks(
    model: nn.Module,
    gpu_indices: List[int],
    start_time: float,
) -> List[torch.utils.hooks.RemovableHandle]:
    """Attaches forward hooks to key TransMorph submodules for step logging.

    Args:
        model: TransMorph or ModelParallelTransMorph instance.
        gpu_indices: CUDA device indices to monitor (empty list on CPU).
        start_time: reference timestamp from time.perf_counter().

    Returns:
        list of hook handles to remove after the forward pass.
    """
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(name: str):
        def _hook(_module, _inputs, output):
            _log_step(
                label=name,
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"out={_format_shape(output)}",
            )

        return _hook

    targets: List[Tuple[str, nn.Module]] = [
        ("conv_skip.avg_pool", model.avg_pool),
        ("conv_skip.c1", model.c1),
        ("conv_skip.c2", model.c2),
        ("swin.patch_embed", model.transformer.patch_embed),
    ]
    for i, layer in enumerate(model.transformer.layers):
        targets.append((f"swin.layer[{i}]", layer))
    targets.extend(
        [
            ("decoder.up0", model.up0),
            ("decoder.up1", model.up1),
            ("decoder.up2", model.up2),
            ("decoder.up3", model.up3),
            ("decoder.up4", model.up4),
            ("reg_head", model.reg_head),
            ("spatial_trans", model.spatial_trans),
        ]
    )
    for name, module in targets:
        handles.append(module.register_forward_hook(_make_hook(name)))
    return handles


def _remove_hooks(handles: List[torch.utils.hooks.RemovableHandle]) -> None:
    """Removes previously registered forward hooks."""
    for handle in handles:
        handle.remove()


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


class ModelParallelTransMorph(nn.Module):
    """Exact TransMorph architecture split across two GPUs (Model Parallelism).

    DESIGN DECISION NOTE (NEEDS ATTENTION LATER IF TEST 3 FITS):
    With batch_size=1, nn.DataParallel / DistributedDataParallel cannot split
    a single 3D volume across 2 GPUs (GPU 0 receives the whole volume and GPU 1
    stays idle). To test whether 64x800x800 fits across 2x 16 GB GPUs, this
    wrapper splits the network by layers:
      - dev_enc (cuda:0): SwinTransformer encoder (~46M params) + up0, up1, up2
        (lower-resolution decoder stages).
      - dev_dec (cuda:1): high-resolution conv skips (avg_pool, c1, c2) +
        up3, up4, reg_head, spatial_trans (which hold the largest full-res
        activation tensors).

    If this test succeeds on the server, we will need to review and properly
    integrate this 2-GPU split into train_TransMorph.py / infer_TransMorph.py
    (including checkpoint saving/loading and validation) before real training.
    """

    def __init__(self, config, dev_enc: str, dev_dec: str) -> None:
        super().__init__()
        self.dev_enc = torch.device(dev_enc)
        self.dev_dec = torch.device(dev_dec)
        self.if_convskip = config.if_convskip
        self.if_transskip = config.if_transskip
        embed_dim = config.embed_dim

        # Encoder + low-res decoder stages on GPU 0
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

        # High-res conv skips + decoder + registration head + warp on GPU 1
        self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1).to(self.dev_dec)
        self.c1 = Conv3dReLU(
            2, embed_dim // 2, 3, 1, use_batchnorm=False
        ).to(self.dev_dec)
        self.c2 = Conv3dReLU(
            2, config.reg_head_chan, 3, 1, use_batchnorm=False
        ).to(self.dev_dec)
        self.up3 = DecoderBlock(
            embed_dim,
            embed_dim // 2,
            skip_channels=embed_dim // 2 if self.if_convskip else 0,
            use_batchnorm=False,
        ).to(self.dev_dec)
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
        self.spatial_trans = SpatialTransformer(config.img_size).to(
            self.dev_dec
        )

    def forward(
        self, x_enc: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs encoder + up0..up2 on GPU 0, then high-res decoder on GPU 1."""
        # 1. Swin encoder and transformer decoder stages on GPU 0
        out_feats = self.transformer(x_enc)
        if self.if_transskip:
            f1 = out_feats[-2]
            f2 = out_feats[-3]
            f3 = out_feats[-4]
        else:
            f1 = f2 = f3 = None

        x_up = self.up0(out_feats[-1], f1)
        x_up = self.up1(x_up, f2)
        x_up = self.up2(x_up, f3)

        # 2. Move input and up2 features to GPU 1 for high-resolution stages
        x_dec = x_enc.to(self.dev_dec)
        source = x_dec[:, 0:1, :, :, :]
        if self.if_convskip:
            x_s0 = x_dec.clone()
            x_s1 = self.avg_pool(x_dec)
            f4 = self.c1(x_s1)
            f5 = self.c2(x_s0)
        else:
            f4 = f5 = None

        x_up = x_up.to(self.dev_dec)
        x_up = self.up3(x_up, f4)
        x_up = self.up4(x_up, f5)
        flow = self.reg_head(x_up)
        out = self.spatial_trans(source, flow)
        return out, flow


def _run_single_gpu_test(
    title: str,
    config,
    full_size: Tuple[int, int, int],
    device: torch.device,
    gpu_indices: List[int],
    simulate_val_warp: bool = False,
) -> dict:
    """Executes one full training step (and optional val warp) on one device."""
    print(f"\n{'=' * 78}")
    print(f"{title}")
    print(
        f"  full_size={full_size} | net img_size={tuple(config.img_size)} | "
        f"window_size={tuple(config.window_size)} | "
        f"checkpointing={config.use_checkpoint}"
    )
    print(f"{'=' * 78}", flush=True)

    _cleanup_cuda(gpu_indices)
    start_time = time.perf_counter()
    model = None
    optimizer = None
    handles: List[torch.utils.hooks.RemovableHandle] = []

    try:
        # 1. Simulate reading NIfTI pair on CPU and moving to GPU
        moving_cpu, fixed_cpu = _simulate_volume_pair(full_size=full_size)
        _log_step(
            label="1. simulated_read (CPU)",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"moving={tuple(moving_cpu.shape)} float32",
        )

        moving = moving_cpu.to(device)
        fixed = fixed_cpu.to(device)
        x_in = torch.cat((moving, fixed), dim=1)
        _log_step(
            label="2. input_to_device",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"x_in={tuple(x_in.shape)}",
        )

        # 2. Build model and optimizer (same recipe as train_TransMorph.py)
        model = TransMorph(config).to(device)
        model.train()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        _log_step(
            label="3. model_to_device",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"params={n_params:.2f}M",
        )

        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-4, amsgrad=True
        )
        similarity = nn.MSELoss()
        regularizer = losses.Grad3d(penalty="l2")

        # 3. Forward pass with per-layer hooks
        net_img_size = tuple(config.img_size)
        if tuple(x_in.shape[2:]) != net_img_size:
            _log_step(
                label="4a. downsample_start",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"{tuple(x_in.shape[2:])} -> {net_img_size}",
            )
            x_net = _resize_antialias(x_in, net_img_size)
            _log_step(
                label="4b. downsample_done",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"x_net={tuple(x_net.shape)}",
            )
        else:
            x_net = x_in

        handles = _register_stage_hooks(
            model=model, gpu_indices=gpu_indices, start_time=start_time
        )
        warped_low, flow = model(x_net)
        _remove_hooks(handles)
        handles = []
        _log_step(
            label="4c. forward_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"flow={tuple(flow.shape)}",
        )

        # 4. Loss (computed at network img_size, matching train_TransMorph.py)
        fixed_target = _resize_antialias(fixed, net_img_size)
        sim_loss = similarity(warped_low, fixed_target)
        reg_loss = regularizer(flow, fixed_target) * 0.02
        loss = sim_loss + reg_loss
        _log_step(
            label="5. loss_computed",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"loss={loss.item():.5f}",
        )

        # 5. Backward + Adam step
        optimizer.zero_grad()
        loss.backward()
        _log_step(
            label="6. backward_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
        )

        optimizer.step()
        _log_step(
            label="7. optimizer_step_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
        )

        # 6. Optional validation warp at full resolution (no_grad)
        if simulate_val_warp:
            with torch.no_grad():
                warped_full = _warp_full(
                    moving, flow.detach(), mode="bilinear"
                )
            _log_step(
                label="8. val_warp_full (no_grad)",
                start_time=start_time,
                gpu_indices=gpu_indices,
                detail=f"out={tuple(warped_full.shape)}",
            )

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
        _remove_hooks(handles)
        del model, optimizer
        _cleanup_cuda(gpu_indices)


def _run_two_gpu_test(
    title: str,
    config,
    full_size: Tuple[int, int, int],
) -> dict:
    """Executes Test 3: original full-res TransMorph split across 2 GPUs."""
    print(f"\n{'=' * 78}")
    print(f"{title}")
    print(
        f"  full_size={full_size} | net img_size={tuple(config.img_size)} | "
        f"window_size={tuple(config.window_size)} | "
        f"checkpointing={config.use_checkpoint}"
    )
    print(
        "  Split: GPU0 = Swin encoder + up0..up2 | "
        "GPU1 = c1/c2 + up3..up4 + reg_head + spatial_trans + loss"
    )
    print(f"{'=' * 78}", flush=True)

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        msg = (
            f"Skipped: requires 2 CUDA GPUs, found {n_gpus}. "
            "On the server, check CUDA_VISIBLE_DEVICES=0,1."
        )
        print(f"  >>> {msg}", flush=True)
        return {
            "name": title,
            "status": "SKIPPED",
            "peaks": {},
            "elapsed": 0.0,
            "error": msg,
        }

    gpu_indices = [0, 1]
    _cleanup_cuda(gpu_indices)
    start_time = time.perf_counter()
    model = None
    optimizer = None
    handles: List[torch.utils.hooks.RemovableHandle] = []

    try:
        moving_cpu, fixed_cpu = _simulate_volume_pair(full_size=full_size)
        _log_step(
            label="1. simulated_read (CPU)",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"moving={tuple(moving_cpu.shape)} float32",
        )

        x_in = torch.cat((moving_cpu, fixed_cpu), dim=1).to("cuda:0")
        fixed_dec = fixed_cpu.to("cuda:1")
        _log_step(
            label="2. input_to_devices",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail="x_in->GPU0, fixed->GPU1",
        )

        model = ModelParallelTransMorph(
            config=config, dev_enc="cuda:0", dev_dec="cuda:1"
        )
        model.train()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        _log_step(
            label="3. model_to_devices",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"params={n_params:.2f}M",
        )

        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-4, amsgrad=True
        )
        similarity = nn.MSELoss()
        regularizer = losses.Grad3d(penalty="l2")

        handles = _register_stage_hooks(
            model=model, gpu_indices=gpu_indices, start_time=start_time
        )
        warped, flow = model(x_in)
        _remove_hooks(handles)
        handles = []
        _log_step(
            label="4. forward_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"flow={tuple(flow.shape)} on {flow.device}",
        )

        sim_loss = similarity(warped, fixed_dec)
        reg_loss = regularizer(flow, fixed_dec) * 0.02
        loss = sim_loss + reg_loss
        _log_step(
            label="5. loss_computed (GPU1)",
            start_time=start_time,
            gpu_indices=gpu_indices,
            detail=f"loss={loss.item():.5f}",
        )

        optimizer.zero_grad()
        loss.backward()
        _log_step(
            label="6. backward_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
        )

        optimizer.step()
        _log_step(
            label="7. optimizer_step_done",
            start_time=start_time,
            gpu_indices=gpu_indices,
        )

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
        _remove_hooks(handles)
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
    """Runs the selected memory benchmark tests."""
    args = parse_args()
    full_size = tuple(args.full_size)
    orig_window = tuple(args.orig_window_size)
    orcascore_img_size = tuple(args.orcascore_img_size)
    orcascore_window = tuple(args.orcascore_window_size)

    use_cuda = args.device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested (--device cuda) but no GPU is available. "
            "Use --device cpu for a local smoke test."
        )

    print("TransMorph GPU Memory Benchmark (batch_size = 1)")
    print(f"  PyTorch: {torch.__version__}")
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
        print("  Running in CPU smoke-test mode (VRAM stats disabled).")

    device_0 = torch.device("cuda:0" if use_cuda else "cpu")
    gpu_single = [0] if use_cuda else []
    results: List[dict] = []

    if 1 in args.tests:
        cfg_orig = configs.get_3DTransMorph_config()
        cfg_orig.img_size = full_size
        cfg_orig.window_size = orig_window
        cfg_orig.use_checkpoint = args.use_checkpointing
        results.append(
            _run_single_gpu_test(
                title="TEST 1: Original TransMorph (full resolution, 1 GPU)",
                config=cfg_orig,
                full_size=full_size,
                device=device_0,
                gpu_indices=gpu_single,
                simulate_val_warp=False,
            )
        )

    if 2 in args.tests:
        cfg_orca = configs.get_3DTransMorph_config()
        cfg_orca.full_size = full_size
        cfg_orca.img_size = orcascore_img_size
        cfg_orca.window_size = orcascore_window
        cfg_orca.use_checkpoint = args.use_checkpointing
        results.append(
            _run_single_gpu_test(
                title="TEST 2: OrCaScore TransMorph (downsampled, 1 GPU)",
                config=cfg_orca,
                full_size=full_size,
                device=device_0,
                gpu_indices=gpu_single,
                simulate_val_warp=not args.skip_val_warp,
            )
        )

    if 3 in args.tests:
        cfg_mp = configs.get_3DTransMorph_config()
        cfg_mp.img_size = full_size
        cfg_mp.window_size = orig_window
        cfg_mp.use_checkpoint = args.use_checkpointing
        results.append(
            _run_two_gpu_test(
                title=(
                    "TEST 3: Original TransMorph "
                    "(full resolution, 2 GPUs Model Parallel)"
                ),
                config=cfg_mp,
                full_size=full_size,
            )
        )

    _print_summary(results)


if __name__ == "__main__":
    main()
