#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible runtime benchmark for the uploaded MyNetwork / HGXLSM project.

This script follows the user's supplied inference/efficiency code:
  - network.MyNetwork
  - dataLoader.Dataloader_Eval
  - utils.consistency.Binarization / RemoveSmallArea
  - batch_size = 1
  - paired images are read from <data-root>/<dataset>/sourceA and sourceB
  - model output is used as the decision map, then source pixels are fused.

Four reviewer-requested stages:
  1. hypergraph_construction:
       dynamic padding + tiling + tile encoder + rule/similarity hypergraph build
  2. hypergraph_traversal:
       HypergraphScanning.forward (NetworkX projection, connectivity repair,
       DFS/SARW sequence generation and feature gathering)
  3. neural_network_inference:
       remaining MyNetwork forward time after subtracting stages 1, 2 and IDWT
  4. reconstruction:
       AdaptiveFrequencyReconstruction (IDWT) + decision-map cleanup +
       CPU conversion + pixel-wise reconstruction of the fused image

Important:
  - Image loading and cv2.imwrite are outside the measured compute intervals.
  - CPU->GPU input transfer is outside model timing, matching the supplied code's
    timing start after input_A/input_B have been moved to the model device.
  - Stage measurements use synchronized wall-clock timing because traversal
    contains CPU-side NetworkX work as well as CUDA work.
  - THOP FLOPs profiling is outside timed intervals and cached by input shape.
  - The default tile_size remains the trained model's configured tile_size (16).
    Scalability is measured by changing input resolution, not by silently
    changing the trained model's tile-size hyperparameter.
"""

import argparse
import csv
import importlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SUPPORTED_DATASETS = {
    "Lytro", "MFFW", "MFI", "Grayscale", "Savic",
    "HBU-CVMDSP", "HRMFF", "LowLight",
}

STAGE_NAMES = (
    "hypergraph_construction",
    "hypergraph_traversal",
    "neural_network_inference",
    "reconstruction",
)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            # Compatibility with older PyTorch releases.
            torch.use_deterministic_algorithms(True)


class StageProfiler:
    """Synchronized wall-clock timer for the actual functions in XLSTM.py."""

    def __init__(self, device):
        self.device = device
        self.active = False
        self.values = {name: 0.0 for name in STAGE_NAMES}
        self._originals = []

    def reset(self):
        self.values = {name: 0.0 for name in STAGE_NAMES}

    def add(self, stage, elapsed_ms):
        if self.active:
            self.values[stage] += float(elapsed_ms)

    def wrap(self, owner, attr_name, stage):
        original = getattr(owner, attr_name)

        def timed(*args, **kwargs):
            if not self.active:
                return original(*args, **kwargs)
            synchronize(self.device)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                synchronize(self.device)
                self.add(stage, (time.perf_counter() - start) * 1000.0)

        setattr(owner, attr_name, timed)
        self._originals.append((owner, attr_name, original))

    def install(self, model, xlstm_module):
        # Stage 1: image padding/tiling, tile encoding and both incidence builders.
        hgnn = getattr(model, "hgnn", None)
        if hgnn is None:
            raise AttributeError("MyNetwork has no .hgnn module; this benchmark expects the uploaded network.py.")
        self.wrap(xlstm_module, "dynamic_pad_img", "hypergraph_construction")
        self.wrap(xlstm_module, "img2tile", "hypergraph_construction")
        self.wrap(hgnn.tile_encoder, "forward", "hypergraph_construction")
        self.wrap(hgnn.hypergraph_builder, "build_rule_adjacency", "hypergraph_construction")
        self.wrap(hgnn.hypergraph_builder, "build_similarity_adjacency", "hypergraph_construction")

        # Stage 2: both rule- and similarity-hypergraph scanners in every block.
        for block in hgnn.hgxlstm_layers:
            self.wrap(block.hypergraph_scanning_rule, "forward", "hypergraph_traversal")
            self.wrap(block.hypergraph_scanning_sim, "forward", "hypergraph_traversal")

        # IDWT / inverse-wavelet feature reconstruction inside MyNetwork.
        if not hasattr(model, "frRe"):
            raise AttributeError("MyNetwork has no .frRe module; cannot time IDWT reconstruction.")
        self.wrap(model.frRe, "forward", "reconstruction")

    def restore(self):
        for owner, attr_name, original in reversed(self._originals):
            setattr(owner, attr_name, original)
        self._originals.clear()


def remove_diagnostic_hooks(model):
    """Remove the uploaded network.py's forward_hook NaN/debug checks for timing."""
    removed = 0
    for module in model.modules():
        for hook_id, hook_fn in list(module._forward_hooks.items()):
            if getattr(hook_fn, "__name__", "") == "forward_hook":
                module._forward_hooks.pop(hook_id)
                removed += 1
    return removed


def load_project(project_root, weights, requested_device):
    project_root = Path(project_root).resolve()
    if not project_root.is_dir():
        raise FileNotFoundError(f"Project root not found: {project_root}")
    os.chdir(project_root)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # These import paths match the supplied inference code exactly.
    network_module = importlib.import_module("network")
    xlstm_module = importlib.import_module("XLSTM")
    data_module = importlib.import_module("dataLoader")
    consistency_module = importlib.import_module("utils.consistency")
    cuda_module = importlib.import_module("utils.cuda_chk")

    if requested_device:
        device = torch.device(requested_device)
    else:
        device = torch.device(cuda_module.GPUorCPU().DEVICE)

    # XLSTM.py allocates tensors using its module-level `device`.
    xlstm_module.device = device
    if hasattr(network_module, "DEVICE"):
        network_module.DEVICE = device

    model = network_module.MyNetwork().to(device)

    try:
        checkpoint = torch.load(weights, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(weights, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
        checkpoint = checkpoint["model"]

    if isinstance(checkpoint, dict) and checkpoint and all(k.startswith("module.") for k in checkpoint):
        checkpoint = {k[len("module."):]: v for k, v in checkpoint.items()}

    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    removed_hooks = remove_diagnostic_hooks(model)

    n_params = sum(p.numel() for p in model.parameters())
    return model, data_module, consistency_module, device, n_params, removed_hooks


def discover_pairs(data_root, dataset_name):
    dataset_dir = Path(data_root) / dataset_name
    a_dir, b_dir = dataset_dir / "sourceA", dataset_dir / "sourceB"
    if not a_dir.is_dir() or not b_dir.is_dir():
        raise FileNotFoundError(
            f"{dataset_name}: expected folders {a_dir} and {b_dir}. "
            "The directory names must be sourceA and sourceB."
        )
    files_a = sorted(p for p in a_dir.glob("*") if p.is_file())
    files_b = sorted(p for p in b_dir.glob("*") if p.is_file())
    if not files_a or not files_b:
        raise RuntimeError(f"{dataset_name}: no files found in sourceA/sourceB.")
    if len(files_a) != len(files_b):
        raise RuntimeError(
            f"{dataset_name}: sourceA has {len(files_a)} files but sourceB has {len(files_b)}."
        )
    return files_a, files_b


def make_loader(files_a, files_b, data_module):
    dataset = data_module.Dataloader_Eval(
        [str(p) for p in files_a], [str(p) for p in files_b]
    )
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


def load_source_images(path_a, path_b):
    image_a = cv2.imread(str(path_a), cv2.IMREAD_COLOR)
    image_b = cv2.imread(str(path_b), cv2.IMREAD_COLOR)
    if image_a is None or image_b is None:
        raise RuntimeError(f"OpenCV could not read image pair: {path_a} | {path_b}")
    if image_a.shape != image_b.shape:
        raise RuntimeError(f"Source image dimensions differ: A={image_a.shape}, B={image_b.shape}")
    return image_a, image_b


def pair_to_device(batch, device):
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise TypeError("Dataloader_Eval must return (image_A, image_B).")
    a, b = batch[0], batch[1]
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        raise TypeError("Dataloader_Eval must return torch tensors.")
    if a.shape[0] != 1 or b.shape[0] != 1:
        raise ValueError("This benchmark follows the supplied batch_size=1 protocol.")
    # Deliberately outside the timed model-forward interval, matching the supplied code.
    return a.to(device), b.to(device)


def decision_and_reconstruct(prediction, image_a, image_b, consistency_module, threshold, device):
    """Exact inference-style output processing, timed separately from model.forward."""
    synchronize(device)
    t0 = time.perf_counter()

    decision = consistency_module.Binarization(prediction)
    if threshold != 0:
        decision = consistency_module.RemoveSmallArea(
            img_tensor=decision, threshold=threshold
        )

    # Match the supplied inference code: CHW -> HWC.
    decision_chw = decision[0]
    decision_hwc = torch.einsum("c h w -> h w c", decision_chw)
    decision_np = decision_hwc.detach().cpu().numpy()

    if decision_np.shape[:2] != image_a.shape[:2]:
        raise RuntimeError(
            "Decision-map and source-image dimensions differ: "
            f"decision={decision_np.shape}, source={image_a.shape}. "
            "Check Dataloader_Eval for resize/crop operations."
        )

    fused = (
        image_a.astype(np.float32) * decision_np
        + image_b.astype(np.float32) * (1.0 - decision_np)
    )
    fused = np.clip(fused, 0, 255).astype(np.uint8)

    synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, decision_np, fused


def get_shape_counts(height, width, tile_size, top_k):
    grid_h = int(math.ceil(height / tile_size))
    grid_w = int(math.ceil(width / tile_size))
    nodes = grid_h * grid_w
    # Four-neighbour, undirected grid: each horizontal/vertical adjacency is one edge.
    e_rule = grid_h * (grid_w - 1) + (grid_h - 1) * grid_w
    # Current build_similarity_adjacency creates one similarity hyperedge per node.
    e_sim = nodes
    return {
        "grid_h": grid_h,
        "grid_w": grid_w,
        "num_nodes_per_source_N": nodes,
        "num_rule_hyperedges_per_source_Erule": e_rule,
        "num_similarity_hyperedges_per_source_Esim": e_sim,
        "num_hyperedges_per_source_E": e_rule + e_sim,
        "num_nodes_two_sources": 2 * nodes,
        "num_hyperedges_two_sources": 2 * (e_rule + e_sim),
        "tile_size": tile_size,
        "top_k": top_k,
    }


def profile_flops_once(model, a, b, device, cache):
    key = (tuple(a.shape), tuple(b.shape))
    if key in cache:
        return cache[key], ""
    try:
        from thop import profile
        dummy_a = torch.zeros_like(a)
        dummy_b = torch.zeros_like(b)
        model.eval()
        synchronize(device)
        with torch.inference_mode():
            ops, _ = profile(model, inputs=(dummy_a, dummy_b), verbose=False)
        synchronize(device)
        value = float(ops) / 1e9
        cache[key] = value
        del dummy_a, dummy_b
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return value, ""
    except Exception as exc:
        # THOP support for custom graph/scan operators can vary by version.
        return float("nan"), f"{type(exc).__name__}: {exc}"


def one_pair_repeated(
    model, profiler, consistency_module, device, batch, image_a, image_b,
    threshold, warmup, repeats, seed, memory_enabled=True
):
    a, b = pair_to_device(batch, device)

    # Warm-up is repeated on this actual input shape; not counted in raw measurements.
    profiler.active = False
    with torch.inference_mode():
        for warm_idx in range(warmup):
            seed_everything(seed + warm_idx)
            _ = model(a, b)
            synchronize(device)

    samples = []
    for repeat_idx in range(repeats):
        seed_everything(seed + 10000 + repeat_idx)
        profiler.reset()
        profiler.active = True

        synchronize(device)
        if device.type == "cuda" and memory_enabled:
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            prediction = model(a, b)
        synchronize(device)
        model_forward_ms = (time.perf_counter() - t0) * 1000.0

        # Keep the IDWT time separate before adding the final output reconstruction.
        idwt_reconstruction_ms = profiler.values["reconstruction"]
        post_ms, decision_np, fused = decision_and_reconstruct(
            prediction, image_a, image_b, consistency_module, threshold, device
        )

        peak_memory_mib = float("nan")
        if device.type == "cuda" and memory_enabled:
            synchronize(device)
            peak_memory_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

        profiler.active = False
        construction_ms = profiler.values["hypergraph_construction"]
        traversal_ms = profiler.values["hypergraph_traversal"]
        # Residual within MyNetwork.forward: HGCN, xLSTM, frequency branch,
        # decoder, decision head, etc., excluding measured construction/traversal/IDWT.
        neural_ms = model_forward_ms - construction_ms - traversal_ms - idwt_reconstruction_ms
        if neural_ms < -0.05:
            raise RuntimeError(
                "Stage timers exceed total model time. Check instrumentation or nested timers: "
                f"model={model_forward_ms:.3f}, construction={construction_ms:.3f}, "
                f"traversal={traversal_ms:.3f}, IDWT={idwt_reconstruction_ms:.3f} ms."
            )
        neural_ms = max(0.0, neural_ms)
        reconstruction_ms = idwt_reconstruction_ms + post_ms

        samples.append({
            "stage_hypergraph_construction_ms": construction_ms,
            "stage_hypergraph_traversal_ms": traversal_ms,
            "stage_neural_network_inference_ms": neural_ms,
            "stage_reconstruction_ms": reconstruction_ms,
            "idwt_feature_reconstruction_ms": idwt_reconstruction_ms,
            "decision_map_and_pixel_fusion_ms": post_ms,
            "model_forward_ms": model_forward_ms,
            "compute_end_to_end_ms": model_forward_ms + post_ms,
            "peak_gpu_memory_mib": peak_memory_mib,
        })

    # Save the last repetition's result only after timing has ended.
    return samples, decision_np, fused, a, b


def stats(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {k: float("nan") for k in ("mean", "std", "median", "p95", "min", "max")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def append_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a" if exists else "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def summarize_pair(dataset, pair_id, image_name, height, width, shape_info, samples, flops_g):
    row = {
        "dataset": dataset,
        "pair_id": pair_id,
        "image": image_name,
        "height": height,
        "width": width,
        **shape_info,
        "flops_g": flops_g,
        "repetitions": len(samples),
    }
    for metric in samples[0].keys():
        values = [s[metric] for s in samples]
        for stat_name, stat_value in stats(values).items():
            row[f"{metric}_{stat_name}"] = stat_value
    total = row["compute_end_to_end_ms_mean"]
    for stage in STAGE_NAMES:
        mean_value = row[f"stage_{stage}_ms_mean"]
        row[f"stage_{stage}_percentage"] = (
            100.0 * mean_value / total if total > 0 else float("nan")
        )
    return row


def resize_batch(a, b, scale):
    h, w = a.shape[-2:]
    new_h = max(16, int(round(h * scale)))
    new_w = max(16, int(round(w * scale)))
    a2 = F.interpolate(a, size=(new_h, new_w), mode="bilinear", align_corners=False)
    b2 = F.interpolate(b, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return a2, b2, new_h, new_w


def main():
    parser = argparse.ArgumentParser(
        description="Repeatable stage-wise benchmark for the supplied hypergraph image-fusion code."
    )
    parser.add_argument("--project-root", default=".", help="Folder containing network.py, XLSTM.py, dataLoader.py and utils/")
    parser.add_argument("--weights", required=True, help="Checkpoint used by your normal inference.")
    parser.add_argument("--data-root", default="./Datasets/Eval")
    parser.add_argument("--dataset-names", nargs="+", default=["Lytro"],
                        help="One or more dataset folder names, e.g. Lytro MFFW MFI.")
    parser.add_argument("--output-dir", default="./runtime_results_v2")
    parser.add_argument("--device", default=None, help="cuda or cpu; default follows utils.cuda_chk.GPUorCPU().DEVICE")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up forwards per image pair.")
    parser.add_argument("--repeats", type=int, default=30, help="Measured forwards per image pair.")
    parser.add_argument("--max-pairs", type=int, default=0, help="0 means all pairs; use a small number for a smoke test.")
    parser.add_argument("--threshold", type=float, default=0.0015,
                        help="Use the threshold of the supplied eval/inference configuration.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-results", action="store_true",
                        help="Save decision maps and fused images once per pair; saving is outside timed intervals.")
    parser.add_argument("--scaling", action="store_true",
                        help="Run controlled resolution scaling on the first pair of each selected dataset.")
    parser.add_argument("--scales", nargs="+", type=float, default=[0.5, 0.75, 1.0, 1.25])
    parser.add_argument("--no-deterministic", action="store_true",
                        help="Disable deterministic-algorithm settings (seed is still applied).")
    args = parser.parse_args()

    if args.warmup < 1 or args.repeats < 2:
        raise ValueError("Use warmup >= 1 and repeats >= 2.")
    if any(s <= 0 for s in args.scales):
        raise ValueError("--scales must all be positive.")

    seed_everything(args.seed, deterministic=not args.no_deterministic)
    model, data_module, consistency_module, device, n_params, removed_hooks = load_project(
        args.project_root, args.weights, args.device
    )
    profiler = StageProfiler(device)
    profiler.install(model, importlib.import_module("XLSTM"))

    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    raw_path = output_root / "runtime_raw.csv"
    summary_path = output_root / "runtime_summary.csv"
    # Start a clean run rather than accidentally appending to stale results.
    for stale in (raw_path, summary_path, output_root / "scaling_raw.csv", output_root / "scaling_summary.csv"):
        if stale.exists():
            stale.unlink()

    flops_cache = {}
    all_summary = []
    metadata = {
        "checkpoint": str(Path(args.weights).resolve()),
        "project_root": str(Path(args.project_root).resolve()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "parameter_count": n_params,
        "parameter_count_million": n_params / 1e6,
        "dataset_names": args.dataset_names,
        "warmup_forwards_per_pair": args.warmup,
        "measured_repetitions_per_pair": args.repeats,
        "batch_size": 1,
        "random_seed": args.seed,
        "deterministic_algorithms": not args.no_deterministic,
        "tile_size_from_model_config": int(model.hgnn.tile_size),
        "top_k_from_model_config": int(model.hgnn.config.top_k),
        "diagnostic_forward_hooks_removed": removed_hooks,
        "timing_protocol": (
            "time.perf_counter synchronized with torch.cuda.synchronize before/after "
            "model and each instrumented stage; CPU-side NetworkX time is included."
        ),
        "excluded_from_compute_timing": [
            "DataLoader iteration and CPU-to-device input transfer",
            "cv2.imread source image loading",
            "cv2.imwrite output saving (if --save-results is enabled)",
            "THOP FLOPs profiling",
        ],
        "stage_definitions": {
            "hypergraph_construction": "dynamic_pad_img + img2tile + TileEncoder.forward + HypergraphBuilder.build_rule_adjacency + build_similarity_adjacency, summed over both source images",
            "hypergraph_traversal": "all HypergraphScanning.forward calls for rule/sim branches and all HGXLSM blocks, including NetworkX projection, connectivity repair, DFS/SARW and sequence feature gathering",
            "neural_network_inference": "MyNetwork.forward wall time minus measured hypergraph construction, traversal and IDWT; includes message passing, xLSTM, frequency processing other than IDWT, decoder and decision head",
            "reconstruction": "AdaptiveFrequencyReconstruction IDWT time plus Binarization/RemoveSmallArea, decision-map CPU conversion and pixel-wise source-image reconstruction",
        },
        "flops_method": "THOP profile(model, inputs=(A,B)), one profile per distinct input tensor shape, outside timed intervals; NaN if unsupported.",
        "memory_method": "torch.cuda.max_memory_allocated after reset_peak_memory_stats, includes live model/input allocations plus inference activations; MiB.",
        "node_edge_definition": "Per source image: N=ceil(H/tile_size)*ceil(W/tile_size); E_rule=grid_h*(grid_w-1)+(grid_h-1)*grid_w; E_sim=N; two source images are also reported as 2N and 2E.",
    }

    try:
        for dataset_name in args.dataset_names:
            if dataset_name not in SUPPORTED_DATASETS:
                raise ValueError(
                    f"Dataset '{dataset_name}' is not listed in the supplied benchmark code. "
                    f"Supported names: {sorted(SUPPORTED_DATASETS)}"
                )
            files_a, files_b = discover_pairs(args.data_root, dataset_name)
            if args.max_pairs > 0:
                files_a, files_b = files_a[:args.max_pairs], files_b[:args.max_pairs]
            loader = make_loader(files_a, files_b, data_module)
            print(f"\n=== Dataset: {dataset_name} | pairs: {len(files_a)} ===")

            for pair_index, (batch, path_a, path_b) in enumerate(zip(loader, files_a, files_b), start=1):
                image_a, image_b = load_source_images(path_a, path_b)
                h, w = image_a.shape[:2]
                print(f"[{dataset_name} {pair_index}/{len(files_a)}] {path_a.name} | {w}x{h}")

                samples, decision_np, fused, a_device, b_device = one_pair_repeated(
                    model, profiler, consistency_module, device, batch,
                    image_a, image_b, args.threshold, args.warmup, args.repeats,
                    args.seed + pair_index * 100000 + sum(map(ord, dataset_name)),
                )

                shape_info = get_shape_counts(
                    h, w, int(model.hgnn.tile_size), int(model.hgnn.config.top_k)
                )
                flops_g, flops_error = profile_flops_once(
                    model, a_device, b_device, device, flops_cache
                )

                raw_rows = []
                for rep_idx, sample in enumerate(samples, start=1):
                    raw_rows.append({
                        "dataset": dataset_name,
                        "pair_id": pair_index,
                        "repeat": rep_idx,
                        "image": path_a.name,
                        "height": h,
                        "width": w,
                        **shape_info,
                        "flops_g": flops_g,
                        "device": str(device),
                        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                        **sample,
                    })
                append_csv(raw_path, raw_rows)
                summary = summarize_pair(dataset_name, pair_index, path_a.name, h, w, shape_info, samples, flops_g)
                summary["flops_error"] = flops_error
                all_summary.append(summary)
                append_csv(summary_path, [summary])

                if args.save_results:
                    result_dir = output_root / "fused_results" / dataset_name
                    result_dir.mkdir(parents=True, exist_ok=True)
                    stem = path_a.stem
                    cv2.imwrite(str(result_dir / f"{stem}_decision.png"),
                                np.clip(decision_np.squeeze(-1) * 255.0, 0, 255).astype(np.uint8))
                    cv2.imwrite(str(result_dir / f"{stem}_fused.png"), fused)

                print(
                    f"  N={shape_info['num_nodes_per_source_N']}, "
                    f"E={shape_info['num_hyperedges_per_source_E']} per source | "
                    f"mean={summary['compute_end_to_end_ms_mean']:.3f} ms | "
                    f"construction={summary['stage_hypergraph_construction_ms_mean']:.3f} ms | "
                    f"traversal={summary['stage_hypergraph_traversal_ms_mean']:.3f} ms | "
                    f"NN={summary['stage_neural_network_inference_ms_mean']:.3f} ms | "
                    f"reconstruction={summary['stage_reconstruction_ms_mean']:.3f} ms"
                )

            # Optional controlled input-resolution scaling: keep the trained tile_size fixed.
            if args.scaling:
                batch0 = next(iter(make_loader([files_a[0]], [files_b[0]], data_module)))
                base_a, base_b = pair_to_device(batch0, device)
                source_a, source_b = load_source_images(files_a[0], files_b[0])
                scale_raw = []
                scale_summary = []
                for scale in args.scales:
                    a_scaled, b_scaled, new_h, new_w = resize_batch(base_a, base_b, scale)
                    # Resize source RGB images only for the output reconstruction stage.
                    src_a = cv2.resize(source_a, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    src_b = cv2.resize(source_b, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    scaled_batch = (a_scaled, b_scaled)
                    print(f"[Scaling {dataset_name}] scale={scale:g}, input={new_w}x{new_h}")
                    samples, _, _, _, _ = one_pair_repeated(
                        model, profiler, consistency_module, device, scaled_batch,
                        src_a, src_b, args.threshold, args.warmup,
                        max(10, args.repeats // 2),
                        args.seed + 800000 + int(scale * 1000) + pair_index,
                    )
                    shape_info = get_shape_counts(
                        new_h, new_w, int(model.hgnn.tile_size), int(model.hgnn.config.top_k)
                    )
                    for rep_idx, sample in enumerate(samples, start=1):
                        scale_raw.append({
                            "dataset": dataset_name,
                            "scale": scale,
                            "repeat": rep_idx,
                            "height": new_h,
                            "width": new_w,
                            **shape_info,
                            **sample,
                        })
                    srow = {
                        "dataset": dataset_name,
                        "scale": scale,
                        "height": new_h,
                        "width": new_w,
                        **shape_info,
                        "repetitions": len(samples),
                    }
                    for metric in samples[0]:
                        for stat_name, stat_value in stats([s[metric] for s in samples]).items():
                            srow[f"{metric}_{stat_name}"] = stat_value
                    scale_summary.append(srow)
                append_csv(output_root / "scaling_raw.csv", scale_raw)
                append_csv(output_root / "scaling_summary.csv", scale_summary)

    finally:
        profiler.active = False
        profiler.restore()

    metadata["flops_cache"] = [
        {"input_shape_A": str(k[0]), "input_shape_B": str(k[1]), "flops_g": v}
        for k, v in flops_cache.items()
    ]
    (output_root / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nFinished. Results: {output_root}")
    print("  runtime_raw.csv")
    print("  runtime_summary.csv")
    if args.scaling:
        print("  scaling_raw.csv")
        print("  scaling_summary.csv")
    print("  experiment_metadata.json")


if __name__ == "__main__":
    main()
