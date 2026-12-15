"""Paper TAT with online frozen VGGT-L23 conditioning and sample-wise accumulation."""

import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import os
import pickle
import random
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from ema_pytorch import EMA
from torch.utils.data import DataLoader

from data.MedicalDataUniform import Train_Data, Test_Data, DataSampler
from data.common import transformData, dataIO
from evaluation.evaluation_metric import compute_measure
from loss.AutomaticWeightedLoss import AutomaticWeightedLoss
from model.TAT import TAT as PaperTAT
from model.TAT_VGGT_Z import FrozenVGGTFeatures, TATWithVGGTZ
from tools import set_seeds


ROOT = Path(__file__).resolve().parent
ARCHITECTURE = "tat_vggt_l23_online_518_pool16_gap2048_mlp_v1"
MODALITIES = ["PET", "CT", "MRI"]
STOP_REQUESTED = False
ACTIVE_OUTPUT_DIR = None


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_save(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def stop_after_update(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"Stop signal {signum}: finishing this optimizer update before saving.", flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT.parent.parent / "data")
    p.add_argument("--output-dir", type=Path, default=ROOT / "experiment/TAT_VGGT_L23_518_GAP")
    p.add_argument("--vggt-root", type=Path, default=ROOT / "third_party/vggt")
    p.add_argument("--vggt-checkpoint", type=Path, default=ROOT / "third_party/vggt_ckpt/model.pt")
    p.add_argument("--vggt-precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--steps", type=int, default=400000, help="Total optimizer updates")
    p.add_argument("--schedule-steps", type=int, default=400000)
    p.add_argument("--batch-per-task", type=int, default=1)
    p.add_argument("--accum-steps", type=int, default=4)
    p.add_argument("--forward-batch-size", type=int, default=None,
                   help="Actual simultaneous GPU batch; must divide the effective batch of 12")
    p.add_argument("--feature-batch-size", type=int, default=None,
                   help="Frozen-backbone images per call; restoration batch is unchanged")
    p.add_argument("--memory-budget-gib", type=float, default=20,
                   help="CUDA allocator cap, also limited to 85 percent of visible GPU memory")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--validate-every", type=int, default=1000)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--validation-per-task", type=int, default=16)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fresh", action="store_true", help="Refuse to resume an existing checkpoint")
    p.add_argument("--fork-from", type=Path, default=None,
                   help="Start a separate experiment from an explicitly selected parent checkpoint")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def build_sampler(args):
    loaders = []
    for modality in MODALITIES:
        dataset = Train_Data(str(args.data_root), modality_list=[modality], patch_size=128)
        if not len(dataset):
            raise RuntimeError(f"No training data for {modality}")
        print(f"DATA {modality}: {len(dataset)} training files, random crop 128x128", flush=True)
        loaders.append(DataLoader(
            dataset, batch_size=args.batch_per_task, shuffle=True, drop_last=True,
            num_workers=args.workers, pin_memory=True,
            persistent_workers=args.workers > 0,
        ))
    return DataSampler(loaders)


def independent_features(features, lq):
    # User requirement: a batch contains independent images, never multiple
    # images in a shared sequence. This guard also covers evaluation.
    if getattr(features, "sequence_length", 1) != 1:
        raise RuntimeError("Cross-image conditioning is disabled: sequence length must remain one")
    z = features(lq)
    expected = [lq.shape[0], 1, 3, 518, 518]
    if features.last_info.get("input_shape") != expected:
        raise AssertionError(f"Independent image input required: {features.last_info}")
    if features.last_info.get("cross_image_conditioning", False):
        raise AssertionError("Cross-image conditioning violates the experiment requirements")
    if z.requires_grad or tuple(z.shape) != (lq.shape[0], 2048, 16, 16):
        raise AssertionError("Unexpected independent per-image Z")
    return z


def check_restoration_architecture(model):
    reference = PaperTAT()
    old = {key: tuple(value.shape) for key, value in reference.state_dict().items()
           if not key.startswith("tren.")}
    new = {key: tuple(value.shape) for key, value in model.state_dict().items()
           if not key.startswith("tren.")}
    if old != new:
        raise AssertionError("Restoration parameters outside the Z branch differ from paper TAT")
    if len(model.latent) != 8:
        raise AssertionError("The eight original bottleneck blocks must be preserved")
    del reference
    return {"non_z_parameter_shapes_match_paper": True, "bottleneck_blocks": len(model.latent)}


@torch.no_grad()
def evaluate(model, features, args, iteration, test=False):
    model.eval()
    transform, io = transformData(), dataIO()
    totals = []
    by_modality = {}
    split = "test" if test else "validation"
    for modality in MODALITIES:
        dataset = Test_Data(
            str(args.data_root), modality_list=[modality],
            use_num=None if test else args.validation_per_task, target_folder=split,
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        values, rows = [], []
        image_dir = args.output_dir / ("test_result" if test else "Gimg") / modality
        image_dir.mkdir(parents=True, exist_ok=True)
        for lq, hq, mod, names in loader:
            lq = lq.float().cuda(non_blocking=True)
            prediction = model(lq, independent_features(features, lq))
            if prediction.shape != lq.shape or not torch.isfinite(prediction).all():
                raise AssertionError(f"Invalid {split} output for {modality}")
            prediction = transform.denormalize(prediction.float().cpu(), modality)
            hq = transform.denormalize(hq.float(), modality)
            prediction = transform.truncate_test(prediction, modality)
            hq = transform.truncate_test(hq, modality)
            measure = compute_measure(prediction, hq, data_range=hq.max() - hq.min())
            if not np.isfinite(measure).all():
                raise FloatingPointError(f"Non-finite {split} metrics for {modality}/{names[0]}")
            values.append(measure)
            totals.append(measure)
            rows.append({"NAME": names[0], "PSNR": measure[0], "SSIM": measure[1], "RMSE": measure[2]})
            io.save(prediction.numpy().squeeze(), str(image_dir / f"{names[0]}.nii"))
        if not values:
            raise RuntimeError(f"No {split} samples for {modality}")
        average = np.mean(values, axis=0).tolist()
        by_modality[modality] = dict(zip(["psnr", "ssim", "rmse"], average))
        by_modality[modality]["count"] = len(values)
        print(f"{split.upper()} step={iteration} {modality}: {by_modality[modality]}", flush=True)
        if test:
            import csv
            with (args.output_dir / "test_result" / f"{modality}_result.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["NAME", "PSNR", "SSIM", "RMSE"])
                writer.writeheader()
                writer.writerows(rows)
    average = dict(zip(["psnr", "ssim", "rmse"], np.mean(totals, axis=0).tolist()))
    result = {"iteration": iteration, "average": average, "by_modality": by_modality}
    atomic_json(args.output_dir / f"{split}_latest.json", result)
    return result


def save_training(path, iteration, model, awl, optimizer, scheduler, ema, best, history, config):
    atomic_save(path, {
        "architecture": ARCHITECTURE, "iteration": iteration, "config": config,
        "Generator": model.state_dict(), "AWL": awl.state_dict(),
        "optimizer_G": optimizer.state_dict(), "lr_scheduler_G": scheduler.state_dict(),
        "model_ema": ema.state_dict(), "psnr_max": best, "history": history,
        "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
    })


def main():
    global ACTIVE_OUTPUT_DIR
    args = arguments()
    if min(args.steps, args.accum_steps, args.batch_per_task, args.schedule_steps) < 1:
        raise ValueError("Step and batch counts must be positive")
    effective_batch = len(MODALITIES) * args.batch_per_task * args.accum_steps
    if effective_batch != 12:
        raise ValueError(f"Paper effective batch must be 12, got {effective_batch}")
    if args.smoke and args.steps < 2:
        raise ValueError("Smoke validation needs two updates: original dynamic gates start at zero")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.output_dir / "training.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another trainer already owns this output directory")
    ACTIVE_OUTPUT_DIR = args.output_dir
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    (args.output_dir / "train.pid").write_text(str(os.getpid()))
    for name in ["Model", "Gimg"]:
        (args.output_dir / name).mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, stop_after_update)
    signal.signal(signal.SIGINT, stop_after_update)
    torch.set_num_threads(args.threads)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    if args.forward_batch_size is None:
        previous_config_path = args.output_dir / "config.json"
        previous_config = json.loads(previous_config_path.read_text()) if previous_config_path.exists() else {}
        args.forward_batch_size = previous_config.get("forward_batch_size", 1)
    if args.forward_batch_size < 1 or effective_batch % args.forward_batch_size:
        raise ValueError("Actual forward batch must be a positive divisor of 12")
    if args.feature_batch_size is None:
        path = args.output_dir / "config.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        args.feature_batch_size = previous.get("feature_batch_size", args.forward_batch_size)
    if (args.feature_batch_size < args.forward_batch_size or args.feature_batch_size > effective_batch
            or args.feature_batch_size % args.forward_batch_size):
        raise ValueError("Feature batch must be a restoration-batch multiple, no larger than effective batch")
    if args.memory_budget_gib <= 0:
        raise ValueError("Memory budget must be positive")
    total_cuda_memory = torch.cuda.mem_get_info()[1]
    memory_budget = min(args.memory_budget_gib * 1024**3, total_cuda_memory * 0.85)
    torch.cuda.set_per_process_memory_fraction(memory_budget / total_cuda_memory)
    if args.vggt_precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16; specify --vggt-precision fp32")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "architecture": ARCHITECTURE, "effective_batch": effective_batch, "seed": 42,
        "feature_backend": getattr(FrozenVGGTFeatures, "backend_name", "vggt"),
        "conditioning_policy": "independent_per_image",
        "cross_image_interaction": False, "group_sequence_length": 1,
        "sampling_rounds_per_update": args.accum_steps,
        "gradient_accumulation_steps": effective_batch // args.forward_batch_size,
        "backward_passes_per_update": effective_batch // args.forward_batch_size,
        "allocator_memory_budget_gib": memory_budget / 1024**3,
        "learning_rate": 2e-4, "betas": [0.9, 0.99], "weight_decay": 0.01,
        "eta_min": 1e-7, "ema_beta": 0.999, "patch_size": 128,
        "vggt_input": 518, "vggt_layer": 23, "spatial_z": [2048, 16, 16],
        "gap_vector_width": 2048, "vggt_training": False, "offline_cache": False,
        "source_paper_model_sha256": hashlib.sha256((ROOT / "model/TAT.py").read_bytes()).hexdigest(),
        "implementation_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in ["model/TAT_VGGT_Z.py", "train_vggt_z.py"]},
    })
    ckpt_path = args.output_dir / "Model/ckpt_latest.pth"
    if args.fresh and ckpt_path.exists():
        raise RuntimeError("--fresh output already contains a checkpoint; choose a new output directory")
    atomic_json(args.output_dir / "config.json", config)
    atomic_json(args.output_dir / "status.json", {"state": "initializing", "pid": os.getpid(), "iteration": 0})
    print(json.dumps(config, indent=2), flush=True)
    print("Loading frozen VGGT with strict checkpoint validation...", flush=True)
    features = FrozenVGGTFeatures(
        args.vggt_root, args.vggt_checkpoint, precision=args.vggt_precision,
    )
    frozen_versions = tuple(p._version for p in features.parameters())
    print(f"VGGT ready: {features.loaded_tensors} checkpoint tensors; all frozen; online 518x518", flush=True)
    set_seeds(42)
    model = TATWithVGGTZ()
    architecture_check = check_restoration_architecture(model)
    model.cuda()
    awl = AutomaticWeightedLoss(task_list=MODALITIES).cuda()
    ema = EMA(model, beta=0.999, update_after_step=0, update_every=1, move_ema_to_online_device=True)
    optimizer = torch.optim.AdamW([
        {"params": model.parameters()}, {"params": awl.parameters()},
    ], lr=2e-4, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.schedule_steps, eta_min=1e-7,
    )
    frozen_parameter_ids = {id(q) for q in features.parameters()}
    if any(id(p) in frozen_parameter_ids for group in optimizer.param_groups for p in group["params"]):
        raise AssertionError("Frozen VGGT parameters entered the optimizer")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TAT trainable parameters: {trainable:,}; original bottleneck: {len(model.latent)} blocks", flush=True)
    start, best, history = 0, float("-inf"), []
    resume_path = ckpt_path if ckpt_path.exists() else args.fork_from
    is_fork = resume_path is not None and not ckpt_path.exists()
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state.get("architecture") != ARCHITECTURE and not (
            is_fork and state.get("architecture") == "tat_vggt_l23_online_518_pool16_gap2048_mlp_v1"
        ):
            raise RuntimeError("Refusing to resume an incompatible experiment checkpoint")
        if (state["config"].get("group_sequence_length", 1) != 1
                or state["config"].get("cross_image_interaction", False)):
            raise RuntimeError("A cross-image checkpoint cannot initialize the independent-image baseline")
        resume_keys = ["effective_batch", "schedule_steps", "vggt_precision"]
        if not is_fork:
            resume_keys.append("vggt_checkpoint")
        for key in resume_keys:
            if state["config"].get(key) != config.get(key):
                raise RuntimeError(f"Resume configuration differs: {key}")
        model.load_state_dict(state["Generator"], strict=True)
        awl.load_state_dict(state["AWL"], strict=True)
        optimizer.load_state_dict(state["optimizer_G"])
        scheduler.load_state_dict(state["lr_scheduler_G"])
        ema.load_state_dict(state["model_ema"], strict=True)
        start, best, history = state["iteration"], state["psnr_max"], state["history"]
        if is_fork:
            config["parent_checkpoint"] = str(resume_path)
            config["parent_architecture"] = state["architecture"]
            config["parent_iteration"] = start
            best, history = float("-inf"), []
            atomic_json(args.output_dir / "config.json", config)
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"])
        torch.cuda.set_rng_state_all(state["rng_cuda"])
        del state
        print(f"{'FORKED' if is_fork else 'RESUMED'} optimizer update {start}", flush=True)
    if args.eval_only:
        best_path = args.output_dir / "Model/Generator_best.pth"
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
        evaluate(model, features, args, start, test=True)
        return
    sampler = build_sampler(args)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    last_loss, last_seconds, gradient_check = None, None, {}
    durations = collections.deque(maxlen=20)
    executed_stages = collections.Counter()
    handles = []
    if args.smoke:
        for name in ["latent", "decoder_level3", "decoder_level2", "decoder_level1", "refinement"]:
            handles.append(getattr(model, name).register_forward_hook(
                lambda module, inputs, output, name=name: executed_stages.update([name])))
    for iteration in range(start + 1, args.steps + 1):
        begin = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        sample_count = collections.Counter()
        # Collect precisely the same per-task sample count before dividing it
        # into actual GPU batches. Batch is independent of VGGT sequence length.
        sampled = [next(sampler) for _ in range(args.accum_steps)]
        lq_batch = torch.cat([item[0].float() for item in sampled]).pin_memory()
        hq_batch = torch.cat([item[1].float() for item in sampled]).pin_memory()
        modalities = [mod for item in sampled for mod in item[2]]
        del sampled
        if len(modalities) != effective_batch:
            raise AssertionError("Incorrect effective sample count")
        prefetched_z = None
        feature_call_shapes = []
        if args.feature_batch_size > args.forward_batch_size:
            parts = []
            for start_feature in range(0, effective_batch, args.feature_batch_size):
                feature_lq = lq_batch[start_feature:start_feature + args.feature_batch_size].cuda(non_blocking=True)
                parts.append(independent_features(features, feature_lq))
                feature_call_shapes.append(list(features.last_info["input_shape"]))
                del feature_lq
            prefetched_z = torch.cat(parts)
            del parts
            if prefetched_z.requires_grad or prefetched_z.shape != (effective_batch, 2048, 16, 16):
                raise AssertionError("Invalid online prefetched conditioning features")
        for first in range(0, effective_batch, args.forward_batch_size):
            last = first + args.forward_batch_size
            chunk_modalities = modalities[first:last]
            chunk_size = len(chunk_modalities)
            lq = lq_batch[first:last].cuda(non_blocking=True)
            hq = hq_batch[first:last].cuda(non_blocking=True)
            if prefetched_z is None:
                z = independent_features(features, lq)
                feature_call_shapes.append(list(features.last_info["input_shape"]))
            else:
                z = prefetched_z[first:last]
            prediction = model(lq, z)
            if prediction.shape != lq.shape:
                raise AssertionError("Restoration output shape changed")
            loss = awl(lq, hq, prediction, chunk_modalities)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at optimizer update {iteration}")
            # AWL returns the mean over this chunk: weight it by chunk_size/12.
            (loss * (chunk_size / effective_batch)).backward()
            loss_sum += loss.item() * chunk_size
            sample_count.update(chunk_modalities)
            del lq, hq, z, prediction, loss
        del lq_batch, hq_batch, modalities, prefetched_z
        if dict(sample_count) != {mod: 4 for mod in MODALITIES}:
            raise AssertionError(f"Incorrect per-update modality balance: {sample_count}")
        if args.smoke:
            for name, parameter in model.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise AssertionError(f"Missing or non-finite training gradient: {name}")
            for name, parameter in awl.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise AssertionError(f"Missing or non-finite loss-balancing gradient: {name}")
            for name in ["kernel_level1_ffn", "kernel_level1_attn", "kernel_level2_ffn", "kernel_level2_attn",
                         "kernel_level3_ffn", "kernel_level3_attn", "kernel_latent_ffn", "kernel_latent_attn"]:
                norm = getattr(model.tren, name)[0].weight.grad.norm().item()
                # Paper lambda_dw gates are initialized to zero. Their first update
                # opens the conditioning path; kernel-head gradients start on update 2.
                if norm <= 0 and iteration > 1:
                    raise AssertionError(f"No Z-conditioning gradient in {name}")
                gradient_check[name] = norm
            if any(p.grad is not None or p.requires_grad for p in features.parameters()):
                raise AssertionError("Frozen VGGT received a gradient")
            if tuple(p._version for p in features.parameters()) != frozen_versions:
                raise AssertionError("Frozen VGGT parameters changed")
            if features.training or features.aggregator.training:
                raise AssertionError("Frozen VGGT entered training mode")
        optimizer.step()
        ema.update()
        scheduler.step()
        torch.cuda.synchronize()
        last_seconds = time.monotonic() - begin
        durations.append(last_seconds)
        last_loss = loss_sum / effective_batch
        status = {
            "state": "running", "pid": os.getpid(), "iteration": iteration,
            "target_iterations": args.steps, "loss": last_loss,
            "seconds_per_update": last_seconds, "mean_seconds_per_update": sum(durations) / len(durations),
            "estimated_remaining_days": (args.steps - iteration) * sum(durations) / len(durations) / 86400,
            "learning_rate": scheduler.get_last_lr()[0], "samples_per_update": dict(sample_count),
            "conditioning_policy": "independent_per_image",
            "cross_image_interaction": False,
            "actual_forward_batch": args.forward_batch_size,
            "feature_batch_size": args.feature_batch_size,
            "feature_call_shapes": feature_call_shapes,
            "backward_passes_per_update": effective_batch // args.forward_batch_size,
            "allocator_memory_budget_gib": memory_budget / 1024**3,
            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 1024**3,
            "features": features.last_info, "updated_at": datetime.datetime.now().isoformat(),
        }
        atomic_json(args.output_dir / "status.json", status)
        if iteration == start + 1 or iteration % args.log_every == 0:
            print("TRAIN " + json.dumps(status), flush=True)
        do_validation = iteration % args.validate_every == 0 or (args.smoke and iteration == args.steps)
        if do_validation:
            for handle in handles:
                handle.remove()
            handles.clear()
            validation = evaluate(ema.ema_model, features, args, iteration)
            history.append(validation)
            if validation["average"]["psnr"] >= best:
                best = validation["average"]["psnr"]
                atomic_save(args.output_dir / "Model/Generator_best.pth", ema.ema_model.state_dict())
                atomic_json(args.output_dir / "best.json", validation)
            with (args.output_dir / "evaluationLoss.bin").open("wb") as stream:
                pickle.dump({"eval_metrics": {key: [item["average"][key] for item in history]
                                             for key in ["psnr", "ssim", "rmse"]}}, stream)
        if iteration == start + 1 or iteration % args.checkpoint_every == 0 or do_validation or STOP_REQUESTED or iteration == args.steps:
            print(f"CHECKPOINT saving update {iteration}", flush=True)
            save_training(ckpt_path, iteration, model, awl, optimizer, scheduler, ema, best, history, config)
            print(f"CHECKPOINT saved update {iteration}", flush=True)
        if STOP_REQUESTED:
            status["state"] = "stopped_after_checkpoint"
            atomic_json(args.output_dir / "status.json", status)
            return
    if args.smoke:
        report = {
            "passed": True, "optimizer_updates": args.steps - start,
            "effective_batch": effective_batch, "per_task_samples_per_update": 4,
            "conditioning_policy": "independent_per_image",
            "cross_image_interaction": False,
            "actual_forward_batch": args.forward_batch_size,
            "feature_batch_size": args.feature_batch_size,
            "feature_call_shapes": feature_call_shapes,
            "backward_passes_per_update": effective_batch // args.forward_batch_size,
            "allocator_memory_budget_gib": memory_budget / 1024**3,
            "last_loss": last_loss, "last_update_seconds": last_seconds,
            "vggt_frozen_and_unchanged": True, "vggt_excluded_from_optimizer_and_ema": True,
            "features": status["features"], "validation_features": features.last_info,
            "kernel_head_gradient_norms": gradient_check,
            "executed_training_stages": dict(executed_stages),
            "architecture": architecture_check, "trainable_parameters": trainable,
            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 1024**3,
            "validation": history[-1] if history else None,
            "checkpoint_bytes": ckpt_path.stat().st_size,
        }
        atomic_json(args.output_dir / "smoke_report.json", report)
        print("SMOKE PASSED " + json.dumps(report), flush=True)
    elif args.steps == args.schedule_steps:
        model.load_state_dict(torch.load(args.output_dir / "Model/Generator_best.pth",
                                        map_location="cpu", weights_only=True), strict=True)
        evaluate(model, features, args, args.steps, test=True)
    atomic_json(args.output_dir / "status.json", {
        "state": "smoke_passed" if args.smoke else "completed",
        "iteration": args.steps, "pid": os.getpid(), "loss": last_loss,
    })


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if ACTIVE_OUTPUT_DIR is not None and ACTIVE_OUTPUT_DIR.exists():
            status_path = ACTIVE_OUTPUT_DIR / "status.json"
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            status.update({"state": "failed", "error": str(error), "traceback": traceback.format_exc()})
            atomic_json(status_path, status)
        raise
