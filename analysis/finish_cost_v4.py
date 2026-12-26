import argparse
import importlib.util
import inspect
import json
import math
import os
import runpy
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "logs/EvA_MC_COST_FINAL_V4"
DATASETS = ("APAVA", "ADFTD", "PTB", "PTB-XL")
EXTERNAL = ("TimesNet", "ModernTCN", "Medformer", "MedGNN", "MambaSL")
MODELS = EXTERNAL + ("TeCh", "EvA-MC")
SEED = 42


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )
    tmp.replace(path)


def load_old():
    p = ROOT / "analysis/efficiency_all_7x4.py"
    if not p.exists():
        raise FileNotFoundError(p)
    spec = importlib.util.spec_from_file_location("old_eff", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flops_worker(a):
    import torch
    from torch import nn
    from torch.profiler import profile, ProfilerActivity
    from torch.utils.flop_counter import FlopCounterMode

    old = load_old()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    torch.set_num_threads(4)

    shape, x0, pad0, forward, params, official = old.prepare(a)
    x, pad = old.make_batch(x0, pad0, a.batch_size)

    g = torch.Generator(device="cpu")
    g.manual_seed(2026)
    xm, mask = official.apply_test_mask(x, 0.5, g)

    with torch.inference_mode():
        forward(xm, mask, pad)
        torch.cuda.synchronize()

    roots = []
    ids = set()

    for cell in forward.__closure__ or []:
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if isinstance(val, nn.Module) and id(val) not in ids:
            roots.append(val)
            ids.add(id(val))

    macs = [0]
    handles = []
    hooked = set()

    def observe(m, args, output):
        if not isinstance(output, torch.Tensor):
            return

        if isinstance(m, nn.Linear):
            macs[0] += output.numel() * m.in_features

        elif isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            macs[0] += (
                output.numel()
                * (m.in_channels // m.groups)
                * math.prod(m.kernel_size)
            )

    for root in roots:
        for m in root.modules():
            if id(m) in hooked:
                continue
            hooked.add(id(m))
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                handles.append(m.register_forward_hook(observe))

    with torch.inference_mode():
        forward(xm, mask, pad)
        torch.cuda.synchronize()

    for h in handles:
        h.remove()

    counter_value = None
    unsupported = {}
    counter_error = ""

    try:
        kw = {"display": False}
        if "skip_unsupported" in inspect.signature(
            FlopCounterMode
        ).parameters:
            kw["skip_unsupported"] = True

        with torch.inference_mode(), FlopCounterMode(**kw) as counter:
            output = forward(xm, mask, pad)
            torch.cuda.synchronize()

        counter_value = counter.get_total_flops() / 1e9

        if hasattr(counter, "get_unsupported_ops"):
            unsupported = {
                str(k): int(v)
                for k, v in counter.get_unsupported_ops().items()
            }
        del output

    except Exception as exc:
        counter_error = repr(exc)

    profiler_value = None
    op_stats = {}
    opaque = []
    profiler_error = ""

    try:
        with torch.inference_mode(), profile(
            activities=[ProfilerActivity.CPU],
            with_flops=True
        ) as prof:
            output = forward(xm, mask, pad)
            torch.cuda.synchronize()

        for event in prof.key_averages():
            count = int(event.flops or 0)

            if count > 0:
                name = str(event.key)
                op_stats[name] = op_stats.get(name, 0) + count

            name_lower = str(event.key).lower()
            if any(term in name_lower for term in (
                "mamba", "selective", "triton", "flash",
                "scaled_dot_product", "fused", "scan"
            )):
                opaque.append(str(event.key))

        profiler_value = sum(op_stats.values()) / 1e9
        del output

    except Exception as exc:
        profiler_error = repr(exc)

    return {
        "kind": "flops",
        "dataset": a.dataset,
        "model": a.model,
        "batch_size": a.batch_size,
        "input_T": shape[0],
        "input_C": shape[1],
        "ratio": 0.5,
        "seed": SEED,
        "params_M": params / 1e6,
        "module_conv_linear_MACs_G": macs[0] / 1e9,
        "dispatch_counted_FLOPs_G": counter_value,
        "profiler_counted_FLOPs_G": profiler_value,
        "counter_unsupported_ops": unsupported,
        "profiler_ops": op_stats,
        "opaque_ops": sorted(set(opaque)),
        "counter_error": counter_error,
        "profiler_error": profiler_error,
        "full_coverage_verified": False,
        "status": (
            "OK" if counter_value is not None
            or profiler_value is not None else "FAILED"
        )
    }


def tech_train(dataset, seed):
    import random
    import numpy as np
    import torch

    from exp.exp_classification import Exp_Classification
    from evamc import backbone as ad
    from evamc import backbone_ptbxl as px

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    args = (
        px.build_args(seed)
        if dataset == "PTB-XL"
        else ad.build_args(dataset, seed, 0)
    )

    setting = f"cost_v4_{dataset}_seed{seed}"
    target = ROOT / "checkpoints" / args.model / setting

    if target.exists():
        raise FileExistsError(
            f"Existing training output: {target}"
        )

    print(
        "TeCh training epochs:", args.train_epochs,
        "patience:", args.patience,
        flush=True
    )

    exp = Exp_Classification(args)
    exp.train(setting)

    if not (target / "checkpoint.pth").exists():
        raise FileNotFoundError(target / "checkpoint.pth")


def wrapped_training(job):
    import torch

    start = time.perf_counter()
    status = "OK"
    error = ""

    try:
        if job["type"] == "tech":
            tech_train(job["dataset"], SEED)
        else:
            module = job["module"]
            sys.argv = [module] + job["argv"]

            try:
                runpy.run_module(module, run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise

        if job.get("checkpoint"):
            if not Path(job["checkpoint"]).exists():
                raise FileNotFoundError(
                    "No expected checkpoint: " + job["checkpoint"]
                )

    except BaseException:
        status = "FAILED"
        error = traceback.format_exc()[-7000:]
        print(error, flush=True)

    allocated = None
    reserved = None

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            allocated = torch.cuda.max_memory_allocated() / 1024**2
            reserved = torch.cuda.max_memory_reserved() / 1024**2
        except Exception:
            pass

    row = {
        "kind": "train",
        "stage": job["stage"],
        "model": job["model"],
        "dataset": job["dataset"],
        "seed": SEED,
        "training_run_wall_s": time.perf_counter() - start,
        "peak_torch_allocated_MB": allocated,
        "peak_torch_reserved_MB": reserved,
        "training_scope": job["scope"],
        "status": status,
        "error": error,
        "config": job.get("config", "")
    }

    save_json(Path(job["result"]), row)

    print(
        "[TRAIN]", job["stage"], job["dataset"],
        status,
        "wall_s=", round(row["training_run_wall_s"], 2),
        "peak_MB=", allocated,
        flush=True
    )

    if status != "OK":
        sys.exit(2)


def training_jobs(out):
    jobs = []

    for dataset in DATASETS:
        for model in EXTERNAL:
            original = (
                ROOT / "logs/CDC_EXTERNAL_RETRAIN_V1"
                / model / dataset / f"seed{SEED}"
                / "train_config.json"
            )

            ck = (
                out / "artifacts/EXTERNAL"
                / model / dataset / f"seed{SEED}"
                / "best.pth"
            )

            config = (
                out / "configs"
                / f"{model}_{dataset}_architecture.json"
            )

            ready = False
            error = "Missing original train_config.json"
            flags = []

            if original.is_file():
                try:
                    meta = json.loads(
                        original.read_text(encoding="utf-8")
                    )

                    assert meta["model"] == model
                    assert meta["dataset"] == dataset
                    assert int(meta["seed"]) == SEED
                    assert isinstance(meta["config"], dict)

                    model_cfg = json.dumps(
                        meta["config"],
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True
                    )

                    config.parent.mkdir(
                        parents=True, exist_ok=True
                    )

                    if (
                        config.exists()
                        and config.read_text(encoding="utf-8") != model_cfg
                    ):
                        raise RuntimeError(
                            "Existing generated config mismatch"
                        )

                    if not config.exists():
                        config.write_text(
                            model_cfg, encoding="utf-8"
                        )

                    for field, option in [
                        ("epochs", "--epochs"),
                        ("patience", "--patience"),
                        ("lr", "--lr"),
                        ("train_missing", "--train-missing"),
                        ("val_missing_ratio", "--val-missing-ratio"),
                        ("val_missing_seed", "--val-missing-seed")
                    ]:
                        if field not in meta:
                            raise ValueError(
                                "Missing training metadata: " + field
                            )
                        flags.extend([option, str(meta[field])])

                    # Original metadata did not record batch size.
                    # Use the baseline bridge's default B=32.
                    flags += ["--batch-size", "32"]

                    ready = True
                    error = ""

                except Exception as exc:
                    error = repr(exc)

            jobs.append({
                "stage": "external",
                "type": "module",
                "model": model,
                "dataset": dataset,
                "module": "experiments.external_baseline_scenarios",
                "argv": [
                    "--phase", "train",
                    "--model", model,
                    "--dataset", dataset,
                    "--seed", str(SEED),
                    "--vendor-root",
                    str(Path.home() / "sf/CDC_Baselines_Sources"),
                    "--outdir",
                    str(out / "artifacts/EXTERNAL"),
                    "--config", str(config)
                ] + flags,
                "checkpoint": str(ck),
                "config": str(original),
                "scope": (
                    "Recorded training protocol; "
                    "batch size 32 assumed"
                ),
                "ready": ready,
                "reason": error
            })

    for dataset in DATASETS:
        jobs.append({
            "stage": "tech",
            "type": "tech",
            "model": "TeCh",
            "dataset": dataset,
            "scope": (
                "Original Exp_Classification.train; "
                "includes its validation/test routines"
            ),
            "ready": True
        })

    for dataset in DATASETS:
        expanding = dataset in ("APAVA", "PTB")

        module = "evamc.repair_apava_ptb" if expanding else "evamc.repair_adftd_ptbxl"
        repair_root = out / "artifacts" / (
            "REPAIR_EXPAND" if expanding else "REPAIR_ONLY_INDEPENDENT"
        )
        ck = repair_root / dataset / f"seed{SEED}" / "Repair_best.pth"
        argv = [
            "--dataset", dataset, "--seed", str(SEED),
            "--epochs", "5", "--lr", "0.001",
            "--outdir", str(repair_root),
        ]

        if not expanding:
            argv += [
                "--variant", "Repair",
                "--recon-weight", "0"
            ]

        jobs.append({
            "stage": "repair",
            "type": "module",
            "model": "Repair",
            "dataset": dataset,
            "module": module,
            "argv": argv,
            "checkpoint": str(ck),
            "scope": (
                "Repair training using previously frozen TeCh"
            ),
            "ready": True
        })

    for dataset in DATASETS:
        expanding = dataset in ("APAVA", "PTB")

        module = (
            "evamc.train_apava_ptb"
            if expanding
            else "evamc.train_adftd_ptbxl"
        )

        ck = (
            out / "artifacts/DEC"
            / dataset / f"seed{SEED}"
            / "EvidenceMargin_best.pth"
        )

        jobs.append({
            "stage": "dec",
            "type": "module",
            "model": "EvA-MC-DEC",
            "dataset": dataset,
            "module": module,
            "argv": [
                "--dataset", dataset,
                "--seed", str(SEED),
                "--variant", "EvidenceMargin",
                "--epochs", "5",
                "--lr", "0.001",
                "--margin-weight", "0.1",
                "--residual-limit", "0.5",
                "--outdir", str(out / "artifacts/DEC")
            ],
            "checkpoint": str(ck),
            "scope": (
                "DEC training; original frozen TeCh and Repair"
            ),
            "ready": True
        })

    for j in jobs:
        j["result"] = str(
            out / "jobs/train"
            / j["stage"] / j["dataset"]
            / f"{j['model']}.json"
        )

    return jobs


def tasks_main(args):
    import pandas as pd

    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    jobs = []

    if args.phase in ("all", "flops"):
        for dataset in DATASETS:
            for model in MODELS:
                for batch in (1, 32):
                    path = (
                        out / "jobs/flops"
                        / dataset / model
                        / f"b{batch}.json"
                    )

                    jobs.append({
                        "kind": "flops",
                        "name": f"FLOPS {dataset}/{model} B={batch}",
                        "result": str(path),
                        "cmd": [
                            sys.executable, "-u",
                            str(Path(__file__).resolve()),
                            "--worker", "flops",
                            "--dataset", dataset,
                            "--model", model,
                            "--batch-size", str(batch),
                            "--vendor-root",
                            str(
                                Path.home()
                                / "sf/CDC_Baselines_Sources"
                            ),
                            "--external-root",
                            "logs/CDC_EXTERNAL_RETRAIN_V1"
                        ]
                    })

    if args.phase in ("all", "train"):
        for j in training_jobs(out):
            jobs.append({
                "kind": "train",
                "name": (
                    f"TRAIN {j['stage']} "
                    f"{j['dataset']}/{j['model']}"
                ),
                "result": j["result"],
                "ready": j["ready"],
                "reason": j.get("reason", ""),
                "cmd": [
                    sys.executable, "-u",
                    str(Path(__file__).resolve()),
                    "--worker", "train",
                    "--job", json.dumps(
                        j, ensure_ascii=False
                    )
                ]
            })

    missing = 0

    for j in jobs:
        if j.get("ready") is False:
            missing += 1
            save_json(Path(j["result"]), {
                "kind": j["kind"],
                "status": "NEEDS_CONFIG",
                "name": j["name"],
                "error": j.get("reason", "")
            })

    print(
        "Tasks:", len(jobs),
        "Missing configuration:", missing,
        flush=True
    )

    for index, j in enumerate(jobs, 1):
        target = Path(j["result"])

        if target.exists():
            try:
                old = json.loads(
                    target.read_text(encoding="utf-8")
                )

                skip = (
                    old.get("status") == "OK"
                    or (
                        old.get("status") == "NEEDS_CONFIG"
                        and j.get("ready") is False
                    )
                )

                if skip:
                    print(
                        f"[{index}/{len(jobs)}] SKIP "
                        f"{j['name']} {old['status']}",
                        flush=True
                    )
                    continue
            except Exception:
                pass

        print(
            f"[{index}/{len(jobs)}] START {j['name']}",
            flush=True
        )

        log = out / "logs" / f"{index:03d}.log"
        log.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["PYTHONPATH"] = (
            str(ROOT) + os.pathsep
            + env.get("PYTHONPATH", "")
        )
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"

        with log.open("w", encoding="utf-8") as f:
            process = subprocess.Popen(
                j["cmd"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env
            )

            for line in process.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()

            code = process.wait()

        if code != 0:
            print(
                "[JOB FAILED]", j["name"],
                f"log={log}",
                flush=True
            )

    records = []

    for j in jobs:
        p = Path(j["result"])

        try:
            result = json.loads(
                p.read_text(encoding="utf-8")
            )
        except Exception:
            result = {
                "status": "FAILED",
                "error": "Missing result"
            }

        records.append({
            "job": j["name"],
            "kind": j["kind"],
            **result
        })

    frame = pd.DataFrame(records)

    frame.to_csv(
        out / "all_tasks.csv", index=False
    )
    frame[frame.kind == "flops"].to_csv(
        out / "flops_audit.csv", index=False
    )
    frame[frame.kind == "train"].to_csv(
        out / "training_cost.csv", index=False
    )

    successful = frame[
        (frame.kind == "train")
        & (frame.status == "OK")
    ].copy()

    if len(successful):
        successful[
            [
                "dataset",
                "model",
                "stage",
                "training_run_wall_s",
                "peak_torch_allocated_MB",
                "peak_torch_reserved_MB",
                "training_scope"
            ]
        ].to_csv(
            out / "training_success.csv",
            index=False
        )

    print("\n========== FINAL SUMMARY ==========")
    print(
        frame.groupby(["kind", "status"])
        .size().to_string()
    )
    print("Results:", out, flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=["all", "flops", "train"],
        default="all"
    )
    parser.add_argument(
        "--worker",
        choices=["flops", "train"]
    )
    parser.add_argument("--job")
    parser.add_argument("--dataset")
    parser.add_argument("--model")
    parser.add_argument(
        "--batch-size", type=int, default=1
    )
    parser.add_argument(
        "--seed", type=int, default=SEED
    )
    parser.add_argument(
        "--vendor-root",
        default=str(
            Path.home() / "sf/CDC_Baselines_Sources"
        )
    )
    parser.add_argument(
        "--external-root",
        default="logs/CDC_EXTERNAL_RETRAIN_V1"
    )

    args = parser.parse_args()

    if args.worker == "flops":
        target = (
            OUT / "jobs/flops"
            / args.dataset / args.model
            / f"b{args.batch_size}.json"
        )

        try:
            result = flops_worker(args)
        except BaseException:
            result = {
                "status": "FAILED",
                "kind": "flops",
                "dataset": args.dataset,
                "model": args.model,
                "batch_size": args.batch_size,
                "error": traceback.format_exc()[-5000:]
            }
            print(result["error"], flush=True)

        save_json(target, result)

        print(
            "[FLOPS]",
            args.dataset,
            args.model,
            args.batch_size,
            result["status"],
            result.get("dispatch_counted_FLOPs_G"),
            flush=True
        )

        if result["status"] != "OK":
            sys.exit(2)

    elif args.worker == "train":
        wrapped_training(json.loads(args.job))

    else:
        tasks_main(args)


if __name__ == "__main__":
    main()
