import os
import sys
import gc
import math
import time
import argparse
import subprocess
import traceback
from pathlib import Path

MODELS = [
    "TimesNet", "ModernTCN", "Medformer",
    "MedGNN", "MambaSL", "TeCh", "EvA-MC"
]
DATASETS = ["APAVA", "ADFTD", "PTB", "PTB-XL"]


def count_params(*modules):
    return sum(
        sum(p.numel() for p in m.parameters())
        for m in modules if m is not None
    )


def prepare(args):
    import torch

    from evamc import protocol as official
    from evamc import backbone as ad
    from evamc import masking as old
    from evamc import repair_apava_ptb as expand
    from evamc import train_topk as mcdt

    device = torch.device("cuda:0")

    if args.dataset in ("ADFTD", "PTB-XL"):
        backbone, loader, _ = old.load(
            args.dataset, args.seed, "VAL"
        )
    else:
        backbone, loader, _ = ad.load_model(
            args.dataset, args.seed, 0, "VAL"
        )

    backbone.to(device).eval().requires_grad_(False)

    batch = next(iter(loader))
    x0 = batch[0].float().to(device)

    full_mask = torch.ones(
        x0.shape[0], x0.shape[-1],
        dtype=torch.bool, device=device
    )

    with torch.inference_mode():
        if args.dataset in ("ADFTD", "PTB-XL"):
            _, logits = old.get_base(
                args.dataset, backbone, x0, full_mask
            )
        else:
            logits = expand.forward_logits(
                backbone, args.dataset,
                x0, full_mask, x0, False
            )

    T, C, K = x0.shape[1], x0.shape[2], logits.shape[-1]
    shape = (T, C, K)
    del logits

    if args.model == "TeCh":

        def forward(x, mask, pad):
            if args.dataset in ("ADFTD", "PTB-XL"):
                return old.get_base(
                    args.dataset, backbone, x, mask
                )[1]

            return expand.forward_logits(
                backbone, args.dataset,
                x, mask, x, False
            )

        params = count_params(backbone)
        pad0 = None

    elif args.model == "EvA-MC":
        from evamc.evaluate import (
            load_evidence, evidence_ckpt
        )

        checkpoint = evidence_ckpt(
            args.dataset, args.seed, "EvidenceMargin"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        reference, topk = official.build_adapters(
            args.dataset, args.seed,
            backbone, loader, device
        )
        del topk
        gc.collect()
        torch.cuda.empty_cache()

        module = load_evidence(
            args.dataset, args.seed,
            "EvidenceMargin",
            backbone, loader, device
        )

        reference.eval().requires_grad_(False)
        module.eval().requires_grad_(False)

        params = count_params(
            backbone, reference, module
        )
        pad0 = None

        def forward(x, mask, pad):
            if args.dataset in ("ADFTD", "PTB-XL"):
                base = old.get_base(
                    args.dataset, backbone, x, mask
                )[1]

                xr, _ = reference.repair(x, mask)

                repaired = mcdt.classify(
                    args.dataset, backbone, x, mask, xr
                )

                delta = module(
                    x, mask, base, repaired
                )

                return mcdt.classify(
                    args.dataset, backbone,
                    x, mask, xr + delta
                )

            base = expand.forward_logits(
                backbone, args.dataset,
                x, mask, x, False
            )

            xr, _ = reference(x, mask)

            repaired = expand.forward_logits(
                backbone, args.dataset,
                x, mask, xr, True
            )

            delta = module(
                x, mask, base, repaired
            )

            return expand.forward_logits(
                backbone, args.dataset,
                x, mask, xr + delta, True
            )

    else:
        from experiments import external_baseline_scenarios as ext

        checkpoint = (
            Path(args.external_root)
            / args.model
            / args.dataset
            / f"seed{args.seed}"
            / "best.pth"
        )

        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        payload = ext.checkpoint_info(
            checkpoint, args.model,
            args.dataset, args.seed, shape
        )

        del backbone
        gc.collect()
        torch.cuda.empty_cache()

        klass, source = ext.import_external(
            args.model, Path(args.vendor_root)
        )

        model = klass(
            argparse.Namespace(**payload["config"])
        ).to(device)

        model.load_state_dict(
            payload["state_dict"], strict=True
        )
        model.eval().requires_grad_(False)

        x0, _, pad0 = ext.batch_to_inputs(
            batch, device, args.dataset, K
        )
        x0 = x0.float().to(device)

        params = count_params(model)

        def forward(x, mask, pad):
            return ext.forward_logits(
                model, x, pad, K
            )

    return shape, x0, pad0, forward, params, official


def make_batch(x0, pad0, size):
    import torch

    n = math.ceil(size / len(x0))
    x = x0.repeat(n, 1, 1)[:size].contiguous()

    if pad0 is None:
        pad = None
    elif isinstance(pad0, torch.Tensor):
        repeats = (n,) + (1,) * (pad0.ndim - 1)
        pad = pad0.repeat(repeats)[:size].contiguous()
    else:
        raise TypeError(f"Unsupported padding: {type(pad0)}")

    return x, pad


def worker(args):
    import numpy as np
    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    torch.set_num_threads(4)

    shape, x0, pad0, forward, params, official = prepare(args)

    rows = []
    device_name = torch.cuda.get_device_name(0)

    for batch_size in (1, 32):
        try:
            x, pad = make_batch(x0, pad0, batch_size)

            generator = torch.Generator(device="cpu")
            generator.manual_seed(2026)

            xm, mask = official.apply_test_mask(
                x, 0.5, generator
            )

            with torch.inference_mode():
                for _ in range(args.warmup):
                    output = forward(xm, mask, pad)

                torch.cuda.synchronize()

                if output.shape != (
                    batch_size, shape[2]
                ):
                    raise RuntimeError(
                        f"Unexpected output: {output.shape}"
                    )

                torch.cuda.reset_peak_memory_stats()

                times = []

                for _ in range(args.repeat):
                    torch.cuda.synchronize()
                    start = time.perf_counter()

                    output = forward(xm, mask, pad)

                    torch.cuda.synchronize()
                    times.append(
                        (time.perf_counter() - start) * 1000
                    )

                median_ms = float(np.median(times))
                mean_ms = float(np.mean(times))
                p95_ms = float(np.percentile(times, 95))

                peak_mb = (
                    torch.cuda.max_memory_allocated()
                    / 1024**2
                )

                partial_flops = float("nan")
                flop_note = "not measured"

                if batch_size == 1:
                    try:
                        from torch.profiler import (
                            profile, ProfilerActivity
                        )

                        with profile(
                            activities=[
                                ProfilerActivity.CPU,
                                ProfilerActivity.CUDA
                            ],
                            with_flops=True
                        ) as prof:
                            forward(xm, mask, pad)
                            torch.cuda.synchronize()

                        partial_flops = sum(
                            float(e.flops or 0)
                            for e in prof.key_averages()
                        ) / 1e9

                        flop_note = (
                            "Partial supported-op FLOPs; "
                            "not complete model FLOPs"
                        )

                    except Exception as exc:
                        flop_note = (
                            "Profiler unavailable: "
                            + str(exc)[:120]
                        )

            row = {
                "dataset": args.dataset,
                "model": args.model,
                "seed": args.seed,
                "batch_size": batch_size,
                "input_T": shape[0],
                "input_C": shape[1],
                "device": device_name,
                "missing_ratio": 0.5,
                "params_M": params / 1e6,
                "latency_median_ms": median_ms,
                "latency_mean_ms": mean_ms,
                "latency_p95_ms": p95_ms,
                "throughput_samples_per_s":
                    batch_size * 1000 / median_ms,
                "peak_allocated_MB": peak_mb,
                "partial_FLOPs_G": partial_flops,
                "total_FLOPs_G": float("nan"),
                "total_MACs_G": float("nan"),
                "flops_note": flop_note,
                "status": "OK",
                "error": ""
            }

            rows.append(row)

            print(
                f"[OK] {args.dataset} {args.model} "
                f"B={batch_size} "
                f"Params={params/1e6:.3f}M "
                f"Latency={median_ms:.3f}ms "
                f"Throughput={row['throughput_samples_per_s']:.1f}/s "
                f"Peak={peak_mb:.1f}MB",
                flush=True
            )

        except Exception as exc:
            print(
                f"[FAILED] {args.dataset} {args.model} "
                f"B={batch_size}: {exc}",
                flush=True
            )

            rows.append({
                "dataset": args.dataset,
                "model": args.model,
                "seed": args.seed,
                "batch_size": batch_size,
                "status": "FAILED",
                "error": str(exc)
            })

    path = (
        Path(args.outdir)
        / args.model
        / args.dataset
        / f"seed{args.seed}.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)

    if any(r["status"] != "OK" for r in rows):
        sys.exit(2)


def run_all(args):
    import pandas as pd

    root = Path(args.outdir)
    root.mkdir(parents=True, exist_ok=True)

    failed = []

    for dataset in DATASETS:
        for model in MODELS:

            csv = (
                root / model / dataset
                / f"seed{args.seed}.csv"
            )

            if csv.is_file():
                try:
                    previous = pd.read_csv(csv)
                    good = set(
                        previous.loc[
                            previous.status == "OK",
                            "batch_size"
                        ].astype(int)
                    )

                    if good == {1, 32}:
                        print(
                            f"[SKIP] {dataset}/{model}",
                            flush=True
                        )
                        continue
                except Exception:
                    pass

            print(
                f"\n========== {dataset} / {model} ==========",
                flush=True
            )

            logfile = root / f"{dataset}_{model}.log"

            cmd = [
                sys.executable, "-u", __file__,
                "--worker",
                "--model", model,
                "--dataset", dataset,
                "--seed", str(args.seed),
                "--warmup", str(args.warmup),
                "--repeat", str(args.repeat),
                "--vendor-root", args.vendor_root,
                "--external-root", args.external_root,
                "--outdir", str(root)
            ]

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "4"
            env["MKL_NUM_THREADS"] = "4"

            # 实时显示进度，同时保存独立日志
            with logfile.open("w", encoding="utf-8") as f:
                process = subprocess.Popen(
                    cmd,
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
                failed.append(
                    (dataset, model, str(logfile))
                )
                print(
                    f"[JOB FAILED] {dataset}/{model}",
                    flush=True
                )

    frames = []

    for path in root.glob(
        f"*/*/seed{args.seed}.csv"
    ):
        try:
            df = pd.read_csv(path)
            if "status" in df.columns:
                frames.append(df)
        except Exception:
            continue

    if frames:
        result = pd.concat(
            frames, ignore_index=True
        )

        result.to_csv(
            root / "efficiency_raw.csv",
            index=False
        )

        ok = result[result.status == "OK"].copy()

        if len(ok):
            columns = [
                "dataset",
                "model",
                "seed",
                "batch_size",
                "params_M",
                "latency_median_ms",
                "latency_mean_ms",
                "latency_p95_ms",
                "throughput_samples_per_s",
                "peak_allocated_MB",
                "partial_FLOPs_G"
            ]

            ok[columns].sort_values(
                ["dataset", "model", "batch_size"]
            ).to_csv(
                root / "efficiency_table.csv",
                index=False
            )

    with (root / "failed_jobs.txt").open("w") as f:
        for dataset, model, logfile in failed:
            f.write(
                f"{dataset}\t{model}\t{logfile}\n"
            )

    print("\n========== ALL JOBS FINISHED ==========")
    print("Total jobs:", len(MODELS) * len(DATASETS))
    print("Failed jobs:", len(failed))
    print("Results:", root / "efficiency_table.csv")
    print("Failures:", root / "failed_jobs.txt")
    print(
        "NOTE: partial FLOPs are NOT full-model FLOPs."
    )

    if failed:
        sys.exit(2)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=100)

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
    parser.add_argument(
        "--outdir",
        default="logs/EvA_MC_EFFICIENCY_ALL_V2"
    )

    args = parser.parse_args()

    if args.worker:
        if not args.model or not args.dataset:
            parser.error(
                "--worker requires --model and --dataset"
            )
        worker(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
