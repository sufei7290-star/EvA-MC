"""External TSC baseline bridge for frozen CDC missing-channel scenarios.

One process handles ONE architecture / dataset / train seed.  The TeCh loader
is used before the external repository's ``models``/``layers`` packages are
imported.  This avoids mixing modules with identical package names.

IMPORTANT: The built-in hyperparameters are smoke-test defaults, NOT a claim
of reproducing previous baseline experiments.  Paper training requires an
explicit JSON config preserving the previously selected VAL-only settings.

Examples, from the EvA-MC project root:
  python -u -m experiments.external_baseline_scenarios --phase preflight
  python -u -m experiments.external_baseline_scenarios --phase smoke \
       --model TimesNet --dataset APAVA --seed 42
  python -u -m experiments.external_baseline_scenarios --phase train \
       --model TimesNet --dataset APAVA --seed 42 \
       --config configs/external_baselines/TimesNet_APAVA.json
  python -u -m experiments.external_baseline_scenarios --phase test \
       --model TimesNet --dataset APAVA --seed 42
  python -u -m experiments.external_baseline_scenarios --phase summary
"""

import argparse
import gc
import hashlib
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


DATASETS = ("APAVA", "ADFTD", "PTB", "PTB-XL")
MODELS = ("TimesNet", "ModernTCN", "Medformer", "MedGNN", "MambaSL", "DLinear", "TSLANet")
SEEDS = (42, 43, 44, 45, 46)
RATIOS = (0.1, 0.3, 0.5, 0.7)
TRAIN_RATIOS = (0.1, 0.3, 0.5, 0.7)
FIXED_SEEDS = (6201, 6202, 6203, 6204, 6205)
RANDOM_SEEDS = (2026, 2027, 2028, 2029, 2030)
METRICS = ("MacroF1", "Accuracy", "AUROC")
SOURCE_DIRS = {
    "TimesNet": ("Time-Series-Library", "models.TimesNet"),
    "ModernTCN": ("ModernTCN/ModernTCN-classification", "models.ModernTCN"),
    "Medformer": ("Medformer", "models.Medformer"),
    "MedGNN": ("MedGNN", "models.MedGNN"),
    "MambaSL": ("MambaSL", "models.MambaSingleLayer"),
    "DLinear": ("LTSF-Linear_official", "models.DLinear"),
    "TSLANet": ("TSLANet_official", "TSLANet_classification"),
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def source_path(vendor_root, model):
    return Path(vendor_root).expanduser() / SOURCE_DIRS[model][0]


def repo_commit(path):
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=8,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def rank_path(reference_root, dataset):
    return Path(reference_root) / "rankings" / f"{dataset}.json"


def read_rank(reference_root, dataset, channels):
    path = rank_path(reference_root, dataset)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing frozen VAL rank: {path}; run old scenario tests first"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    rank = payload.get("rank")
    if (payload.get("dataset") != dataset or
            payload.get("channels") != channels or
            payload.get("val_seeds") != list(SEEDS) or
            not isinstance(rank, list) or
            sorted(rank) != list(range(channels)) or
            payload.get("criterion") !=
            "VAL TeCh Base single-channel removal MacroF1 loss"):
        raise RuntimeError(f"Invalid or incompatible VAL rank: {path}")
    return rank


def missing_count(channels, ratio):
    if not (0.0 < ratio < 1.0) or channels < 2:
        raise ValueError((channels, ratio))
    return max(1, min(channels - 1, int(ratio * channels + 0.5)))


def missing_channels(channels, ratio, mode, mask_seed, rank):
    k = missing_count(channels, ratio)
    if mode == "fixed":
        # EXACT same numpy RNG/rounding as eval_missing_scenarios_single.py.
        return np.random.default_rng(int(mask_seed)).permutation(channels)[:k]
    if mode == "important":
        if rank is None or sorted(rank) != list(range(channels)):
            raise ValueError("Missing frozen VAL ranking")
        return rank[:k]
    raise ValueError(mode)


def masked_input(x, channels, ratio, mode, mask_seed, rank):
    idx = missing_channels(channels, ratio, mode, mask_seed, rank)
    channel_mask = torch.ones(channels, device=x.device, dtype=torch.bool)
    channel_mask[list(idx)] = False
    return x * channel_mask.to(x.dtype).view(1, 1, channels)


def load_tech_split(dataset, seed, split, batch_size):
    """Load EXACT frozen TeCh dataset/split, then release its backbone."""
    from evamc import backbone as ad
    from evamc import masking as old
    from evamc import repair_apava_ptb as expand

    if dataset in ("ADFTD", "PTB-XL"):
        backbone, old_loader, device = old.load(dataset, seed, split)
    else:
        backbone, old_loader, device = ad.load_model(dataset, seed, 0, split)
    backbone.eval()
    sample = next(iter(old_loader))
    x = sample[0].float().to(device)
    full_mask = torch.ones(x.shape[0], x.shape[-1], dtype=torch.bool, device=device)
    with torch.inference_mode():
        if dataset in ("ADFTD", "PTB-XL"):
            _, logits = old.get_base(dataset, backbone, x, full_mask)
        else:
            logits = expand.forward_logits(backbone, dataset, x, full_mask, x, False)
    num_classes = int(logits.shape[-1])
    seq_len, channels = x.shape[1:]
    del logits, x, backbone, sample
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    loader = DataLoader(
        old_loader.dataset, batch_size=batch_size,
        shuffle=(split.upper() == "TRAIN"), drop_last=False,
        num_workers=0, collate_fn=old_loader.collate_fn,
    )
    return loader, device, (seq_len, channels, num_classes)


def make_config(model, shape):
    """Small inference/training *templates*; not paper hyperparameters."""
    t, c, k = shape
    cfg = dict(
        task_name="classification", seq_len=t, enc_in=c, c_out=k,
        num_class=k, label_len=0, pred_len=0, d_model=64, d_ff=128,
        n_heads=4, e_layers=2, dropout=0.1, embed="timeF", freq="h",
        output_attention=False, activation="gelu", num_kernels=6,
    )
    if model == "TimesNet":
        cfg.update(top_k=5)
    elif model == "ModernTCN":
        cfg.update(
            stem_ratio=6, downsample_ratio=2, ffn_ratio=1,
            num_blocks=[1, 1], large_size=[13, 13], small_size=[5, 5],
            dims=[32, 64], dw_dims=[32, 64], patch_size=8,
            patch_stride=4, head_dropout=0.0, class_dropout=0.0,
            small_kernel_merged=False, use_multi_scale=False,
            revin=True, affine=True, subtract_last=False, individual=False,
            kernel_size=25, decomposition=False,
        )
    elif model == "Medformer":
        cfg.update(
            patch_len_list="2,4,8", augmentations="none",
            single_channel=False, no_inter_attn=False,
        )
    elif model == "MedGNN":
        cfg.update(
            resolution_list="2,4,6,8", nodedim=10,
            augmentations="none",
        )
    elif model == "MambaSL":
        cfg.update(
            d_conv=4, expand=2, tv_dt=False, tv_B=False, tv_C=False,
            use_D=False, use_revin=False, save_csv=False,
            mamba_projection_type="gating", device="cuda:0" if
            torch.cuda.is_available() else "cpu",
        )
    elif model == "DLinear":
        cfg.update(
            d_model=64, moving_avg=25, individual=False,
            dropout=0.1,
        )
    elif model == "TSLANet":
        cfg.update(
            emb_dim=128, depth=2, patch_size=8,
            dropout_rate=0.15, drop_path_rate=0.15,
            mlp_ratio=3.0, ICB=True, ASB=True,
            adaptive_filter=True,
        )
    else:
        raise ValueError(model)
    return cfg


def load_config(model, shape, config_path, allow_default):
    base = make_config(model, shape)
    if config_path:
        path = Path(config_path)
        updates = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(updates, dict):
            raise ValueError("Config JSON must contain an object")
        # Dataset-dependent dimensions cannot be silently overridden.
        for key in ("seq_len", "enc_in", "c_out", "num_class"):
            if key in updates and updates[key] != base[key]:
                raise ValueError(f"Config mismatch for {key}: {updates[key]} vs {base[key]}")
        base.update(updates)
        return base
    if not allow_default:
        raise ValueError(
            "Paper training requires --config matching previous main baseline "
            "settings; use --allow-default-config ONLY for a smoke run."
        )
    return base


def import_external(model, vendor_root):
    src = source_path(vendor_root, model)

    # Isolated classification adapters. Official repositories remain unchanged.
    if model in ("DLinear", "TSLANet"):
        loaded = importlib.import_module(
            f"experiments.baseline_adapters.{model.lower()}"
        )
        if not hasattr(loaded, "Model"):
            raise RuntimeError(f"No Model class in adapter for {model}")
        return loaded.Model, src

    module_name = SOURCE_DIRS[model][1]
    file_path = src / "models" / (module_name.rsplit(".", 1)[-1] + ".py")
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing official model source: {file_path}")

    # TeCh's previously imported model/layers modules are no longer needed.
    # Every architecture runs in its own process, so removal is local/safe.
    for name in list(sys.modules):
        if (name in ("models", "layers", "utils") or
                name.startswith(("models.", "layers.", "utils."))):
            del sys.modules[name]
    sys.path.insert(0, str(src.resolve()))
    importlib.invalidate_caches()
    import types
    for package_name in ("models", "layers", "utils"):
        package_dir = src / package_name
        if package_dir.is_dir():
            package = types.ModuleType(package_name)
            package.__path__ = [str(package_dir.resolve())]
            package.__package__ = package_name
            sys.modules[package_name] = package

    loaded = importlib.import_module(module_name)
    if not hasattr(loaded, "Model"):
        raise RuntimeError(f"No Model class in {module_name}")
    return loaded.Model, src


def batch_to_inputs(batch, device, dataset, classes):
    from evamc import protocol as official

    x = batch[0].float().to(device)
    y = batch[1].to(device)
    labels = official.get_labels(dataset, y, classes, device)
    if len(batch) >= 3 and torch.is_tensor(batch[2]) and batch[2].shape == x.shape[:2]:
        pad_mask = batch[2].float().to(device)
    else:
        pad_mask = torch.ones(x.shape[:2], device=device)
    return x, labels, pad_mask


def forward_logits(model, x, pad_mask, classes):
    pred = model(x, pad_mask, None, None)
    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    if pred.ndim != 2 or pred.shape != (x.shape[0], classes):
        raise RuntimeError(f"External model returned {tuple(pred.shape)}, expected {(x.shape[0], classes)}")
    return pred


def csv_keys(df):
    return set(zip(df["ratio"].astype(float).round(8), df["mask_seed"].astype(int)))


def output_paths(args):
    root = args.outdir / args.model / args.dataset / f"seed{args.seed}"
    checkpoint_root = args.checkpoint_root or args.outdir
    checkpoint = checkpoint_root / args.model / args.dataset / f"seed{args.seed}" / "best.pth"
    return root, checkpoint


def checkpoint_info(path, model, dataset, seed, shape):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {model} checkpoint: {path}. Train or transfer your original checkpoint."
        )
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "state_dict" not in data or "config" not in data:
        raise ValueError(
            f"Checkpoint {path} is not in bridge format. "
            "Original external checkpoints need a matching config/adapter."
        )
    if (data.get("model"), data.get("dataset"), data.get("seed")) != (model, dataset, seed):
        raise RuntimeError(f"Checkpoint metadata mismatch: {path}")
    cfg = data["config"]
    if tuple(cfg[key] for key in ("seq_len", "enc_in", "num_class")) != shape:
        raise RuntimeError(f"Checkpoint tensor dimensions do not match TEST: {path}")
    return data


def save_json_new(path, obj):
    encoded = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError(f"Frozen protocol/config changed: {path}; use new --outdir")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encoded, encoding="utf-8")
    tmp.replace(path)


def training(args, loader, val_loader, device, shape):
    from evamc import protocol as official

    cfg = load_config(args.model, shape, args.config, args.allow_default_config)
    root, checkpoint = output_paths(args)
    config_path = root / "train_config.json"
    protocol = {
        "model": args.model, "dataset": args.dataset, "seed": args.seed,
        "config": cfg, "epochs": args.epochs, "patience": args.patience,
        "lr": args.lr, "train_missing": args.train_missing,
        "val_missing_ratio": args.val_missing_ratio,
        "val_missing_seed": args.val_missing_seed,
        "note": "Specify prior paper baseline hyperparams via --config",
    }
    save_json_new(config_path, protocol)
    if checkpoint.is_file():
        print(f"SKIP existing checkpoint {checkpoint}", flush=True)
        return
    Model, src = import_external(args.model, args.vendor_root)
    external = Model(argparse.Namespace(**cfg)).to(device)
    optimizer = torch.optim.AdamW(external.parameters(), lr=args.lr)
    best, remaining = -float("inf"), args.patience
    root.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        external.train()
        losses = []
        generator = torch.Generator(device="cpu").manual_seed(args.seed * 10000 + epoch)
        for batch in loader:
            x, y, pad = batch_to_inputs(batch, device, args.dataset, shape[2])
            if args.train_missing == "random":
                # Same per-sample rates and channel-ranking rule as the CDC
                # train_msci_probe.random_missing helper (TRAIN only).
                c = x.shape[-1]
                rates = torch.tensor(TRAIN_RATIOS)
                selected = torch.randint(len(rates), (x.shape[0],), generator=generator)
                k = (rates[selected] * c + 0.5).long().clamp(1, c - 1)
                scores = torch.rand((x.shape[0], c), generator=generator)
                channel_rank = scores.argsort(dim=1).argsort(dim=1)
                visible = (channel_rank >= k[:, None]).to(x.device)
                x = x * visible[:, None, :].to(x.dtype)
            optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(external, x, pad, shape[2])
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(external.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        external.eval()
        truths, probs = [], []
        with torch.inference_mode():
            for batch in val_loader:
                x, y, pad = batch_to_inputs(batch, device, args.dataset, shape[2])
                if args.val_missing_ratio:
                    x = masked_input(x, shape[1], args.val_missing_ratio,
                                     "fixed", args.val_missing_seed, None)
                logits = forward_logits(external, x, pad, shape[2])
                truths.append(y.cpu().numpy())
                probs.append(logits.softmax(-1).cpu().numpy())
        metrics = official.calculate_metrics(np.concatenate(truths), np.concatenate(probs))
        f1 = float(metrics["MacroF1"])
        print(f"{args.model} {args.dataset} seed={args.seed} "
              f"epoch={epoch}/{args.epochs} loss={np.mean(losses):.4f} "
              f"VAL-F1={f1:.3f}", flush=True)
        if f1 > best + 1e-8:
            best, remaining = f1, args.patience
            payload = dict(state_dict=external.state_dict(), config=cfg,
                           model=args.model, dataset=args.dataset, seed=args.seed,
                           source_commit=repo_commit(src), val_macro_f1=best)
            temp = checkpoint.with_suffix(".tmp")
            torch.save(payload, temp)
            temp.replace(checkpoint)
        else:
            remaining -= 1
            if remaining <= 0:
                break
    print(f"TRAIN SAVED {checkpoint} (best VAL-F1={best:.3f})", flush=True)


@torch.inference_mode()
def testing(args, loader, device, shape):
    from evamc import protocol as official

    root, path = output_paths(args)
    payload = checkpoint_info(path, args.model, args.dataset, args.seed, shape)
    Model, src = import_external(args.model, args.vendor_root)
    external = Model(argparse.Namespace(**payload["config"])).to(device)
    pinned = payload.get("source_commit", "unknown")
    current = repo_commit(src)
    if pinned != "unknown" and current != "unknown" and current != pinned:
        raise RuntimeError(
            f"Source revision differs from frozen checkpoint: {pinned} vs {current}"
        )
    external.load_state_dict(payload["state_dict"], strict=True)
    external.eval()
    rank = read_rank(args.reference_root, args.dataset, shape[1])
    run_protocol = {
        "model": args.model, "dataset": args.dataset, "seed": args.seed,
        "ratios": list(RATIOS), "random_seeds": list(RANDOM_SEEDS), "fixed_seeds": list(FIXED_SEEDS),
        "important_seeds": [0], "rank_path": str(rank_path(args.reference_root, args.dataset)),
        "rank_sha256": hashlib.sha256(rank_path(args.reference_root, args.dataset).read_bytes()).hexdigest(),
        "source_commit": payload.get("source_commit", "unknown"),
        "checkpoint": str(path), "split": "TEST",
    }
    save_json_new(root / "test_protocol.json", run_protocol)
    all_rows = []
    for mode in ("random", "fixed", "important"):
        csv = root / f"{mode}.csv"

        if mode == "random":
            seeds = RANDOM_SEEDS
        elif mode == "fixed":
            seeds = FIXED_SEEDS
        else:
            seeds = (0,)

        expected = {(float(r), int(s)) for r in RATIOS for s in seeds}

        if csv.is_file():
            prior = pd.read_csv(csv)
            if (csv_keys(prior) != expected or
                    len(prior) != len(expected) or
                    set(prior["mode"]) != {mode} or
                    set(prior["method"]) != {args.model} or
                    set(prior["dataset"]) != {args.dataset} or
                    set(prior["seed"].astype(int)) != {args.seed}):
                raise RuntimeError(f"Existing TEST output has another protocol: {csv}")
            print(f"SKIP {csv}", flush=True)
            all_rows.append(prior)
            continue

        rows = []
        for ratio in RATIOS:
            for ms in seeds:
                truths, probs = [], []

                generator = None
                if mode == "random":
                    generator = torch.Generator(device="cpu")
                    generator.manual_seed(int(ms))

                for batch in loader:
                    x, y, pad = batch_to_inputs(
                        batch, device, args.dataset, shape[2]
                    )

                    if mode == "random":
                        masked, _ = official.apply_test_mask(
                            x, ratio, generator
                        )
                    else:
                        masked = masked_input(
                            x, shape[1], ratio, mode, ms, rank
                        )

                    logits = forward_logits(
                        external, masked, pad, shape[2]
                    )
                    truths.append(y.cpu().numpy())
                    probs.append(logits.softmax(-1).cpu().numpy())

                row = dict(
                    dataset=args.dataset,
                    seed=args.seed,
                    ratio=ratio,
                    mask_seed=int(ms),
                    mode=mode,
                    method=args.model
                )
                row.update(official.calculate_metrics(
                    np.concatenate(truths),
                    np.concatenate(probs)
                ))
                rows.append(row)

            print(
                f"{args.model} {args.dataset} seed={args.seed} "
                f"{mode} ratio={ratio:.0%} done",
                flush=True
            )

        result = pd.DataFrame(rows)
        tmp = csv.with_suffix(".tmp")
        result.to_csv(tmp, index=False)
        tmp.replace(csv)
        print(f"SAVED {csv} ({len(result)} rows)", flush=True)
        all_rows.append(result)

    del external
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.concat(all_rows, ignore_index=True)


def summarize(args):
    parts = []
    for model in MODELS:
        for dataset in DATASETS:
            for seed in SEEDS:
                root = args.outdir / model / dataset / f"seed{seed}"
                for mode in ("random", "fixed", "important"):
                    csv = root / f"{mode}.csv"
                    if csv.is_file():
                        parts.append(pd.read_csv(csv))
    if not parts:
        raise FileNotFoundError(f"No external TEST outputs in {args.outdir}")
    # Partial summaries are allowed, never called a complete paper comparison.
    raw = pd.concat(parts, ignore_index=True)
    summary_dir = args.outdir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(summary_dir / "external_raw.csv", index=False)
    by_seed = raw.groupby(["dataset", "mode", "ratio", "method", "seed"], as_index=False)[list(METRICS)].mean()
    by_seed.to_csv(summary_dir / "external_by_seed.csv", index=False)
    summary = by_seed.groupby(["dataset", "mode", "ratio", "method"])[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(summary_dir / "external_summary.csv", index=False)
    print(f"PARTIAL/COMPLETE SUMMARY SAVED {summary_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True,
                        choices=("preflight", "smoke", "train", "test", "full", "summary"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--vendor-root", type=Path, default=Path.home() / "sf" / "CDC_Baselines_Sources")
    parser.add_argument("--reference-root", type=Path, default=Path("logs/CDC_MISSING_SCENARIOS_SINGLE_V1"))
    parser.add_argument("--outdir", type=Path, default=Path("logs/CDC_EXTERNAL_BASELINES_V1"))
    parser.add_argument("--checkpoint-root", type=Path, default=None,
                        help="Root containing trained checkpoints; defaults to --outdir")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--allow-default-config", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train-missing", choices=("clean", "random"), default="clean")
    parser.add_argument("--val-missing-ratio", type=float, default=0.3)
    parser.add_argument("--val-missing-seed", type=int, default=9017)
    args = parser.parse_args()

    if args.phase == "summary":
        summarize(args)
        return
    if args.phase == "preflight":
        for model in MODELS:
            src = source_path(args.vendor_root, model)

            if model == "DLinear":
                target = src / "models" / "DLinear.py"
            elif model == "TSLANet":
                target = src / "Classification" / "TSLANet_classification.py"
            else:
                module = SOURCE_DIRS[model][1].rsplit(".", 1)[-1]
                target = src / "models" / f"{module}.py"

            source_ok = target.is_file()
            adapter_ok = True
            if model in ("DLinear", "TSLANet"):
                adapter = (
                    Path("experiments/baseline_adapters")
                    / f"{model.lower()}.py"
                )
                adapter_ok = adapter.is_file()

            status = "OK" if source_ok and adapter_ok else "MISSING"
            print(f"{status} {model}: {target}")
        for dataset in DATASETS:
            print(f"{'OK' if rank_path(args.reference_root, dataset).is_file() else 'MISSING'} "
                  f"VAL ranking: {dataset}")
        print("PREFLIGHT DONE; no model training or TEST run", flush=True)
        return
    if not args.model or not args.dataset:
        parser.error("--model and --dataset are required")
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("Invalid batch size/epochs/patience")

    seed_all(args.seed)
    need_train = args.phase in ("train", "full")
    need_test = args.phase in ("test", "full")
    train_loader = val_loader = test_loader = None
    if need_train:
        train_loader, device, shape = load_tech_split(args.dataset, args.seed, "TRAIN", args.batch_size)
        val_loader, vdevice, val_shape = load_tech_split(args.dataset, args.seed, "VAL", args.batch_size)
        if (vdevice != device) or (val_shape != shape):
            raise RuntimeError("TRAIN/VAL shape or device mismatch")
    if need_test or args.phase == "smoke":
        test_loader, tdevice, tshape = load_tech_split(args.dataset, args.seed, "TEST", args.batch_size)
        if need_train and (tshape != shape or tdevice != device):
            raise RuntimeError("TRAIN/TEST shape or device mismatch")
        device, shape = tdevice, tshape
    print(f"INPUT: dataset={args.dataset} seed={args.seed} shape={shape} device={device}", flush=True)

    if args.phase == "smoke":
        cfg = load_config(args.model, shape, args.config, True)
        Model, src = import_external(args.model, args.vendor_root)
        external = Model(argparse.Namespace(**cfg)).to(device).eval()
        x, y, pad = batch_to_inputs(next(iter(test_loader)), device, args.dataset, shape[2])
        with torch.inference_mode():
            logits = forward_logits(external, x, pad, shape[2])
            print(f"SMOKE PASSED: {args.model} {args.dataset} {tuple(logits.shape)}; "
                  f"commit={repo_commit(src)}", flush=True)
        return
    if need_train:
        training(args, train_loader, val_loader, device, shape)
    if need_test:
        testing(args, test_loader, device, shape)
    print(f"{args.phase.upper()} FINISHED {args.model} {args.dataset} seed={args.seed}", flush=True)


if __name__ == "__main__":
    main()
