"""Single-module CDC ablation on the frozen official TEST protocol.

Run from the EvA-MC project root.
  python -u -m experiments.ablation_single_modules --phase smoke --check
  python -u -m experiments.ablation_single_modules --phase smoke
  python -u -m experiments.ablation_single_modules --phase full --check
  python -u -m experiments.ablation_single_modules --phase full

DECOnly is trained on TRAIN/VAL with frozen TeCh and Repair weights.
OSPOnly and RBROnly are deterministic, parameter-free backbone rules.
PTB-XL lacks OSP/RBR, so its existing EvidenceMargin is DECOnly.
"""

import argparse
import contextlib
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evamc import evaluate as cdc
from evamc import protocol as official
from evamc import backbone as ad
from evamc import train_apava_ptb as train_expand
from evamc import train_adftd_ptbxl as train_evidence
from evamc import train_topk as mcdt
from evamc import masking as msci
from evamc import repair_apava_ptb as repair_expand
from experiments import removal_ablation as removal


DATASETS = ("APAVA", "ADFTD", "PTB", "PTB-XL")
SEEDS = (42, 43, 44, 45, 46)
RATIOS = (0.1, 0.3, 0.5, 0.7)
MASK_SEEDS = (2026, 2027, 2028, 2029, 2030)


def modes_for(dataset):
    if dataset in ("APAVA", "ADFTD"):
        # Eight combinations on a COMMON frozen Repair foundation, plus
        # the original TeCh reference (no Repair) for the paper's main table.
        return ("TeChOriginal", "RepairBaseline", "OSPOnly", "RBROnly",
                "WithoutDEC", "DECOnly", "WithoutOSP", "WithoutRBR", "Full")
    if dataset == "PTB":
        return ("TeChOriginal", "RepairBaseline", "OSPOnly", "DECOnly", "Full")
    return ("TeChOriginal", "RepairBaseline", "DECOnly")


def active_modes(args, dataset):
    modes = modes_for(dataset)
    if args.phase == "smoke":
        # Smoke must never create 1-epoch checkpoints in the official
        # pre-existing removal-ablation training directory.
        modes = tuple(m for m in modes if m not in ("WithoutOSP", "WithoutRBR", "Full"))
    return modes


def train_checkpoint(root, dataset, seed):
    return root / dataset / f"seed{seed}" / "EvidenceMargin_best.pth"


def _unmasked_channel(model, xm, mask):
    # Match the existing removal_ablation.py: ablate pooling alone, NOT
    # the upstream channel-token mask or pretrained channel encoder.
    with torch.no_grad():
        tokens = ad.get_channel_tokens(model, xm, mask)
        if tokens.ndim != 3 or tokens.shape[1] != mask.shape[1]:
            raise RuntimeError("Expected [batch, channels, dim] channel tokens")
        return tokens.mean(dim=1)


def _dec_logits_apava(model, dataset, xm, mask, xr, use_repair):
    if dataset != "APAVA":
        raise ValueError(dataset)
    channel = _unmasked_channel(model, xm, mask)
    temporal = model.temporal_encoder(xr if use_repair else xm).mean(dim=1)
    return model.projector(channel + temporal)


def _dec_logits_ptb(model, dataset, xm, mask, xr, use_repair):
    if dataset != "PTB":
        raise ValueError(dataset)
    observed = _unmasked_channel(model, xm, mask)
    if not use_repair:
        return model.projector(observed)
    # Preserve the trained PTB Repair/DEC compensation pathway; only OSP
    # channel pooling is removed. RBR is inapplicable to single-branch PTB.
    complete = ad.get_channel_tokens(model, xr, torch.ones_like(mask)).mean(dim=1)
    missing_fraction = 1.0 - mask.float().mean(dim=1, keepdim=True)
    z = observed + missing_fraction.to(complete.dtype) * (complete - observed)
    return model.projector(z)


def _dec_logits_adftd(dataset, model, xm, mask, xr):
    if dataset != "ADFTD":
        raise ValueError(dataset)
    channel = _unmasked_channel(model, xm, mask)
    temporal = model.temporal_encoder(xr).mean(dim=1)
    return model.projector(channel + temporal)


def _dec_base_adftd(dataset, model, x, mask):
    if dataset != "ADFTD":
        raise ValueError(dataset)
    channel = _unmasked_channel(model, x, mask)
    with torch.no_grad():
        temporal = model.temporal_encoder(x).mean(dim=1)
        z = channel + temporal
        return z, model.projector(z)


@contextlib.contextmanager
def isolated_dec(dataset):
    """Patches ALL DEC-only prediction sources, restores them on any error."""
    original_expand = repair_expand.forward_logits
    original_mcdt = mcdt.classify
    original_msci = msci.get_base
    try:
        if dataset == "APAVA":
            repair_expand.forward_logits = _dec_logits_apava
        elif dataset == "PTB":
            repair_expand.forward_logits = _dec_logits_ptb
        elif dataset == "ADFTD":
            mcdt.classify = _dec_logits_adftd
            msci.get_base = _dec_base_adftd
        elif dataset != "PTB-XL":
            raise ValueError(dataset)
        yield
    finally:
        repair_expand.forward_logits = original_expand
        mcdt.classify = original_mcdt
        msci.get_base = original_msci


def train_dec_only(args, dataset, seed):
    if dataset == "PTB-XL":
        print(f"REUSE canonical DEC checkpoint: {dataset} seed={seed}", flush=True)
        return
    checkpoint = train_checkpoint(args.train_root, dataset, seed)
    marker = checkpoint.parent / "TRAIN_COMPLETE.json"
    if checkpoint.is_file() and marker.is_file():
        prior = json.loads(marker.read_text())
        if prior.get("epochs") != args.epochs:
            raise RuntimeError(f"Training-epoch mismatch in {marker}")
        print(f"SKIP finished training: {dataset} seed={seed}", flush=True)
        return
    if checkpoint.exists():
        raise RuntimeError(
            f"Incomplete prior training at {checkpoint}. Keep it for recovery; "
            "choose a new --train-root to retrain safely."
        )
    params = argparse.Namespace(
        dataset=dataset, seed=seed, epochs=args.epochs,
        lr=args.lr, margin_weight=args.margin_weight,
        residual_limit=args.residual_limit, variant="EvidenceMargin",
        outdir=str(args.train_root),
    )
    print(f"START DECOnly TRAIN {dataset} seed={seed} epochs={args.epochs}", flush=True)
    with isolated_dec(dataset):
        if dataset in ("APAVA", "PTB"):
            train_expand.train(params)
        else:
            train_evidence.train(params)
    if not checkpoint.is_file():
        raise RuntimeError(f"Missing training output: {checkpoint}")
    marker.write_text(json.dumps({"dataset": dataset, "seed": seed,
                                  "epochs": args.epochs, "variant": "DECOnly"}))
    print(f"FINISHED DECOnly TRAIN {dataset} seed={seed}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def frozen_methods(dataset, seed, ratios, mask_seeds):
    modes = tuple(m for m in modes_for(dataset)
                  if m not in ("DECOnly", "WithoutOSP", "WithoutRBR", "Full"))
    if not modes:
        return pd.DataFrame()
    model, loader, device = official.load_test(dataset, seed)
    model.eval().requires_grad_(False)
    reference, topk = official.build_adapters(dataset, seed, model, loader, device)
    rows = []
    for ratio in ratios:
        for mask_seed in mask_seeds:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(mask_seed))
            all_y = []
            scores = {m: [] for m in modes}
            for batch in loader:
                x = batch[0].float().to(device)
                y = batch[1].to(device)
                xm, mask = official.apply_test_mask(x, ratio, generator)
                xr, _ = (reference.repair(xm, mask)
                         if dataset in ("ADFTD", "PTB-XL") else reference(xm, mask))
                if dataset == "PTB-XL":
                    representations = {
                        "TeChOriginal": model.temporal_encoder(xm).mean(dim=1),
                        "RepairBaseline": model.temporal_encoder(xr).mean(dim=1),
                    }
                else:
                    tokens = ad.get_channel_tokens(model, xm, mask)
                    unpooled = tokens.mean(dim=1)
                    observed = ad.observed_set_pool(tokens, mask)
                    # Original TeCh does not pass the availability mask into
                    # channel attention. The factorial 'no OSP' baseline does.
                    original = ad.get_channel_tokens(model, xm, None).mean(dim=1)
                    q = mask.float().mean(dim=1, keepdim=True)
                    if dataset == "PTB":
                        full_tokens = ad.get_channel_tokens(model, xr, torch.ones_like(mask))
                        compensated = full_tokens.mean(dim=1)
                        frac = (1.0 - q).to(compensated.dtype)
                        representations = {
                            "TeChOriginal": original,
                            "RepairBaseline": unpooled + frac * (compensated - unpooled),
                            "OSPOnly": observed + frac * (compensated - observed),
                        }
                    else:
                        raw_t = model.temporal_encoder(xm).mean(dim=1)
                        repair_t = model.temporal_encoder(xr).mean(dim=1)
                        q = q.to(repair_t.dtype)
                        representations = {
                            "TeChOriginal": original + raw_t,
                            "RepairBaseline": unpooled + repair_t,
                            "OSPOnly": observed + repair_t,
                            "RBROnly": unpooled + q * repair_t,
                            "WithoutDEC": observed + q * repair_t,
                        }
                logits = {m: model.projector(representations[m]) for m in modes}
                true = official.get_labels(dataset, y, next(iter(logits.values())).shape[-1], device)
                all_y.append(true.cpu().numpy())
                for mode in modes:
                    scores[mode].append(torch.softmax(logits[mode], dim=-1).cpu().numpy())
            true = np.concatenate(all_y)
            for mode in modes:
                record = dict(dataset=dataset, seed=seed, ratio=ratio,
                              mask_seed=mask_seed, method=mode)
                record.update(official.calculate_metrics(true, np.concatenate(scores[mode])))
                rows.append(record)
        print(f"{dataset} seed={seed} frozen-only ratio={ratio:.0%} done", flush=True)
    del model, loader, reference, topk
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def _canonical_evidence_path(dataset, seed, variant):
    return _ORIGINAL_EVIDENCE_CKPT(dataset, seed, variant)


_ORIGINAL_EVIDENCE_CKPT = cdc.evidence_ckpt


def evaluate_dec_only(args, dataset, seed):
    print(f"START DECOnly TEST {dataset} seed={seed}", flush=True)
    previous = pd.DataFrame()
    missing_ratios = args.ratios
    if dataset == "PTB-XL":
        sources = [Path(root) / "test_raw.csv" for root in (
            "logs/CDC_FOUR_10_30_TEST", "logs/CDC_FOUR_EVIDENCEMARGIN_TEST",
            "logs/CDC_FOUR_FINAL", "logs/CDC_FOUR_TEST")]
        previous = read_prior_tests(sources, dataset, seed, "EvidenceMargin",
                                    args.ratios, args.mask_seeds)
        missing_ratios = [ratio for ratio in args.ratios
                          if len(previous.loc[previous.ratio.round(8) == ratio]) != len(args.mask_seeds)]
        if not missing_ratios:
            print(f"REUSE PTB-XL canonical EvidenceMargin as DECOnly seed={seed}", flush=True)
            previous["method"] = "DECOnly"
            return previous
    original = cdc.evidence_ckpt
    try:
        if dataset != "PTB-XL":
            cdc.evidence_ckpt = lambda d, s, v: train_checkpoint(args.train_root, d, s)
        with isolated_dec(dataset):
            data = cdc.evaluate_seed(dataset, seed, "EvidenceMargin",
                                     missing_ratios, args.mask_seeds)
    finally:
        cdc.evidence_ckpt = original
    data = data.loc[data.method == "EvidenceMargin"].copy()
    if not previous.empty:
        data = pd.concat([previous, data], ignore_index=True)
    if data.empty:
        raise RuntimeError(f"No EvidenceMargin output for {dataset} seed={seed}")
    data["method"] = "DECOnly"
    return data


def evaluate_existing_variant(args, dataset, seed, mode):
    """Complete 10%/30% and verify 50%/70% on the frozen TEST masks."""
    if mode == "Full":
        source_method = "EvidenceMargin"
        sources = [Path(root) / "test_raw.csv" for root in (
            "logs/CDC_FOUR_10_30_TEST", "logs/CDC_FOUR_EVIDENCEMARGIN_TEST",
            "logs/CDC_FOUR_FINAL", "logs/CDC_FOUR_TEST")]
    else:
        source_method = "wo_osp" if mode == "WithoutOSP" else "wo_rbr"
        sources = [Path("logs/REMOVAL_ABLATION_TEST") / source_method /
                   dataset / f"seed{seed}.csv"]
    past = read_prior_tests(sources, dataset, seed, source_method,
                            args.ratios, args.mask_seeds)
    done_ratios = {ratio for ratio in args.ratios
                   if len(past.loc[past.ratio.round(8) == ratio]) == len(args.mask_seeds)}
    remaining = [ratio for ratio in args.ratios if ratio not in done_ratios]
    if not remaining:
        print(f"REUSE verified-format legacy TEST: {dataset} seed={seed} {mode}", flush=True)
        past["method"] = mode
        return past

    if mode == "Full":
        print(f"START Full TEST {dataset} seed={seed}, missing ratios={remaining}", flush=True)
        data = cdc.evaluate_seed(dataset, seed, "EvidenceMargin",
                                 remaining, args.mask_seeds)
        data = data.loc[data.method == "EvidenceMargin"].copy()
    else:
        if mode not in ("WithoutOSP", "WithoutRBR"):
            raise ValueError(mode)
        ablation = "wo_osp" if mode == "WithoutOSP" else "wo_rbr"
        checkpoint = (args.removal_root / ablation / dataset / f"seed{seed}"
                      / "EvidenceMargin_best.pth")
        params = argparse.Namespace(
            ablation=ablation, dataset=dataset, seed=seed, epochs=args.epochs,
            lr=args.lr, margin_weight=args.margin_weight,
            residual_limit=args.residual_limit,
            train_root=str(args.removal_root), ratios=remaining,
            mask_seeds=args.mask_seeds,
        )
        original_expand = repair_expand.forward_logits
        original_mcdt = mcdt.classify
        try:
            if not checkpoint.is_file():
                print(f"MISSING prior {mode}: train {dataset} seed={seed}", flush=True)
                removal.train_one(params)
            print(f"START {mode} TEST {dataset} seed={seed}, ratios={remaining}", flush=True)
            data = removal.test_one(params, dataset, seed)
        finally:
            repair_expand.forward_logits = original_expand
            mcdt.classify = original_mcdt
    data = pd.concat([past, data], ignore_index=True)
    if set(zip(data.ratio.round(8), data.mask_seed.astype(int))) != expected_keys(args.ratios, args.mask_seeds):
        raise RuntimeError(f"Incomplete TEST coverage: {dataset} seed={seed} {mode}")
    data["method"] = mode
    return data


def read_prior_tests(paths, dataset, seed, method, ratios, mask_seeds):
    """Reuse exact frozen TEST seeds only; reject incompatible duplicates."""
    frames = []
    columns = ["dataset", "seed", "ratio", "mask_seed", "method",
               "MacroF1", "Accuracy", "AUROC"]
    for path in paths:
        if not path.is_file():
            continue
        source = pd.read_csv(path)
        if not set(columns).issubset(source.columns):
            continue
        source = source.loc[(source.dataset == dataset) & (source.seed == seed)
                            & (source.method == method)
                            & source.ratio.round(8).isin(ratios)
                            & source.mask_seed.isin(mask_seeds), columns]
        if not source.empty:
            frames.append(source)
    if not frames:
        return pd.DataFrame(columns=columns).astype({
            "seed": "int64",
            "ratio": "float64",
            "mask_seed": "int64",
        })
    all_found = pd.concat(frames, ignore_index=True)
    for (_, _), group in all_found.groupby(["ratio", "mask_seed"]):
        vals = group[["MacroF1", "Accuracy", "AUROC"]].to_numpy(dtype=float)
        if not np.allclose(vals, vals[:1], atol=1e-6, rtol=0, equal_nan=True):
            raise RuntimeError("Conflicting legacy TEST metrics; do not silently merge")
    all_found = all_found.drop_duplicates(["ratio", "mask_seed"]).copy()
    # Only reuse complete ratios: the old TEST protocol repeats each ratio
    # on ALL five frozen mask seeds, then averages within training seed.
    complete = [ratio for ratio in ratios
                if set(all_found.loc[all_found.ratio.round(8) == ratio, "mask_seed"]) == set(mask_seeds)]
    return all_found.loc[all_found.ratio.round(8).isin(complete)].copy()


def expected_keys(ratios, mask_seeds):
    return {(float(r), int(ms)) for r in ratios for ms in mask_seeds}


def checked_existing(path, mode, args):
    if not path.is_file():
        return False
    frame = pd.read_csv(path)
    required = {"dataset", "seed", "ratio", "mask_seed", "method",
                "MacroF1", "Accuracy", "AUROC"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"Existing CSV missing columns: {path}")
    expected_seed = int(path.stem.split("_", 1)[0].removeprefix("seed"))
    if set(frame.dataset) != {path.parent.name} or set(frame.seed.astype(int)) != {expected_seed}:
        raise RuntimeError(f"Existing CSV dataset/seed mismatch: {path}")
    keys = list(zip(frame.ratio.round(8), frame.mask_seed.astype(int)))
    if (set(keys) != expected_keys(args.ratios, args.mask_seeds)
            or len(keys) != len(set(keys)) or set(frame.method) != {mode}):
        raise RuntimeError(f"Existing CSV has incompatible TEST protocol: {path}")
    return True


def save_one(frame, root, dataset, seed, mode):
    selected = frame.loc[frame.method == mode].copy()
    if selected.empty:
        raise RuntimeError(f"Missing {mode} output for {dataset} seed={seed}")
    folder = root / dataset
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"seed{seed}_{mode}.csv"
    temp = path.with_suffix(".tmp")
    selected.to_csv(temp, index=False)
    temp.replace(path)
    print(f"SAVED {path} ({len(selected)} rows)", flush=True)


def summarize(args):
    paths = [args.test_root / ds / f"seed{seed}_{mode}.csv"
             for ds in args.datasets for seed in args.seeds
             for mode in active_modes(args, ds)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing TEST outputs:\n" + "\n".join(missing))
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    raw.to_csv(args.test_root / "test_raw.csv", index=False)
    cols = ["MacroF1", "Accuracy", "AUROC"]
    by_seed = raw.groupby(["dataset", "method", "ratio", "seed"], as_index=False)[cols].mean()
    by_seed.to_csv(args.test_root / "test_by_trainseed.csv", index=False)
    summary = by_seed.groupby(["dataset", "method", "ratio"])[cols].agg(["mean", "std"])
    summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(args.test_root / "test_summary.csv", index=False)
    print("\n===== SINGLE-MODULE MACRO-F1: MEAN ± SD ACROSS TRAIN SEEDS =====", flush=True)
    for dataset in args.datasets:
        sub = summary.loc[summary.dataset == dataset].copy()
        sub["MacroF1"] = sub.apply(
            lambda r: f"{r.MacroF1_mean:.3f} ± {r.MacroF1_std:.3f}", axis=1)
        print(f"\n{dataset}\n" + sub.pivot(index="method", columns="ratio",
                                           values="MacroF1").to_string(), flush=True)
    print("RESULT:", args.test_root / "test_summary.csv", flush=True)
    print("ALL SINGLE-MODULE ABLATIONS FINISHED", flush=True)


def preflight(args):
    missing = []
    for dataset in args.datasets:
        for seed in args.seeds:
            backbone = Path("saved_checkpoints") / f"{dataset}_TeCh_seed{seed}_clean.pth"
            if not backbone.is_file():
                missing.append(str(backbone))
            repair_path, topk_path = official.checkpoint_paths(dataset, seed)
            if not repair_path.is_file():
                missing.append(str(repair_path))
            if topk_path is not None and not topk_path.is_file():
                missing.append(str(topk_path))
            if dataset == "PTB-XL":
                original_dec = _canonical_evidence_path(dataset, seed, "EvidenceMargin")
                if not original_dec.is_file():
                    missing.append(str(original_dec))
    if missing:
        raise FileNotFoundError("Preflight: missing checkpoints:\n" + "\n".join(missing))
    print("PREFLIGHT OK: frozen backbone, Repair and required DEC checkpoints", flush=True)


def run(args):
    preflight(args)
    print("PLAN:", args.datasets, "seeds=", args.seeds,
          "ratios=", args.ratios, "mask_seeds=", args.mask_seeds,
          "epochs=", args.epochs, flush=True)
    if args.check:
        return
    args.test_root.mkdir(parents=True, exist_ok=True)
    protocol_path = args.test_root / "protocol.json"
    protocol = dict(datasets=args.datasets, seeds=args.seeds, ratios=args.ratios,
                    mask_seeds=args.mask_seeds, epochs=args.epochs,
                    train_root=str(args.train_root), removal_root=str(args.removal_root),
                    modes="factorial_fixed_repair_v2")
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise RuntimeError(f"Existing output uses another protocol: {protocol_path}")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2))
    for dataset in args.datasets:
        modes = active_modes(args, dataset)
        for seed in args.seeds:
            dec_path = args.test_root / dataset / f"seed{seed}_DECOnly.csv"
            frozen_modes = [m for m in modes
                            if m not in ("DECOnly", "WithoutOSP", "WithoutRBR", "Full")]
            frozen_missing = [m for m in frozen_modes if not checked_existing(
                args.test_root / dataset / f"seed{seed}_{m}.csv", m, args)]
            if frozen_missing:
                frozen = frozen_methods(dataset, seed, args.ratios, args.mask_seeds)
                for mode in frozen_missing:
                    save_one(frozen, args.test_root, dataset, seed, mode)
            else:
                print(f"SKIP frozen variants {dataset} seed={seed}", flush=True)
            if not checked_existing(dec_path, "DECOnly", args):
                train_dec_only(args, dataset, seed)
                dec = evaluate_dec_only(args, dataset, seed)
                save_one(dec, args.test_root, dataset, seed, "DECOnly")
            else:
                print(f"SKIP DECOnly {dataset} seed={seed}", flush=True)
            for mode in ("WithoutOSP", "WithoutRBR", "Full"):
                if mode not in modes:
                    continue
                path = args.test_root / dataset / f"seed{seed}_{mode}.csv"
                if checked_existing(path, mode, args):
                    print(f"SKIP {mode} {dataset} seed={seed}", flush=True)
                    continue
                result = evaluate_existing_variant(args, dataset, seed, mode)
                save_one(result, args.test_root, dataset, seed, mode)
            print(f"COMPLETE {dataset} seed={seed}", flush=True)
    summarize(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("smoke", "full"), required=True)
    p.add_argument("--check", action="store_true", help="Read-only checkpoint preflight")
    p.add_argument("--datasets", nargs="+", choices=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--ratios", nargs="+", type=float)
    p.add_argument("--mask-seeds", nargs="+", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--margin-weight", type=float, default=0.1)
    p.add_argument("--residual-limit", type=float, default=0.5)
    p.add_argument("--train-root", type=Path)
    p.add_argument("--removal-root", type=Path, default=Path("logs/REMOVAL_ABLATION_TRAIN"))
    p.add_argument("--test-root", type=Path)
    args = p.parse_args()
    if args.phase == "smoke":
        args.datasets = args.datasets or ["APAVA"]
        args.seeds = args.seeds or [42]
        args.ratios = args.ratios or [0.5]
        args.mask_seeds = args.mask_seeds or [2026]
        args.epochs = args.epochs or 1
        args.train_root = args.train_root or Path("logs/CDC_SINGLE_MODULE_SMOKE_TRAIN")
        args.test_root = args.test_root or Path("logs/CDC_SINGLE_MODULE_SMOKE_TEST")
    else:
        args.datasets = args.datasets or list(DATASETS)
        args.seeds = args.seeds or list(SEEDS)
        args.ratios = args.ratios or list(RATIOS)
        args.mask_seeds = args.mask_seeds or list(MASK_SEEDS)
        args.epochs = args.epochs or 5
        args.train_root = args.train_root or Path("logs/CDC_SINGLE_MODULE_V1_TRAIN")
        args.test_root = args.test_root or Path("logs/CDC_SINGLE_MODULE_V1_TEST")
    if args.epochs <= 0 or args.margin_weight < 0 or args.residual_limit <= 0:
        p.error("Invalid epochs/margin-weight/residual-limit")
    if args.residual_limit != 0.5:
        p.error("Frozen DEC evaluator uses residual-limit=0.5; keep the published protocol")
    if any(r <= 0 or r >= 1 for r in args.ratios):
        p.error("All ratios must be between 0 and 1")
    run(args)


if __name__ == "__main__":
    main()
