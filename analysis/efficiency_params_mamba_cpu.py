import os
# CUDA driver visible for Triton import; model remains on CPU.

import argparse
import gc
import json
from pathlib import Path

import torch

# CUDA may be available, but no GPU inference is performed.

torch.set_num_threads(2)

from experiments import external_baseline_scenarios as ext

DATA = {
    "APAVA": (256, 16, 2),
    "ADFTD": (256, 19, 3),
    "PTB": (300, 15, 2),
    "PTB-XL": (250, 12, 5),
}

ROOT = Path("logs/EvA_MC_EFFICIENCY_V1")
ROOT.mkdir(parents=True, exist_ok=True)

def count_params(*modules):
    seen = set()
    total = 0

    for module in modules:
        if module is None:
            continue
        if not isinstance(module, torch.nn.Module):
            raise TypeError(
                f"Cannot count parameters of {type(module)}"
            )
        for p in module.parameters():
            if id(p) not in seen:
                total += p.numel()
                seen.add(id(p))
    return total

def external_model(name, dataset):
    shape = DATA[dataset]

    path = (
        Path("logs/CDC_EXTERNAL_RETRAIN_V1")
        / name / dataset / "seed42" / "best.pth"
    )
    if not path.is_file():
        raise FileNotFoundError(path)

    payload = ext.checkpoint_info(
        path, name, dataset, 42, shape
    )

    vendor = Path.home() / "sf/CDC_Baselines_Sources"
    model_class, source = ext.import_external(name, vendor)

    model = model_class(
        argparse.Namespace(**payload["config"])
    )

    model.load_state_dict(
        payload["state_dict"], strict=True
    )

    # MambaSL may initialize parameters on CUDA internally.
    # Move the loaded model back to CPU before counting.
    model = model.to("cpu")

    assert all(
        p.device.type == "cpu"
        for p in model.parameters()
    ), "Some parameters are still on GPU"

    assert all(
        b.device.type == "cpu"
        for b in model.buffers()
    ), "Some buffers are still on GPU"

    return {
        "dataset": dataset,
        "model": name,
        "seed": 42,
        "params": count_params(model),
        "components": "external_classifier",
        "checkpoint": str(path),
        "input_shape": list(shape),
    }

def native_models(dataset):
    from evamc import protocol as official
    from evamc import evaluate as ev
    from evamc.train_adftd_ptbxl import EvidenceResidual

    backbone, loader, device = official.load_test(
        dataset, 42
    )
    if torch.device(device).type != "cpu":
        raise RuntimeError("Native loader did not use CPU")

    backbone.eval()

    reference, topk = official.build_adapters(
        dataset, 42, backbone, loader, device
    )

    if not isinstance(reference, torch.nn.Module):
        raise RuntimeError(
            "Repair wrapper is not nn.Module. "
            "Inspect its actual module before counting."
        )

    channels = DATA[dataset][1]
    classes = DATA[dataset][2]

    dec = EvidenceResidual(
        channels,
        classes,
        conditioned=True,
        hidden=64,
        limit=0.5,
    )

    checkpoint = ev.evidence_ckpt(
        dataset, 42, "EvidenceMargin"
    )

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    dec.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )

    base_n = count_params(backbone)
    repair_n = count_params(reference)
    dec_n = count_params(dec)
    total_n = count_params(backbone, reference, dec)

    return [
        {
            "dataset": dataset,
            "model": "TeCh",
            "seed": 42,
            "params": base_n,
            "components": "backbone",
            "input_shape": list(DATA[dataset]),
        },
        {
            "dataset": dataset,
            "model": "EvA-MC",
            "seed": 42,
            "params": total_n,
            "backbone_params": base_n,
            "repair_params": repair_n,
            "dec_params": dec_n,
            "components": "backbone+repair+DEC",
            "input_shape": list(DATA[dataset]),
            "checkpoint": str(checkpoint),
        },
    ]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATA)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    if args.model == "Native":
        results = native_models(args.dataset)
    else:
        results = [external_model(args.model, args.dataset)]

    for result in results:
        name = result["model"]
        path = ROOT / f"{args.dataset}_{name}.json"

        if path.exists():
            old = json.loads(path.read_text())
            if old != result:
                raise RuntimeError(
                    f"Existing result differs: {path}"
                )
        else:
            path.write_text(
                json.dumps(result, indent=2),
                encoding="utf-8",
            )

        print(
            f"[OK] {args.dataset:7s} "
            f"{name:10s} "
            f"Params={result['params']/1e6:.4f} M",
            flush=True,
        )

    gc.collect()

if __name__ == "__main__":
    main()
