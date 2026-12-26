import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from thop import profile

torch.set_num_threads(2)

DATASETS = ("APAVA", "ADFTD", "PTB", "PTB-XL")
MODELS = (
    "TimesNet", "ModernTCN", "Medformer",
    "MedGNN", "MambaSL", "TeCh", "EvA-MC"
)
CLASSES = {
    "APAVA": 2, "ADFTD": 3,
    "PTB": 2, "PTB-XL": 5
}
ROOT = Path("logs/EvA_MC_EFFICIENCY_V1/flops")
ROOT.mkdir(parents=True, exist_ok=True)


def get_sample(dataset):
    from evamc import protocol as official

    backbone, loader, device = official.load_test(dataset, 42)

    if torch.device(device).type != "cpu":
        raise RuntimeError("GPU access is not permitted")

    batch = next(iter(loader))
    x = batch[0][:1].float().to("cpu")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)

    xm, mask = official.apply_test_mask(x, 0.5, gen)

    return backbone, loader, batch, xm, mask


def base_logits(dataset, model, xm, mask):
    if dataset in ("ADFTD", "PTB-XL"):
        from evamc import masking as old
        _, logits = old.get_base(dataset, model, xm, mask)
        return logits

    from evamc import repair_apava_ptb as expand
    return expand.forward_logits(
        model, dataset, xm, mask, xm, False
    )


def classify_repaired(dataset, model, xm, mask, xr):
    if dataset in ("ADFTD", "PTB-XL"):
        from evamc import train_topk as mcdt
        return mcdt.classify(dataset, model, xm, mask, xr)

    from evamc import repair_apava_ptb as expand
    return expand.forward_logits(
        model, dataset, xm, mask, xr, True
    )


class NativeWrapper(nn.Module):
    def __init__(self, dataset, backbone, reference=None, dec=None):
        super().__init__()
        self.dataset = dataset
        self.backbone = backbone
        self.reference = reference
        self.dec = dec

    def forward(self, xm, mask):
        base = base_logits(
            self.dataset, self.backbone, xm, mask
        )

        if self.reference is None:
            return base

        if self.dataset in ("ADFTD", "PTB-XL"):
            xr, _ = self.reference.repair(xm, mask)
        else:
            xr, _ = self.reference(xm, mask)

        repaired = classify_repaired(
            self.dataset, self.backbone, xm, mask, xr
        )

        delta = self.dec(xm, mask, base, repaired)

        return classify_repaired(
            self.dataset, self.backbone,
            xm, mask, xr + delta
        )


class ExternalWrapper(nn.Module):
    def __init__(self, model, pad, classes):
        super().__init__()
        self.model = model
        self.pad = pad
        self.classes = classes

    def forward(self, x):
        from experiments import external_baseline_scenarios as ext
        return ext.forward_logits(
            self.model, x, self.pad, self.classes
        )


def build_native(dataset, method):
    from evamc import protocol as official

    backbone, loader, batch, xm, mask = get_sample(dataset)
    backbone.eval().requires_grad_(False)

    if method == "TeCh":
        return NativeWrapper(dataset, backbone), (xm, mask)

    from evamc import evaluate as ev

    reference, topk = official.build_adapters(
        dataset, 42, backbone, loader, "cpu"
    )

    dec = ev.load_evidence(
        dataset, 42, "EvidenceMargin",
        backbone, loader, "cpu"
    )

    reference.eval()
    dec.eval()

    return (
        NativeWrapper(dataset, backbone, reference, dec),
        (xm, mask)
    )


def build_external(dataset, method):
    import gc
    from experiments import external_baseline_scenarios as ext

    backbone, loader, batch, xm, mask = get_sample(dataset)

    # Obtain original native batch and padding information.
    x, y, pad = ext.batch_to_inputs(
        batch, "cpu", dataset, CLASSES[dataset]
    )

    x = x[:1].float()
    if isinstance(pad, torch.Tensor):
        pad = pad[:1]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)

    from evamc import protocol as official
    xm, mask = official.apply_test_mask(x, 0.5, gen)

    del backbone
    gc.collect()

    shape = (x.shape[1], x.shape[2], CLASSES[dataset])
    ckpt = (
        Path("logs/CDC_EXTERNAL_RETRAIN_V1")
        / method / dataset / "seed42" / "best.pth"
    )

    payload = ext.checkpoint_info(
        ckpt, method, dataset, 42, shape
    )

    vendor = Path.home() / "sf/CDC_Baselines_Sources"

    model_class, src = ext.import_external(method, vendor)
    model = model_class(
        argparse.Namespace(**payload["config"])
    ).to("cpu")

    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval().requires_grad_(False)

    return ExternalWrapper(
        model, pad, CLASSES[dataset]
    ), (xm,)


def run(dataset, method):
    out = ROOT / f"{dataset}_{method}.json"

    if out.exists():
        print("[SKIP]", dataset, method, flush=True)
        return

    record = {
        "dataset": dataset,
        "model": method,
        "seed": 42,
        "missing_ratio": 0.5,
        "batch_size": 1,
        "device": "cpu",
        "tool": "THOP",
        "status": "pending",
    }

    if method == "MambaSL":
        record["status"] = "unsupported_cpu"
        record["note"] = (
            "MambaSL uses CUDA/Triton selective scan. "
            "No CPU THOP estimate is reported."
        )
    else:
        try:
            if method in ("TeCh", "EvA-MC"):
                wrapper, inputs = build_native(dataset, method)
            else:
                wrapper, inputs = build_external(dataset, method)

            wrapper.eval()

            if any(p.device.type != "cpu" for p in wrapper.parameters()):
                raise RuntimeError("Model parameters not on CPU")

            with torch.no_grad():
                # Verify that the actual inference path runs.
                output = wrapper(*inputs)

                if not isinstance(output, torch.Tensor):
                    raise RuntimeError("Forward did not return Tensor logits")

                if output.shape != (1, CLASSES[dataset]):
                    raise RuntimeError(
                        f"Unexpected output shape: {tuple(output.shape)}"
                    )

                macs, params = profile(
                    wrapper,
                    inputs=inputs,
                    verbose=False,
                )

            record.update({
                "status": "partial_thop",
                "thop_macs": float(macs),
                "thop_gmacs": float(macs / 1e9),
                "thop_params": float(params),
                "note": (
                    "THOP may omit functional attention, "
                    "matmul, normalization and custom operations. "
                    "Not validated total FLOPs."
                ),
            })

        except Exception:
            record["status"] = "error"
            record["error"] = traceback.format_exc()

    out.write_text(
        json.dumps(record, indent=2),
        encoding="utf-8"
    )

    print(
        f"[{record['status']}] {dataset} {method} "
        f"GMACs={record.get('thop_gmacs', 'N/A')}",
        flush=True
    )

    if record["status"] == "error":
        print(record["error"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    a = p.parse_args()
    run(a.dataset, a.model)
