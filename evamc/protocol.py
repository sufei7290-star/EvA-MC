from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score,
)

from evamc import backbone as ad
from evamc import masking
from evamc import repair_adftd_ptbxl as rr
from evamc import repair_apava_ptb as ex
from evamc import train_topk as mc

DATASETS = ["APAVA", "ADFTD", "PTB", "PTB-XL"]
SEEDS = [42, 43, 44, 45, 46]
RATIOS = [0.0, 0.1, 0.3, 0.5, 0.7]
MASK_SEEDS = [2026, 2027, 2028, 2029, 2030]


METHODS = {
    "APAVA": ["Base", "Repair"],
    "ADFTD": ["Base", "Repair", "TopK"],
    "PTB": ["Base", "Repair"],
    "PTB-XL": ["Base", "Repair", "TopK"],
}


def checkpoint_paths(dataset, seed):
    if dataset in ["ADFTD", "PTB-XL"]:
        repair_path = (
            Path("logs/REPAIR_ONLY_INDEPENDENT")
            / dataset / f"seed{seed}"
            / "Repair_best.pth"
        )

        topk_path = (
            Path("logs/MCDT_STAGE1")
            / dataset / f"seed{seed}"
            / "TopK_best.pth"
        )

        return repair_path, topk_path

    repair_path = (
        Path("logs/REPAIR_EXPAND")
        / dataset / f"seed{seed}"
        / "Repair_best.pth"
    )

    return repair_path, None


def load_test(dataset, seed):
    if dataset in ["ADFTD", "PTB-XL"]:
        return masking.load(dataset, seed, "TEST")

    return ad.load_model(
        dataset, seed, 0, "TEST"
    )


def get_labels(dataset, y, num_classes, device):
    if dataset in ["ADFTD", "PTB-XL"]:
        result = masking.get_labels(
            dataset, y, num_classes
        )
    else:
        result = ad.label_indices(
            y, dataset, num_classes
        )

    return torch.as_tensor(
        result, device=device,
        dtype=torch.long
    ).reshape(-1)


def build_adapters(dataset, seed, backbone,
                   loader, device):

    sample = next(iter(loader))[0].float().to(device)

    C = sample.shape[-1]
    rp, tp = checkpoint_paths(dataset, seed)

    if dataset in ["ADFTD", "PTB-XL"]:
        full_mask = torch.ones(
            sample.shape[0], C,
            dtype=torch.bool, device=device
        )

        with torch.no_grad():
            z, logits = masking.get_base(
                dataset, backbone,
                sample, full_mask
            )

        reference = rr.RepairClassifier(
            channels=C,
            dim=z.shape[-1],
            classes=logits.shape[-1],
            variant="Repair",
        ).to(device)

        reference.load_state_dict(
            torch.load(
                rp, map_location=device,
                weights_only=True
            ),
            strict=True
        )

        topk = mc.MCDT(
            channels=C,
            mode="TopK",
            k=3,
        ).to(device)

        topk.load_state_dict(
            torch.load(
                tp, map_location=device,
                weights_only=True
            ),
            strict=True
        )

    else:
        reference = rr.ChannelRepair(C).to(device)

        reference.load_state_dict(
            torch.load(
                rp, map_location=device,
                weights_only=True
            ),
            strict=True
        )

        topk = None

    reference.eval()
    reference.requires_grad_(False)

    if topk is not None:
        topk.eval()
        topk.requires_grad_(False)

    return reference, topk


def apply_test_mask(x, ratio, generator):
    # 0% 缺失必须保持所有通道有效
    if ratio == 0.0:
        mask = torch.ones(
            x.shape[0], x.shape[-1],
            dtype=torch.bool, device=x.device
        )
        return x, mask

    # 复用之前外部基线实验的逐样本随机缺失函数
    xm, mask = ad.apply_missing(
        x, ratio, generator
    )

    assert mask.dtype == torch.bool
    assert mask.shape == (x.shape[0], x.shape[-1])

    return xm, mask


def forward_methods(
    dataset, model, reference, topk, xm, mask
):
    outputs = {}

    if dataset in ["ADFTD", "PTB-XL"]:
        # 与之前 MCDT VAL 实验完全一致
        _, base_logits = masking.get_base(
            dataset, model, xm, mask
        )

        xr, _ = reference.repair(xm, mask)

        repair_logits = mc.classify(
            dataset, model, xm, mask, xr
        )

        delta = topk(xm, mask)

        topk_logits = mc.classify(
            dataset, model, xm, mask,
            xr + delta
        )

        outputs["Base"] = base_logits
        outputs["Repair"] = repair_logits
        outputs["TopK"] = topk_logits

    else:
        # 与 APAVA/PTB 的 repair_apava_ptb.py 一致
        xr, _ = reference(xm, mask)

        base_logits = ex.forward_logits(
            model, dataset,
            xm, mask, xm, False
        )

        repair_logits = ex.forward_logits(
            model, dataset,
            xm, mask, xr, True
        )

        outputs["Base"] = base_logits
        outputs["Repair"] = repair_logits

    return outputs


def calculate_metrics(y, prob):
    pred = prob.argmax(axis=1)
    K = prob.shape[1]

    result = {
        "MacroF1": 100 * f1_score(
            y, pred,
            labels=np.arange(K),
            average="macro",
            zero_division=0,
        ),
        "Accuracy": 100 * accuracy_score(y, pred),
    }

    try:
        if K == 2:
            auc = roc_auc_score(y, prob[:, 1])
        else:
            auc = roc_auc_score(
                y, prob,
                labels=np.arange(K),
                average="macro",
                multi_class="ovr",
            )

        result["AUROC"] = 100 * auc

    except ValueError:
        result["AUROC"] = np.nan

    return result
