from pathlib import Path
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]

from exp.exp_classification import Exp_Classification
from evamc.config_apava import build_args as apava_args
from evamc.config_adftd import build_args as adftd_args
from evamc.features import (
    set_seed, get_channel_tokens, get_temporal, observed_set_pool
)


def build_args(dataset, seed, gpu):
    if dataset == "ADFTD":
        args = adftd_args(seed)
        args.gpu = gpu
        return args

    args = apava_args(seed, gpu)

    if dataset == "PTB":
        args.data = "PTB"
        args.root_path = "./dataset/PTB/"
        args.d_model = 256
        args.t_layer = 0
        args.v_layer = 3
        args.augmentations = (
            "flip0.,frequency0.,jitter0.,"
            "mask0.,channel0.4,drop0."
        )

    return args


def label_indices(label, dataset, n_classes):
    if dataset == "ADFTD" and label.ndim == 2:
        return label[:, 0].long()

    if label.ndim == 1:
        return label.long()

    if label.shape[-1] == n_classes:
        return label.argmax(dim=-1).long()

    return label.reshape(-1).long()


def apply_missing(x, ratio, generator):
    B, T, C = x.shape
    k = int(ratio * C + 0.5)

    if k == 0:
        return x, None

    k = max(1, min(C - 1, k))

    mask = torch.ones(B, C, dtype=torch.bool)

    for i in range(B):
        idx = torch.randperm(C, generator=generator)[:k]
        mask[i, idx] = False

    mask = mask.to(x.device)
    x_missing = x * mask[:, None, :].to(x.dtype)

    return x_missing, mask


def load_model(dataset, seed, gpu, split):
    set_seed(seed)
    exp = Exp_Classification(build_args(dataset, seed, gpu))

    data, old_loader = exp._get_data(flag=split)

    # Fixed sample order; no dropped evaluation samples.
    loader = DataLoader(
        data,
        batch_size=old_loader.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=old_loader.collate_fn,
    )

    ckpt = ROOT / "saved_checkpoints" / (
        f"{dataset}_TeCh_seed{seed}_clean.pth"
    )

    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    state = torch.load(
        ckpt,
        map_location=exp.device,
        weights_only=False,
    )

    if isinstance(state, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    exp.model.load_state_dict(state, strict=True)

    model = (
        exp.model.module
        if hasattr(exp.model, "module")
        else exp.model
    )

    model.eval()

    return model, loader, exp.device
