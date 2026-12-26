from pathlib import Path
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]

from exp.exp_classification import Exp_Classification
from evamc.config_apava import (
    build_args as base_args
)
from evamc.features import set_seed


def build_args(seed):
    args = base_args(seed, 0)

    args.data = "PTB-XL"
    args.root_path = "./dataset/PTB-XL/"
    args.data_path = ""

    args.t_layer = 5
    args.v_layer = 0
    args.d_model = 128
    args.patch_len = 8
    args.batch_size = 128
    args.learning_rate = 1e-4
    args.dropout = 0.0
    args.train_epochs = 20
    args.patience = 20
    args.lradj = "constant"

    args.augmentations = (
        "flip0.,frequency0.,jitter0.,"
        "mask0.2,channel0.4,drop0.4"
    )

    return args


def parse_labels(y, classes):
    if y.ndim == 1:
        result = y.long()
    elif y.ndim == 2 and y.shape[1] == classes:
        result = y.argmax(dim=1).long()
    elif y.ndim == 2:
        result = y[:, 0].long()
    else:
        raise ValueError(f"Invalid label shape: {y.shape}")

    if (result < 0).any() or (result >= classes).any():
        raise ValueError("Invalid class indices")

    return result


def load_model(seed, split):
    set_seed(seed)

    exp = Exp_Classification(build_args(seed))

    dataset, old_loader = exp._get_data(flag=split)

    loader = DataLoader(
        dataset,
        batch_size=old_loader.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=old_loader.collate_fn,
    )

    path = ROOT / "saved_checkpoints" / (
        f"PTB-XL_TeCh_seed{seed}_clean.pth"
    )

    state = torch.load(
        path,
        map_location=exp.device,
        weights_only=True,
    )

    exp.model.load_state_dict(state, strict=True)

    model = (
        exp.model.module
        if hasattr(exp.model, "module")
        else exp.model
    )

    assert int(model.t_layer) == 5
    assert int(model.v_layer) == 0

    model.eval()

    return model, loader, exp.device
