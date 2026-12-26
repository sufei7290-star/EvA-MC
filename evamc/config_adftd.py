from types import SimpleNamespace

import torch


def build_args(seed):
    return SimpleNamespace(
        model="TeCh",
        data="ADFTD",

        root_path="./dataset/ADFTD/",
        data_path="",

        seq_len=96,
        patch_len=1,
        enc_in=7,

        d_model=128,
        n_heads=8,

        t_layer=6,
        v_layer=6,

        dropout=0.0,

        augmentations=(
            "flip0.,frequency0.,jitter0.,"
            "mask0.25,channel0.,drop0."
        ),

        num_workers=0,
        batch_size=128,

        itr=1,
        train_epochs=6,
        patience=6,

        learning_rate=3e-5,

        loss="MSE",
        lradj="constant",

        use_amp=False,

        use_gpu=torch.cuda.is_available(),
        gpu=0,

        use_multi_gpu=False,
        devices="0",

        seed=seed,

        mask_aware_core=True,
    )
