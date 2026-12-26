from types import SimpleNamespace

import torch

def build_args(seed, gpu):
    return SimpleNamespace(
        model="TeCh",
        data="APAVA",

        root_path="./dataset/APAVA/",
        data_path="",

        seq_len=96,
        patch_len=1,
        enc_in=7,

        d_model=256,
        n_heads=8,

        t_layer=6,
        v_layer=6,

        dropout=0.0,

        augmentations=(
            "flip0.2,frequency0.2,jitter0.,"
            "mask0.,channel0.,drop0.4"
        ),

        num_workers=0,
        batch_size=128,

        itr=1,
        train_epochs=40,
        patience=20,

        learning_rate=1e-4,

        loss="MSE",
        lradj="constant",

        use_amp=False,

        use_gpu=torch.cuda.is_available(),
        gpu=gpu,

        use_multi_gpu=False,
        devices=str(gpu),

        seed=seed,

        mask_aware_core=True,
    )



