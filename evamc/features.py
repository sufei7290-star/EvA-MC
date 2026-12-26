import random
import numpy as np
import torch
from models.modules.osp import observed_set_pool


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_channel_tokens(
    model,
    x,
    channel_mask,
):
    embedded = model.channel_encoder[0](
        x
    )

    tokens = model.channel_encoder[1](
        embedded,
        token_mask=channel_mask
    )

    return tokens


def get_temporal(
    model,
    x,
):
    return model.temporal_encoder(
        x
    ).mean(dim=1)
