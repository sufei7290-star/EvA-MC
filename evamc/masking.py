import torch

from models.modules.rbr import rebalance
from evamc import backbone as ad
from evamc import backbone_ptbxl as px


def load(dataset, seed, split):
    if dataset == "ADFTD":
        return ad.load_model("ADFTD", seed, 0, split)
    return px.load_model(seed, split)


@torch.no_grad()
def get_base(dataset, model, x, mask):
    if dataset == "ADFTD":
        channel_tokens = ad.get_channel_tokens(
            model, x, mask
        )
        h_c = ad.observed_set_pool(channel_tokens, mask)
        h_t = ad.get_temporal(model, x)
        z = rebalance(h_c, h_t, mask)
    else:
        z = model.temporal_encoder(x).mean(dim=1)

    logits = model.projector(z)
    return z, logits


def get_labels(dataset, y, n_classes):
    if dataset == "ADFTD":
        return ad.label_indices(
            y, "ADFTD", n_classes
        ).long()
    return px.parse_labels(y, n_classes).long()


def random_missing(x, generator):
    B, T, C = x.shape
    rates = torch.tensor(
        [0.1, 0.3, 0.5, 0.7]
    )

    selected = torch.randint(
        len(rates), (B,), generator=generator
    )
    k = (rates[selected] * C + 0.5).long()
    k = k.clamp(1, C - 1)

    scores = torch.rand(
        B, C, generator=generator
    )
    rank = scores.argsort(dim=1).argsort(dim=1)

    mask = (rank >= k[:, None]).to(x.device)

    return x * mask[:, None, :].to(x.dtype), mask


def fixed_missing(x, ratio, mask_seed):
    B, T, C = x.shape
    k = max(1, min(C - 1, int(ratio * C + 0.5)))

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(mask_seed))

    missing = torch.randperm(
        C, generator=generator
    )[:k].to(x.device)

    mask = torch.ones(
        B, C, dtype=torch.bool, device=x.device
    )
    mask[:, missing] = False

    return x * mask[:, None, :].to(x.dtype), mask
