def observed_set_pool(
    tokens,
    mask,
):
    if mask is None:
        return tokens.mean(
            dim=1
        )

    mask_f = mask.to(
        dtype=tokens.dtype
    ).unsqueeze(-1)

    return (
        (tokens * mask_f).sum(dim=1)
        /
        mask_f.sum(dim=1).clamp_min(1.0)
    )
