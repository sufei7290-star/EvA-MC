def rebalance(channel, temporal, mask):
    # Only the temporal branch is scaled by the observed fraction.
    q = mask.float().mean(dim=1, keepdim=True).to(temporal.dtype)
    return channel + q * temporal
