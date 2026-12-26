import torch
from torch import nn
import torch.nn.functional as F


def evidence_logits(s):
    s = s.detach()
    return torch.tanh(s - s.mean(dim=-1, keepdim=True))


class EvidenceResidual(nn.Module):
    """Patient-signal residual, optionally conditioned on observed logits.

    Unlike TopK, there is no attention, donor selection or generic gate.
    At inference only the actually observed signals and predicted logits are used.
    """

    def __init__(self, channels, classes, conditioned=True, hidden=64, limit=0.5):
        super().__init__()
        self.conditioned = conditioned
        self.limit = limit
        self.encoder = nn.Sequential(
            nn.Conv1d(channels * 2, hidden, 1), nn.GELU(),
            nn.Conv1d(hidden, hidden, 9, padding=4), nn.GELU(),
        )
        self.conditioner = nn.Sequential(
            nn.Linear(3 * classes + 1, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * hidden),
        )
        self.output = nn.Conv1d(hidden, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, xm, mask, base_logits, repair_logits):
        b, t, c = xm.shape
        if mask.shape != (b, c) or mask.dtype != torch.bool:
            raise ValueError("mask must be bool [B,C], True=observed")
        availability = mask[:, :, None].to(xm.dtype).expand(b, c, t)
        h = self.encoder(torch.cat([xm.transpose(1, 2), availability], dim=1))
        if self.conditioned:
            features = torch.cat([
                evidence_logits(base_logits), evidence_logits(repair_logits),
                evidence_logits(repair_logits - base_logits),
                mask.float().mean(dim=1, keepdim=True),
            ], dim=1)
            gamma, beta = self.conditioner(features).chunk(2, dim=1)
            h = h * (1 + 0.1 * torch.tanh(gamma[:, :, None])) + beta[:, :, None]
        delta = self.limit * torch.tanh(self.output(h))
        return (delta * (~mask)[:, :, None].to(xm.dtype)).transpose(1, 2)


def margin_loss(full_logits, repair_logits, candidate_logits, y):
    """Target: recover margin removed by masking, on teacher-correct samples.

    Full-view logits are used ONLY during training and detached throughout.
    """
    with torch.no_grad():
        full = full_logits.detach()
        rep = repair_logits.detach()
        rival_scores = rep.clone()
        rival_scores.scatter_(1, y[:, None], -torch.inf)
        rival = rival_scores.argmax(dim=1, keepdim=True)
        yi = y[:, None]
        mf = full.gather(1, yi) - full.gather(1, rival)
        mr = rep.gather(1, yi) - rep.gather(1, rival)
        target_gain = (mf - mr).clamp(min=0, max=2.0)
        valid = ((full.argmax(1) == y)[:, None] & (target_gain > 0)).float()
    mc = candidate_logits.gather(1, yi) - candidate_logits.gather(1, rival)
    actual_gain = mc - mr
    loss = (F.relu(target_gain - actual_gain) * valid).sum() / valid.sum().clamp(min=1)
    return loss, valid.mean().item()
