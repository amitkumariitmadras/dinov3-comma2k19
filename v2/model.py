import torch
from torch import nn


def velocity(h, k=5):
    return (h[:, -1] - h[:, -k - 1]) * 10 / k


def time(h):
    return torch.arange(1, 9, device=h.device)[None, :, None] * 0.5


def motion(h):
    v = velocity(h, 1)
    diffs = [(v - velocity(h, i)) * 20 / (i - 1) for i in (3, 5, 8, 12, 16, 19)]
    return torch.cat([v / v.new_tensor([30.0, 0.5]), *diffs], 1).clamp(-5, 5)


class Predictor(nn.Module):
    def __init__(self, mode, norm=None):
        super().__init__()
        self.mode = mode
        self.mlp = nn.Sequential(
            nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU()
        )
        self.pred = nn.Linear(64, 16)
        if mode != "motion":
            self.norm = nn.LayerNorm(768)
            if norm is not None:
                self.norm.load_state_dict(norm)
            self.proj = nn.Sequential(nn.Linear(2304, 64), nn.LayerNorm(64), nn.SiLU())
            self.attn = nn.Linear(64, 1)
            self.fusion = nn.Sequential(
                nn.Linear(192, 64), nn.SiLU(), nn.Dropout(0.25), nn.Linear(64, 16)
            )

    def forward(self, h, z):
        m = self.mlp(motion(h))
        out = self.pred(m)
        if self.mode != "motion":
            x = self.proj(self.norm(z).flatten(2))
            if self.mode == "single":
                x = x[:, -1:]
            context = (x * self.attn(x).softmax(1)).sum(1)
            delta = x[:, -1] - x[:, 0]
            out = out + self.fusion(torch.cat([m, context, delta], 1))
        t = time(h)
        return velocity(h, 1)[:, None] * t + out.view(-1, 8, 2) * (0.5 * t * t)
