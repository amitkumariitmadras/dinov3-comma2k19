"""V3 temporal residual planner. RGB frames are encoded once per unique timestamp."""

import torch
from torch import nn
from transformers import AutoModel, AutoConfig


def kinematics(h):
    v = (h[:, 1:] - h[:, :-1]) * 10
    last = v[:, -1]
    a = (v[:, 1:] - v[:, :-1]) * 10
    deltas = [(last - v[:, -k:].mean(1)) * 20 / (k - 1) for k in (3, 5, 8, 12, 16, 19)]
    return torch.cat(
        [last / last.new_tensor([30, 0.5]), *deltas, a.flatten(1) * 0.25], 1
    ).clamp(-6, 6)


def project(h, acc):
    t = torch.arange(1, 9, device=h.device)[None, :, None] * 0.5
    v = (h[:, -1:] - h[:, -2:-1]) * 10
    return v * t + acc.float().reshape(-1, 8, 2) * (0.5 * t * (t + 0.1))


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(50, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU()
        )
        self.fc = nn.Linear(96, 16)

    def forward(self, h):
        return project(h, self.fc(self.trunk(kinematics(h))))


class Planner(nn.Module):
    def __init__(self, base, pretrained=True):
        super().__init__()
        self.encoder = (
            AutoModel.from_pretrained(base, local_files_only=True)
            if pretrained
            else AutoModel.from_config(
                AutoConfig.from_pretrained(base, local_files_only=True)
            )
        )
        self.motion = Motion()
        self.visual = nn.Sequential(
            nn.Linear(768 * 3, 128), nn.LayerNorm(128), nn.SiLU()
        )
        self.attn = nn.Linear(128, 1)
        self.fusion = nn.Sequential(
            nn.Linear(128 * 3 + 96, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 16),
        )
        nn.init.normal_(self.fusion[-1].weight, std=0.002)
        nn.init.zeros_(self.fusion[-1].bias)
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406])[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225])[None, :, None, None],
            persistent=False,
        )

    def forward(self, x, ix, h):
        x = (x.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        z = self.encoder(x).last_hidden_state
        patch = z[:, 5:].reshape(len(x), 4, 12, 768)
        pooled = torch.cat(
            [z[:, 0], patch[:, :, :6].mean((1, 2)), patch[:, :, 6:].mean((1, 2))], 1
        )
        seq = self.visual(pooled)[ix]
        context = (self.attn(seq).softmax(1) * seq).sum(1)
        m = self.motion.trunk(kinematics(h))
        correction = self.fusion(
            torch.cat([m, seq[:, -1], context, seq[:, -1] - seq[:, 0]], 1)
        )
        return project(h, self.motion.fc(m) + correction)
