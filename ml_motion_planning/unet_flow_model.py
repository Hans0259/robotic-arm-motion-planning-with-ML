"""CAMPD-inspired temporal U-Net; predicts a Flow Matching residual velocity.

This is an architectural ablation, not a diffusion/CAMPD reproduction. The
residual representation, endpoint constraints and training objective stay fixed.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from flow_model import straight_line_middle


class ConditionedBlock(nn.Module):
    def __init__(self, incoming, outgoing, emb):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, incoming)
        self.conv1 = nn.Conv1d(incoming, outgoing, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, outgoing)
        self.film = nn.Linear(emb, 2 * outgoing)
        self.conv2 = nn.Conv1d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Conv1d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x, condition):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(condition).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(F.silu(h))


class UNetFlowMatchingModel(nn.Module):
    def __init__(self, dof=6, num_waypoints=32, channels=64, emb=128, heads=4):
        super().__init__()
        if num_waypoints < 4 or channels % 8 or emb % 2 or (4 * channels) % heads:
            raise ValueError('Need >=4 waypoints, channels divisible by 8, even emb, valid heads')
        self.dof = dof
        self.num_waypoints = num_waypoints
        self.trajectory_dim = (num_waypoints - 2) * dof
        self.emb = emb
        width = 4 * channels
        self.time_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.endpoint_mlp = nn.Sequential(nn.Linear(2 * dof, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.obstacle_encoder = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.time_token = nn.Linear(emb, width)
        self.input_layer = nn.Conv1d(2 * dof + 1, channels, 3, padding=1)
        self.enc1 = ConditionedBlock(channels, channels, emb)
        self.down1 = nn.Conv1d(channels, 2 * channels, 3, stride=2, padding=1)
        self.enc2 = ConditionedBlock(2 * channels, 2 * channels, emb)
        self.down2 = nn.Conv1d(2 * channels, width, 3, stride=2, padding=1)
        self.middle = ConditionedBlock(width, width, emb)
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.dec2 = ConditionedBlock(width + 2 * channels, 2 * channels, emb)
        self.dec1 = ConditionedBlock(3 * channels, channels, emb)
        self.output_layer = nn.Sequential(nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv1d(channels, dof, 1))

    def forward(self, x_t, t, start, goal, obstacles, obstacle_mask):
        batch = start.shape[0]
        residual = x_t.reshape(batch, self.num_waypoints - 2, self.dof)
        half = self.emb // 2
        freqs = torch.exp(-math.log(10000.) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
        angles = t.reshape(batch, 1) * 1000. * freqs
        time = self.time_mlp(torch.cat([angles.sin(), angles.cos()], dim=-1))
        condition = time + self.endpoint_mlp(torch.cat([start, goal], dim=-1) / math.pi)
        base = straight_line_middle(start, goal, self.num_waypoints) / math.pi
        position = torch.linspace(0., 1., self.num_waypoints, device=x_t.device, dtype=x_t.dtype)[1:-1]
        position = position.view(1, -1, 1).expand(batch, -1, -1)
        h = self.input_layer(torch.cat([residual, base, position], dim=-1).transpose(1, 2))
        skip1 = self.enc1(h, condition)
        skip2 = self.enc2(self.down1(skip1), condition)
        h = self.middle(self.down2(skip2), condition).transpose(1, 2)
        q = self.self_norm(h)
        h = h + self.self_attention(q, q, q, need_weights=False)[0]
        # No obstacle positional embeddings: ordering the same set differently
        # must not change the prediction. The time token handles empty scenes.
        valid = obstacle_mask.bool()
        clean = torch.where(valid.unsqueeze(-1), obstacles, torch.zeros_like(obstacles))
        context = torch.cat([self.time_token(time).unsqueeze(1), self.obstacle_encoder(clean)], dim=1)
        padding = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=valid.device), ~valid], dim=1)
        h = h + self.cross_attention(self.cross_norm(h), context, context,
                                     key_padding_mask=padding, need_weights=False)[0]
        h = h + self.ff(self.ff_norm(h))
        h = F.interpolate(h.transpose(1, 2), size=skip2.shape[-1], mode='linear', align_corners=False)
        h = self.dec2(torch.cat([h, skip2], dim=1), condition)
        h = F.interpolate(h, size=skip1.shape[-1], mode='linear', align_corners=False)
        h = self.dec1(torch.cat([h, skip1], dim=1), condition)
        return self.output_layer(h).transpose(1, 2).reshape(batch, self.trajectory_dim)
