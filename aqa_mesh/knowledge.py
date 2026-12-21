import itertools
import math

import torch
from torch import nn

from .config import Recipe, Widths


def init_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        nn.init.zeros_(module.bias)


class PositionalEncoding(nn.Module):
    def __init__(self, width, length):
        super().__init__()
        pos = torch.arange(length, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        pe = torch.zeros(length, width)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class RewardModel(nn.Module):
    def __init__(self, cfg: Recipe, widths: Widths):
        super().__init__()
        dim = widths.reward
        self.tree_proj = nn.Linear(10 * cfg.depth, dim)
        self.feat_proj = nn.Linear(widths.video, dim)
        self.tree_posenc = PositionalEncoding(dim, 64)
        self.feat_posenc = PositionalEncoding(dim, 16)
        layer = nn.TransformerEncoderLayer(dim, 8, 4 * dim, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=widths.reward_layers)
        self.head = nn.Sequential(
            nn.Linear(80 * dim, widths.reward_hidden),
            nn.ReLU(),
            nn.Linear(widths.reward_hidden, widths.reward_bottleneck),
            nn.ReLU(),
            nn.Linear(widths.reward_bottleneck, 1),
        )
        self.apply(init_linear)
        self.normalized_pool = cfg.normalized_pool
        indices = torch.tensor(list(itertools.product(range(4), repeat=cfg.depth)))
        self.register_buffer("combinations", indices, persistent=False)

    def forward(self, tree, feature):
        pose = self.tree_posenc(self.tree_proj(tree))
        video = self.feat_posenc(self.feat_proj(feature))
        return self.head(self.encoder(torch.cat((pose, video), dim=1)).flatten(1))

    def aggregate(self, knowledge, feature, chunk_size=None):
        parts = split_parts(knowledge)
        batch = len(knowledge)
        scores, descriptors = [], []
        size = chunk_size or len(self.combinations)
        for indices in self.combinations.split(size):
            candidates = torch.cat([parts[:, col] for col in indices.unbind(1)], dim=-1)
            video = feature[:, None].expand(-1, len(indices), -1, -1)
            logits = self(candidates.flatten(0, 1), video.flatten(0, 1))
            scores.append(logits.reshape(batch, -1))
            descriptors.append(candidates)
        weights = torch.cat(scores, dim=1).sigmoid()
        probabilities = weights / (weights.sum(1, keepdim=True) + 1e-8)
        pooling = probabilities if self.normalized_pool else weights
        pooled = (torch.cat(descriptors, dim=1) * pooling[:, :, None, None]).sum(1)
        return pooled, probabilities


def split_parts(knowledge):
    blocks = knowledge.split(5, dim=-1)
    order = [(5, 7), (4, 6), (2, 0), (3, 1)]
    return torch.stack([torch.cat((blocks[i], blocks[j]), -1) for i, j in order], dim=1)
