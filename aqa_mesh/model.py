import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

from .config import Recipe, Widths
from .knowledge import init_linear

SKELETON = (
    (0, 1),
    (0, 4),
    (0, 7),
    (1, 0),
    (1, 2),
    (2, 1),
    (2, 3),
    (3, 2),
    (4, 0),
    (4, 5),
    (5, 4),
    (5, 6),
    (6, 5),
    (7, 0),
    (7, 8),
    (8, 9),
    (8, 11),
    (8, 14),
    (9, 8),
    (9, 10),
    (10, 9),
    (11, 8),
    (11, 12),
    (12, 11),
    (12, 13),
    (13, 12),
    (14, 8),
    (14, 15),
    (15, 14),
    (15, 16),
    (16, 15),
)
LEARNED = tuple((i, j) for i in range(17) for j in range(17) if i != j and (i, j) not in SKELETON)

BASE_QWEN_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
GRAPH_DIM = 17 * 1024 * 2
SYSTEM_PROMPT = "You are Qwen, a helpful assistant created by Alibaba Cloud."
TRAIN_USER_PROMPT = (
    "Please describe the action difference between player 1 and player 2 given their respective videos. "
    "The description should be no more than one sentence and should include specific comparisons on the two players "
    "regarding which part does player 1 do better than player 2, and which part player 2 do better than player 1."
)
INFER_USER_PROMPT = (
    "Please use English to describe the action difference between player 1 and player 2 given their respective videos. "
    "The description should be no more than one sentence and should include specific comparisons on the two players "
    "regarding which part does player 1 do better than player 2, and which part player 2 do better than player 1."
)


def batch_edges(edges, batch):
    offsets = torch.arange(batch, device=edges.device) * 17
    return (edges[:, None, :] + offsets[None, :, None]).flatten(1)


class CrossAttention(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(
            w.video, w.attention_heads, dropout=0.1, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(w.video, w.video // 2), nn.ReLU(), nn.Linear(w.video // 2, w.video)
        )
        self.norm1 = nn.LayerNorm(w.video)
        self.norm2 = nn.LayerNorm(w.video)
        self.dropout = nn.Dropout(0.1)
        self.apply(init_linear)

    def forward(self, query, memory):
        attention, _ = self.cross_attention(query, memory, memory)
        x = self.norm1(query + self.dropout(attention))
        return self.norm2(x + self.dropout(self.ffn(x)))


def projection(dim, hidden, output, norm):
    return nn.Sequential(
        nn.Linear(dim, hidden),
        norm(hidden),
        nn.ReLU(),
        nn.Linear(hidden, output),
        norm(output),
        nn.ReLU(),
    )


class ScoreModel(nn.Module):
    def __init__(self, cfg: Recipe, w: Widths):
        super().__init__()
        self.cfg = cfg
        norm = nn.LayerNorm if cfg.depth == 6 else nn.BatchNorm1d
        self.reshape_text = projection(768, w.text_hidden, 16 * w.video, norm)
        self.mlp1 = projection(3, w.joint_hidden, w.video, norm)
        self.ca_1 = CrossAttention(w)
        self.mlp2 = projection(64 * 10 * cfg.depth, w.tree_hidden, 16 * w.video, norm)
        self.ca_2 = CrossAttention(w)
        if cfg.graph:
            self.register_buffer(
                "edge_connect", torch.tensor(LEARNED).t().contiguous(), persistent=False
            )
            self.register_buffer(
                "org_edge_connect", torch.tensor(SKELETON).t().contiguous(), persistent=False
            )
            self.mlp3 = nn.Sequential(
                *projection(2 * w.video, w.edge_hidden, w.edge_bottleneck, norm),
                nn.Linear(w.edge_bottleneck, 1),
                nn.Sigmoid(),
            )
            self.gnn_layer1 = GCNConv(w.video, w.graph_hidden)
            self.gnn_layer2 = GCNConv(w.graph_hidden, w.node)
            self.org_gnn_layer1 = GCNConv(w.video, w.graph_hidden)
            self.org_gnn_layer2 = GCNConv(w.graph_hidden, w.node)
        mesh_dim = w.node if cfg.graph else w.video
        fused = (2 * w.node if cfg.graph else w.video) + (mesh_dim if cfg.mesh else 0)
        self.mlp4 = nn.Sequential(*projection(17 * fused, w.score_hidden, 8, norm), nn.Linear(8, 1))
        if cfg.mesh:
            self.reshape_mesh = projection(240, w.mesh_hidden, mesh_dim, nn.LayerNorm)
        self.apply(init_linear)

    def graph_features(self, nodes):
        batch = len(nodes)
        if self.training:
            scores = torch.cat(
                [self.mlp3(torch.cat([nodes[:, i], nodes[:, j]], dim=1)) for i, j in LEARNED], dim=1
            )
        else:
            pairs = nodes[:, self.edge_connect.t()].flatten(2)
            scores = self.mlp3(pairs.flatten(0, 1))
        weights = torch.sigmoid(scores.reshape(-1) - self.cfg.edge_shift)
        learned = batch_edges(self.edge_connect, batch)
        skeleton = batch_edges(self.org_edge_connect, batch)
        x = nodes.flatten(0, 1)
        a = F.relu(self.gnn_layer1(x, learned, weights))
        a = F.relu(self.gnn_layer2(a, learned, weights))
        b = F.relu(self.org_gnn_layer1(x, skeleton))
        b = F.relu(self.org_gnn_layer2(b, skeleton))
        return torch.cat((b.reshape(batch, -1), a.reshape(batch, -1)), dim=1)

    def forward(self, keypoint, feature, knowledge, mesh=None, text=None):
        batch = len(keypoint)
        if text is not None:
            tokens = self.reshape_text(text.flatten(1)).reshape(batch, 16, -1)
        joints = torch.stack([self.mlp1(keypoint[:, i]) for i in range(17)], dim=1)
        memory = self.mlp2(knowledge.flatten(1)).reshape(batch, 16, -1)
        vision = self.ca_2(feature, memory)
        alignment = None
        if text is not None:
            language = self.ca_2(tokens, memory)
            alignment = (F.normalize(vision, dim=-1), F.normalize(language, dim=-1))
        query = vision.mean(dim=1, keepdim=True)
        nodes = torch.cat([self.ca_1(query, joints[:, i : i + 1]) for i in range(17)], dim=1)
        graphs = self.graph_features(nodes) if self.cfg.graph else nodes.flatten(1)
        fused = graphs
        if self.cfg.mesh:
            embeddings = self.reshape_mesh(mesh.reshape(batch * 17, 240)).reshape(batch, -1)
            fused = torch.cat((graphs, embeddings), dim=1)
        return self.mlp4(fused), graphs, alignment


class PrefixMLP(nn.Module):
    def __init__(self, input_dim, width, length=20, hidden=4096):
        super().__init__()
        self.length = length
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, length * width)
        )

    def forward(self, x):
        return self.layers(x).reshape(len(x), self.length, -1)


def build_prefixes(main, residual, left, right):
    blocks = [main(left), residual(left - right), residual(right - left), main(right)]
    x = torch.cat(blocks, dim=1)
    return F.normalize(x, dim=-1) * math.sqrt(x.size(-1))


def chat_messages(answer=None, user_prompt=TRAIN_USER_PROMPT):
    chat = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if answer is not None:
        chat.append({"role": "assistant", "content": answer})
    return chat
