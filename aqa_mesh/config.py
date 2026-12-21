from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Widths:
    video: int = 4096
    text_hidden: int = 2048
    joint_hidden: int = 1024
    tree_hidden: int = 8196
    attention_heads: int = 16
    edge_hidden: int = 512
    edge_bottleneck: int = 128
    graph_hidden: int = 2048
    node: int = 1024
    mesh_hidden: int = 512
    score_hidden: int = 256
    reward: int = 256
    reward_layers: int = 4
    reward_hidden: int = 512
    reward_bottleneck: int = 128


FULL = Widths()


@dataclass(frozen=True)
class Recipe:
    graph: bool = True
    mesh: bool = True
    depth: int = 4
    edge_shift: float = 0.5
    normalized_pool: bool = False
    text_branch: bool = True
    semantic: bool = True
    kl: bool = True
    lr: float = 3e-4
    batch_size: int = 9
    epochs: int = 620


BASE = Recipe()
RECIPES = {
    "joint": replace(BASE, batch_size=8),
    "score": replace(BASE, edge_shift=0.7, kl=False, lr=1e-4, batch_size=8),
    "normalized": replace(BASE, normalized_pool=True, epochs=7000),
    "no-semantic": replace(BASE, semantic=False),
    "no-kl": replace(BASE, kl=False),
    "no-graph": replace(BASE, graph=False),
    "no-text": replace(BASE, text_branch=False, semantic=False),
    "no-mesh": replace(BASE, mesh=False),
    "no-graph-mesh": replace(BASE, graph=False, mesh=False, batch_size=8),
    "mse": replace(BASE, kl=False, semantic=False, batch_size=4),
    "depth3": replace(BASE, depth=3),
    "depth5": replace(BASE, depth=5, lr=3e-5, batch_size=2),
    "depth6": replace(BASE, depth=6, lr=3e-5, batch_size=1),
}
