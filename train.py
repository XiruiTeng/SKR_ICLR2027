import argparse
import gc
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from aqa_mesh.config import FULL, RECIPES
from aqa_mesh.data import FeatureDataset
from aqa_mesh.knowledge import RewardModel
from aqa_mesh.manifests import feedback_records, score_records
from aqa_mesh.model import (
    BASE_QWEN_MODEL,
    TRAIN_USER_PROMPT,
    PrefixMLP,
    ScoreModel,
    build_prefixes,
    chat_messages,
)


def add_noise(tensor, sigma):
    if not sigma:
        return tensor
    return tensor + torch.randn_like(tensor) * (sigma * tensor.std())


def forward_scorer(model, reward, batch, device, chunk_size, kp_noise=0.0, mesh_noise=0.0):
    x = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
    keypoint = add_noise(x["keypoint"], kp_noise)
    mesh = add_noise(x["mesh"], mesh_noise) if "mesh" in x else None
    pooled, probs = reward.aggregate(x["knowledge"], x["feature"], chunk_size)
    score, graphs, alignment = model(keypoint, x["feature"], pooled, mesh, x.get("comment"))
    return score.flatten(), graphs, alignment, probs


def paired_loss(model, reward, pair, args):
    losses = {}
    distributions = []
    for batch in pair:
        pred, _, alignment, probs = forward_scorer(
            model,
            reward,
            batch,
            args.device,
            args.chunk_size,
            args.keypoint_noise,
            args.mesh_noise,
        )
        target = batch["score"].to(pred)
        losses["mse"] = losses.get("mse", 0) + F.mse_loss(pred, target)
        if model.cfg.semantic:
            cosine = F.cosine_similarity(*alignment, dim=-1, eps=1e-8)
            losses["semantic"] = losses.get("semantic", 0) + (1 - cosine).mean()
        distributions.append(probs)
    if model.cfg.kl:
        a, b = distributions
        losses["kl"] = 0.5 * (
            F.kl_div(a.log(), b, reduction="batchmean")
            + F.kl_div(b.log(), a, reduction="batchmean")
        )
    return sum(losses.values())


@torch.no_grad()
def extract_graph_cache(model, reward, video_ids, features_root, cfg, device, chunk_size):
    dataset = FeatureDataset([(name, None) for name in video_ids], features_root, cfg, FULL)
    dataset.check()
    model.eval()
    reward.eval()
    cache = {}
    for batch in DataLoader(dataset, batch_size=1, shuffle=False):
        x = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
        pooled, _ = reward.aggregate(x["knowledge"], x["feature"], chunk_size or 64)
        _, embedding, _ = model(x["keypoint"], x["feature"], pooled, x.get("mesh"))
        cache[batch["name"][0]] = embedding[0].detach().cpu().float()
    return cache


class InMemoryComparisons(Dataset):
    def __init__(self, rows, graph_cache):
        self.rows = rows
        self.graph_cache = graph_cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        left, right, text = self.rows[index]
        return self.graph_cache[left], self.graph_cache[right], text


def prompt_inputs(model, tokenizer, prefix, targets):
    texts = [
        tokenizer.apply_chat_template(
            chat_messages(answer, TRAIN_USER_PROMPT), tokenize=False, add_generation_prompt=True
        )
        for answer in targets
    ]
    tokens = tokenizer(texts, return_tensors="pt", padding=True).to(prefix.device)
    ids = tokens.input_ids
    mask = tokens.attention_mask
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id else 0
    dummy = ids.new_full(prefix.shape[:2], pad_id)
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
    return {
        "input_ids": torch.cat([dummy, ids], dim=1),
        "inputs_embeds": torch.cat([prefix, embeddings], dim=1),
        "attention_mask": torch.cat([torch.ones_like(dummy), mask], dim=1),
        "labels": torch.cat([torch.full_like(dummy, -100), ids], dim=1),
    }


def cpu_state_dict(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def save_checkpoint(weights, path, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if overwrite else "xb"
    with path.open(mode) as stream:
        torch.save(weights, stream)


def train_scorer(args, cfg):
    epochs = args.epochs or cfg.epochs
    lr = args.lr or cfg.lr
    batch_size = args.batch_size or cfg.batch_size
    if args.mesh_noise and not cfg.mesh:
        raise ValueError("Mesh noise requires a mesh branch")
    pairs = score_records(args.train_pairs)
    dataset = FeatureDataset(pairs, args.features, cfg, FULL, paired=True)
    dataset.check()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = ScoreModel(cfg, FULL).to(args.device)
    reward = RewardModel(cfg, FULL).to(args.device)
    optimizer = torch.optim.SGD([*model.parameters(), *reward.parameters()], lr=lr)
    for epoch in range(epochs):
        model.train()
        reward.train()
        total = 0.0
        for pair in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = paired_loss(model, reward, pair, args)
            loss.backward()
            optimizer.step()
            total += loss.item()
        mean_loss = total / len(loader)
        print(f"[Scorer] Epoch {epoch + 1}/{epochs} mean_loss={mean_loss:.6f}", flush=True)
    return model, reward, optimizer


def train_feedback(args, rows, graph_cache):
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use a GPU host for the 7B feedback model.")
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.qwen_model, torch_dtype="auto")
    qwen = qwen.eval().requires_grad_(False).to(args.device).to(dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model)
    input_dim = next(iter(graph_cache.values())).numel()
    width = qwen.config.hidden_size
    main = PrefixMLP(input_dim, width).to(args.device, dtype)
    residual = PrefixMLP(input_dim, width).to(args.device, dtype)
    dataset = InMemoryComparisons(rows, graph_cache)
    loader = DataLoader(dataset, batch_size=args.feedback_batch_size, shuffle=True)
    optimizer = torch.optim.SGD([*main.parameters(), *residual.parameters()], lr=args.feedback_lr)
    for epoch in range(args.feedback_epochs):
        main.train()
        residual.train()
        total = 0.0
        for left, right, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            prefix = build_prefixes(
                main,
                residual,
                left.to(args.device, dtype),
                right.to(args.device, dtype),
            )
            inputs = prompt_inputs(qwen, tokenizer, prefix, targets)
            loss = qwen(**inputs).loss
            loss.backward()
            optimizer.step()
            total += loss.item()
        mean_loss = total / len(loader)
        print(
            f"[Feedback] Epoch {epoch + 1}/{args.feedback_epochs} mean_loss={mean_loss:.6f}",
            flush=True,
        )
    return {
        "main": cpu_state_dict(main),
        "residual": cpu_state_dict(residual),
        "input_dim": input_dim,
    }


def run(args):
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Checkpoint already exists: {args.output}")
    cfg = RECIPES[args.recipe]
    comparison_rows = None
    comparison_ids = None
    if args.train_comparisons is not None:
        comparison_rows = feedback_records(args.train_comparisons, require_target=True)
        comparison_ids = sorted(
            {name for left, right, _ in comparison_rows for name in (left, right)}
        )
        FeatureDataset([(name, None) for name in comparison_ids], args.features, cfg, FULL).check()

    model, reward, optimizer = train_scorer(args, cfg)
    weights = {
        "model": cpu_state_dict(model),
        "reward": cpu_state_dict(reward),
        "recipe": args.recipe,
    }

    if comparison_rows is not None:
        graph_cache = extract_graph_cache(
            model, reward, comparison_ids, args.features, cfg, args.device, args.chunk_size
        )
        del model, reward, optimizer
        gc.collect()
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        weights.update(train_feedback(args, comparison_rows, graph_cache))

    save_checkpoint(weights, args.output, overwrite=args.overwrite)
    print(f"Saved checkpoint to {args.output}", flush=True)


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--train-comparisons", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipe", choices=RECIPES, default="joint")
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--chunk-size", type=positive_int)
    parser.add_argument("--keypoint-noise", type=float, default=0.0)
    parser.add_argument("--mesh-noise", type=float, default=0.0)
    parser.add_argument("--qwen-model", default=BASE_QWEN_MODEL)
    parser.add_argument("--feedback-epochs", type=positive_int, default=8)
    parser.add_argument("--feedback-batch-size", type=positive_int, default=2)
    parser.add_argument("--feedback-lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.feedback_lr) or args.feedback_lr <= 0:
        parser.error("--feedback-lr must be finite and positive")
    if any(not math.isfinite(v) or v < 0 for v in (args.keypoint_noise, args.mesh_noise)):
        parser.error("Noise levels must be finite and non-negative")
    run(args)


if __name__ == "__main__":
    main()
