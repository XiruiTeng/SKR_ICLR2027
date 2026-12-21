import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from aqa_mesh.config import FULL, RECIPES
from aqa_mesh.data import FeatureDataset, load_tensor
from aqa_mesh.knowledge import RewardModel
from aqa_mesh.manifests import eval_score_records, feedback_records
from aqa_mesh.model import (
    BASE_QWEN_MODEL,
    INFER_USER_PROMPT,
    PrefixMLP,
    ScoreModel,
    build_prefixes,
    chat_messages,
)


def rank_values(values):
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def compute_score_metrics(preds, targets):
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    try:
        from scipy import stats

        rho, _ = stats.spearmanr(preds, targets)
        rho = float(rho)
    except ImportError:
        rp = rank_values(preds)
        rt = rank_values(targets)
        rp -= rp.mean()
        rt -= rt.mean()
        denom = np.linalg.norm(rp) * np.linalg.norm(rt)
        rho = float(np.dot(rp, rt) / denom) if denom > 0 else float("nan")
    span = float(targets.max() - targets.min())
    rl2 = float(np.mean(((preds - targets) / span) ** 2)) if span > 0 else float("nan")
    return {"spearman_rho": rho, "rl2": rl2, "rl2_x100": rl2 * 100.0}


def compute_text_metrics(rows):
    paired = [
        (row["pred_content"], row["gd_text"])
        for row in rows
        if row.get("gd_text")
    ]
    if not paired:
        return {}
    metrics = {}
    try:
        import nltk
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        for resource in ("tokenizers/punkt", "tokenizers/punkt_tab"):
            try:
                nltk.data.find(resource)
            except LookupError:
                nltk.download(resource.split("/")[-1], quiet=True)
        smooth_fn = SmoothingFunction().method1
        b1 = b2 = b3 = b4 = ball = 0.0
        for pred, ref in paired:
            ref_tok = nltk.word_tokenize(ref.lower())
            pred_tok = nltk.word_tokenize(pred.lower())
            b1 += sentence_bleu([ref_tok], pred_tok, weights=(1, 0, 0, 0), smoothing_function=smooth_fn)
            b2 += sentence_bleu([ref_tok], pred_tok, weights=(0, 1, 0, 0), smoothing_function=smooth_fn)
            b3 += sentence_bleu([ref_tok], pred_tok, weights=(0, 0, 1, 0), smoothing_function=smooth_fn)
            b4 += sentence_bleu([ref_tok], pred_tok, weights=(0, 0, 0, 1), smoothing_function=smooth_fn)
            ball += sentence_bleu([ref_tok], pred_tok, smoothing_function=smooth_fn)
        n = len(paired)
        metrics.update(
            {
                "bleu_1": b1 / n,
                "bleu_2": b2 / n,
                "bleu_3": b3 / n,
                "bleu_4": b4 / n,
                "bleu": ball / n,
            }
        )
    except Exception as exc:
        print(f"[Metrics] Skipping BLEU ({exc})", flush=True)

    try:
        import evaluate

        rouge = evaluate.load("rouge")
        r1 = r2 = rl = rls = 0.0
        for pred, ref in paired:
            scores = rouge.compute(
                predictions=[pred.replace("\n", "")], references=[ref.replace("\n", "")]
            )
            r1 += scores["rouge1"]
            r2 += scores["rouge2"]
            rl += scores["rougeL"]
            rls += scores["rougeLsum"]
        n = len(paired)
        metrics.update(
            {
                "rouge1": r1 / n,
                "rouge2": r2 / n,
                "rougeL": rl / n,
                "rougeLsum": rls / n,
            }
        )
    except Exception as exc:
        print(f"[Metrics] Skipping ROUGE ({exc})", flush=True)

    try:
        import evaluate

        meteor = evaluate.load("meteor")
        total = 0.0
        for pred, ref in paired:
            total += meteor.compute(
                predictions=[pred.replace("\n", "")], references=[ref.replace("\n", "")]
            )["meteor"]
        metrics["meteor"] = total / len(paired)
    except Exception as exc:
        print(f"[Metrics] Skipping METEOR ({exc})", flush=True)

    return metrics


def add_noise(tensor, sigma):
    if not sigma:
        return tensor
    return tensor + torch.randn_like(tensor) * (sigma * tensor.std().item())


def load_scorer(bundle, args):
    if bundle is not None:
        recipe_name = bundle.get("recipe", args.recipe)
        model_state = bundle["model"]
        reward_state = bundle["reward"]
    else:
        recipe_name = args.recipe
        model_state = torch.load(args.model_ckpt, map_location="cpu", weights_only=True)
        reward_state = torch.load(args.reward_ckpt, map_location="cpu", weights_only=True)
    cfg = RECIPES[recipe_name]
    model = ScoreModel(cfg, FULL)
    reward = RewardModel(cfg, FULL)
    model.load_state_dict(model_state)
    reward.load_state_dict(reward_state)
    model.to(args.device).eval()
    reward.to(args.device).eval()
    return model, reward, cfg


def load_prefix_projectors(bundle, width, dtype, args):
    if bundle is not None and "main" in bundle and "residual" in bundle:
        main_state = bundle["main"]
        res_state = bundle["residual"]
    elif args.prefix_main_ckpt is not None and args.prefix_res_ckpt is not None:
        main_state = torch.load(args.prefix_main_ckpt, map_location="cpu", weights_only=True)
        res_state = torch.load(args.prefix_res_ckpt, map_location="cpu", weights_only=True)
    else:
        raise ValueError("Feedback weights not found in checkpoint")
    input_dim = int(main_state["layers.0.weight"].shape[1])
    hidden = int(main_state["layers.0.weight"].shape[0])
    length = int(main_state["layers.2.weight"].shape[0] // width)
    main = PrefixMLP(input_dim, width, length=length, hidden=hidden)
    residual = PrefixMLP(input_dim, width, length=length, hidden=hidden)
    main.load_state_dict(main_state)
    residual.load_state_dict(res_state)
    main.to(args.device, dtype).eval()
    residual.to(args.device, dtype).eval()
    return main, residual, input_dim


@torch.no_grad()
def predict_scores(model, reward, cfg, args):
    records = eval_score_records(args.test_scores)
    dataset = FeatureDataset(records, args.features, cfg, FULL, paired=False)
    dataset.check()
    predictions = []
    pred_values, gt_values = [], []
    for batch in DataLoader(dataset, batch_size=1, shuffle=False):
        x = {key: value.to(args.device) for key, value in batch.items() if torch.is_tensor(value)}
        keypoint = add_noise(x["keypoint"], args.keypoint_noise)
        mesh = add_noise(x["mesh"], args.mesh_noise) if "mesh" in x else None
        pooled, _ = reward.aggregate(x["knowledge"], x["feature"], args.chunk_size)
        score, _, _ = model(keypoint, x["feature"], pooled, mesh)
        pred_val = float(score.item())
        row = {"name": batch["name"][0], "pred_score": pred_val}
        if "score" in batch:
            gt_val = float(batch["score"].item())
            row["score"] = gt_val
            pred_values.append(pred_val)
            gt_values.append(gt_val)
        predictions.append(row)
    metrics = {}
    if not args.no_metrics and len(gt_values) >= 2:
        metrics = compute_score_metrics(pred_values, gt_values)
        print(
            f"[Score] N={len(gt_values)} rho={metrics['spearman_rho']:.6f} "
            f"RL2={metrics['rl2']:.6f} RL2x100={metrics['rl2_x100']:.4f}",
            flush=True,
        )
    return predictions, metrics


@torch.no_grad()
def extract_graph_cache(model, reward, video_ids, features_root, cfg, device, chunk_size):
    dataset = FeatureDataset([(name, None) for name in video_ids], features_root, cfg, FULL)
    dataset.check()
    cache = {}
    for batch in DataLoader(dataset, batch_size=1, shuffle=False):
        x = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
        pooled, _ = reward.aggregate(x["knowledge"], x["feature"], chunk_size)
        _, embedding, _ = model(x["keypoint"], x["feature"], pooled, x.get("mesh"))
        cache[batch["name"][0]] = embedding[0].detach().cpu().float()
    return cache


def load_graph_cache_from_dir(graph_dir, video_ids, input_dim):
    shape = (input_dim,)
    return {name: load_tensor(graph_dir / f"{name}.pt", shape) for name in video_ids}


@torch.no_grad()
def predict_feedback(rows, graph_cache, bundle, args):
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use a GPU host for the 7B feedback model.")
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.qwen_model, torch_dtype="auto")
    qwen = qwen.eval().to(args.device).to(dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model)
    tokenizer.pad_token = tokenizer.eos_token
    qwen.config.pad_token_id = tokenizer.pad_token_id

    width = qwen.config.hidden_size
    main, residual, input_dim = load_prefix_projectors(bundle, width, dtype, args)
    if graph_cache is None:
        video_ids = sorted({name for left, right, _ in rows for name in (left, right)})
        graph_cache = load_graph_cache_from_dir(args.graphs, video_ids, input_dim)

    prompt_text = tokenizer.apply_chat_template(
        chat_messages(user_prompt=INFER_USER_PROMPT), tokenize=False, add_generation_prompt=True
    )
    tokens = tokenizer([prompt_text], return_tensors="pt").to(args.device)
    text_ids = tokens.input_ids
    text_mask = tokens.attention_mask
    text_embeds = qwen.get_input_embeddings()(text_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    predictions = []
    for left, right, gd_text in rows:
        t0 = graph_cache[left].reshape(1, -1).to(args.device, dtype)
        t1 = graph_cache[right].reshape(1, -1).to(args.device, dtype)
        prefix = build_prefixes(main, residual, t0, t1)
        combined_embeds = torch.cat([prefix, text_embeds], dim=1)
        dummy = text_ids.new_full(prefix.shape[:2], pad_id)
        full_ids = torch.cat([dummy, text_ids], dim=1)
        full_mask = torch.cat([torch.ones_like(dummy), text_mask], dim=1)
        generated = qwen.generate(
            inputs_embeds=combined_embeds,
            input_ids=full_ids,
            attention_mask=full_mask,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=[tokenizer.eos_token_id, 151645],
        )
        new_tokens = generated[:, full_ids.shape[1] :]
        output_text = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
        if args.first_sentence:
            output_text = output_text.split(".", 1)[0] + "."
        item = {
            "video_0_name": left,
            "video_1_name": right,
            "pred_content": output_text,
        }
        if gd_text is not None:
            item["gd_text"] = gd_text
        predictions.append(item)

    metrics = {}
    if not args.no_metrics:
        metrics = compute_text_metrics(predictions)
        if metrics:
            summary = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"[Feedback] {summary}", flush=True)
    return predictions, metrics


def run(args):
    if args.test_scores is None and args.test_comparisons is None:
        raise ValueError("Provide --test-scores and/or --test-comparisons")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = None
    if args.checkpoint is not None:
        bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    need_scorer = args.test_scores is not None or (
        args.test_comparisons is not None and args.graphs is None
    )
    has_split_scorer = args.model_ckpt is not None and args.reward_ckpt is not None
    if need_scorer and bundle is None and not has_split_scorer:
        raise ValueError("Provide --checkpoint or both --model-ckpt and --reward-ckpt")
    if need_scorer and args.features is None:
        raise ValueError("--features is required when running the scorer")

    all_metrics = {}
    model = reward = cfg = None
    if need_scorer:
        model, reward, cfg = load_scorer(bundle, args)

    if args.test_scores is not None:
        score_preds, score_metrics = predict_scores(model, reward, cfg, args)
        score_out = args.output_dir / "score_predictions.json"
        score_out.write_text(json.dumps(score_preds, indent=2), encoding="utf-8")
        print(f"[Score] Saved predictions to {score_out}", flush=True)
        if score_metrics:
            all_metrics["score"] = score_metrics

    if args.test_comparisons is not None:
        rows = feedback_records(args.test_comparisons, require_target=False)
        graph_cache = None
        if args.graphs is None:
            video_ids = sorted({name for left, right, _ in rows for name in (left, right)})
            graph_cache = extract_graph_cache(
                model, reward, video_ids, args.features, cfg, args.device, args.chunk_size
            )
        if model is not None:
            del model, reward
            gc.collect()
            if args.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        feedback_preds, feedback_metrics = predict_feedback(rows, graph_cache, bundle, args)
        feedback_out = args.output_dir / "feedback_predictions.json"
        feedback_out.write_text(json.dumps(feedback_preds, indent=2), encoding="utf-8")
        print(f"[Feedback] Saved predictions to {feedback_out}", flush=True)
        if feedback_metrics:
            all_metrics["feedback"] = feedback_metrics

    if all_metrics:
        metrics_out = args.output_dir / "metrics.json"
        metrics_out.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
        print(f"[Metrics] Saved summary to {metrics_out}", flush=True)


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path)
    parser.add_argument("--graphs", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-ckpt", type=Path)
    parser.add_argument("--reward-ckpt", type=Path)
    parser.add_argument("--prefix-main-ckpt", type=Path)
    parser.add_argument("--prefix-res-ckpt", type=Path)
    parser.add_argument("--recipe", choices=RECIPES, default="joint")
    parser.add_argument("--test-scores", type=Path)
    parser.add_argument("--test-comparisons", type=Path)
    parser.add_argument("--qwen-model", default=BASE_QWEN_MODEL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=positive_int, default=64)
    parser.add_argument("--keypoint-noise", type=float, default=0.0)
    parser.add_argument("--mesh-noise", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=positive_int, default=128)
    parser.add_argument("--first-sentence", action="store_true")
    parser.add_argument("--no-metrics", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if any(not math.isfinite(v) or v < 0 for v in (args.keypoint_noise, args.mesh_noise)):
        parser.error("Noise levels must be finite and non-negative")
    run(args)


if __name__ == "__main__":
    main()
