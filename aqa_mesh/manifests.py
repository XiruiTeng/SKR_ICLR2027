import json
import math
from pathlib import Path


def video_id(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or value in {".", ".."}
        or any(c in value for c in "/\\\0")
    ):
        raise ValueError(f"Expected a video file stem, got {value!r}")
    return value


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected a non-empty JSON array of objects")
    return rows


def score_records(path):
    records = []
    seen = {}
    for i, row in enumerate(read_rows(path), 1):
        pair = []
        for suffix in ("_0", "_1"):
            name = video_id(row.get("name" + suffix))
            score = row.get("score" + suffix)
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError(f"{path} row {i}: invalid score{suffix}")
            if name in seen and score != seen[name]:
                raise ValueError(f"{path} row {i}: conflicting score for {name}")
            seen[name] = score
            pair.append((name, float(score)))
        records.append(tuple(pair))
    return records


def eval_score_records(path):
    records = []
    seen = {}
    for i, row in enumerate(read_rows(path), 1):
        if "name" in row:
            items = [(row.get("name"), row.get("score"))]
        elif "name_0" in row and "name_1" in row:
            items = [
                (row.get("name_0"), row.get("score_0")),
                (row.get("name_1"), row.get("score_1")),
            ]
        else:
            raise ValueError(f"{path} row {i}: expected name or name_0/name_1")
        for raw_name, raw_score in items:
            name = video_id(raw_name)
            score = None
            if raw_score is not None:
                if type(raw_score) not in (int, float) or not math.isfinite(raw_score):
                    raise ValueError(f"{path} row {i}: invalid score for {name}")
                score = float(raw_score)
            if name in seen:
                if score is not None and seen[name] is not None and score != seen[name]:
                    raise ValueError(f"{path} row {i}: conflicting score for {name}")
                continue
            seen[name] = score
            records.append((name, score))
    return records


def feedback_records(path, require_target=True):
    result = []
    for i, row in enumerate(read_rows(path), 1):
        left, right = (video_id(row.get(f"video_{n}_name")) for n in (0, 1))
        target = row.get("gd_text")
        if require_target:
            if not isinstance(target, str) or not target.strip():
                raise ValueError(f"{path} row {i}: expected a reference in gd_text")
        elif target is not None:
            if not isinstance(target, str):
                raise ValueError(f"{path} row {i}: gd_text must be a string")
            if not target.strip():
                target = None
        result.append((left, right, target))
    return result
