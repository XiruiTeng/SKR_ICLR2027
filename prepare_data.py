import argparse
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from aqa_mesh.manifests import read_rows, video_id

MHR_TO_H36M17 = (1, 18, 19, 20, 2, 3, 4, 35, 37, 110, 113, 75, 76, 78, 39, 40, 42)

KINEMATIC_JOINTS = (
    (1, 0, 2),
    (2, 1, 3),
    (4, 0, 5),
    (5, 4, 6),
    (11, 8, 12),
    (12, 11, 13),
    (14, 8, 15),
    (15, 14, 16),
)

MHR_EXPECTED_VERTS = 18439
MHR_EXPECTED_JOINTS = 127
MHR_KEY_VERT = "character_torch.linear_blend_skinning.vert_indices_flattened"
MHR_KEY_JIDX = "character_torch.linear_blend_skinning.skin_indices_flattened"
MHR_KEY_WGHT = "character_torch.linear_blend_skinning.skin_weights_flattened"
LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)


def unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def joint_angle(a, b, c):
    ab, ac = b - a, c - a
    scale = np.linalg.norm(ab) * np.linalg.norm(ac)
    cosine = float(np.dot(ab, ac) / scale) if scale else 0.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def natural_frame_key(path):
    match = re.search(r"\d+", path.stem if path.is_file() else path.name)
    return (int(match.group()), path.name) if match else (0, path.name)


def frame_number_of(name):
    match = re.search(r"\d+", name)
    return int(match.group()) if match else None


def find_trajectory_json(video_dir):
    for path in sorted(video_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "selected_indices" in data:
            return path, data
    return None, None


def list_frame_dirs(video_dir):
    dirs = [p for p in video_dir.iterdir() if p.is_dir() and re.search(r"\d+", p.name)]
    dirs.sort(key=natural_frame_key)
    return dirs


def find_in_frame_dir(frame_dir, patterns):
    for pattern in patterns:
        candidate = frame_dir / pattern
        if candidate.is_file():
            return candidate
    return None


def extract_frames_from_video(video_path, output_dir, fps):
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(src_fps) or src_fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS for video: {video_path}")
    step = 1 if fps <= 0 else max(1, int(round(src_fps / fps)))
    frame_idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            saved += 1
            cv2.imwrite(str(output_dir / f"{saved:06d}.jpg"), frame)
        frame_idx += 1
    cap.release()
    return saved


def cmd_frames(args):
    videos = sorted(
        p for p in args.videos.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    )
    if not videos:
        raise ValueError(f"No video files found in {args.videos}")
    args.output.mkdir(parents=True, exist_ok=True)
    for video_path in videos:
        out_dir = args.output / video_id(video_path.stem)
        count = extract_frames_from_video(video_path, out_dir, args.fps)
        print(f"[Frames] {video_path.stem}: {count} frames", flush=True)


def to_numpy(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def setup_sam3d_estimator(repo_id, detector_name, fov_name, device):
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf

    model, model_cfg = load_sam_3d_body_hf(repo_id, device=device)
    human_detector = None
    fov_estimator = None
    if detector_name:
        from tools.build_detector import HumanDetector

        human_detector = HumanDetector(name=detector_name, device=device)
    if fov_name:
        from tools.build_fov_estimator import FOVEstimator

        fov_estimator = FOVEstimator(name=fov_name, device=device)
    return SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )


def save_sam3d_frame_outputs(img_bgr, outputs, faces, frame_out_dir, image_name, save_vis):
    import cv2
    from sam_3d_body.visualization.renderer import Renderer

    frame_out_dir.mkdir(parents=True, exist_ok=True)
    height, width = img_bgr.shape[:2]
    focal_length = float(outputs[0]["focal_length"]) if outputs and "focal_length" in outputs[0] else None
    if focal_length is not None:
        (frame_out_dir / f"{image_name}_focal_length.json").write_text(
            json.dumps({"focal_length": focal_length}, indent=2), encoding="utf-8"
        )
    bbox_records = []
    for pid, person in enumerate(outputs):
        renderer = Renderer(focal_length=person["focal_length"], faces=faces)
        mesh = renderer.vertices_to_trimesh(
            person["pred_vertices"], person["pred_cam_t"], LIGHT_BLUE
        )
        mesh_filename = f"{image_name}_mesh_{pid:03d}.ply"
        mesh.export(str(frame_out_dir / mesh_filename))
        bbox = [float(v) for v in np.asarray(person["bbox"]).reshape(-1).tolist()]
        if len(bbox) != 4:
            raise ValueError(f"Unexpected bbox shape for person {pid}")
        record = {"person_id": int(pid), "bbox_xyxy": bbox, "mesh_ply": mesh_filename}
        if save_vis:
            overlay = (
                renderer(
                    person["pred_vertices"],
                    person["pred_cam_t"],
                    img_bgr.copy(),
                    mesh_base_color=LIGHT_BLUE,
                    scene_bg_color=(1, 1, 1),
                )
                * 255
            ).astype(np.uint8)
            overlay_name = f"{image_name}_overlay_{pid:03d}.png"
            cv2.imwrite(str(frame_out_dir / overlay_name), overlay)
            record["overlay_png"] = overlay_name
        bbox_records.append(record)
        kp3d = to_numpy(person.get("pred_keypoints_3d"))
        if kp3d is not None:
            np.save(frame_out_dir / f"{image_name}_p{pid}_kp3d.npy", kp3d)
        joints = to_numpy(person.get("pred_joint_coords"))
        if joints is not None:
            np.save(frame_out_dir / f"{image_name}_p{pid}_joints.npy", joints)
        kp2d = to_numpy(person.get("pred_keypoints_2d"))
        if kp2d is not None:
            np.save(frame_out_dir / f"{image_name}_p{pid}_kp2d.npy", kp2d)
    (frame_out_dir / f"{image_name}_bboxes.json").write_text(
        json.dumps(
            {
                "image_name": image_name,
                "image_size_wh": [int(width), int(height)],
                "focal_length": focal_length,
                "bboxes": bbox_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def cmd_sam3d(args):
    import cv2

    estimator = setup_sam3d_estimator(args.model, args.detector, args.fov, args.device)
    video_dirs = sorted(p for p in args.frames.iterdir() if p.is_dir())
    if not video_dirs:
        raise ValueError(f"No frame directories found in {args.frames}")
    args.output.mkdir(parents=True, exist_ok=True)
    for video_dir in video_dirs:
        name = video_id(video_dir.name)
        images = sorted(
            (p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
            key=natural_frame_key,
        )
        out_video_dir = args.output / name
        out_video_dir.mkdir(parents=True, exist_ok=True)
        processed = 0
        for image_path in images:
            img_bgr = cv2.imread(str(image_path))
            if img_bgr is None:
                continue
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            outputs = estimator.process_one_image(rgb)
            if not outputs:
                continue
            save_sam3d_frame_outputs(
                img_bgr,
                outputs,
                estimator.faces,
                out_video_dir / image_path.stem,
                image_path.stem,
                args.save_vis,
            )
            processed += 1
        print(f"[SAM3D] {name}: {processed}/{len(images)} frames", flush=True)


def bbox_center(bbox):
    return (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))


def track_video_bboxes(
    video_dir,
    start_frame=1,
    start_person=0,
    fill_value=0,
    max_dist=500.0,
    max_lost=10,
):
    frame_dirs = list_frame_dirs(video_dir)
    if not frame_dirs:
        return [], []
    start_idx = max(0, start_frame - 1)
    indices = []
    frame_names = [d.name for d in frame_dirs]
    prev_center = None
    lost = 0
    for i, frame_dir in enumerate(frame_dirs):
        if i < start_idx:
            indices.append(fill_value)
            continue
        fnum = frame_number_of(frame_dir.name)
        patterns = [f"{frame_dir.name}_bboxes.json"]
        if fnum is not None:
            patterns.append(f"{fnum:06d}_bboxes.json")
        bbox_path = find_in_frame_dir(frame_dir, patterns)
        if bbox_path is None:
            indices.append(-1)
            continue
        candidates = json.loads(bbox_path.read_text(encoding="utf-8")).get("bboxes", [])
        if i == start_idx:
            if start_person < 0 or start_person >= len(candidates):
                indices.append(-1)
                prev_center = None
            else:
                chosen = candidates[start_person]
                prev_center = bbox_center(chosen["bbox_xyxy"])
                indices.append(int(chosen["person_id"]))
                lost = 0
        else:
            if prev_center is None or not candidates:
                indices.append(-1)
                continue
            best = min(
                candidates,
                key=lambda c: math.hypot(
                    bbox_center(c["bbox_xyxy"])[0] - prev_center[0],
                    bbox_center(c["bbox_xyxy"])[1] - prev_center[1],
                ),
            )
            best_center = bbox_center(best["bbox_xyxy"])
            dist = math.hypot(best_center[0] - prev_center[0], best_center[1] - prev_center[1])
            if dist < max_dist:
                indices.append(int(best["person_id"]))
                prev_center = best_center
                lost = 0
            else:
                indices.append(-1)
                lost += 1
                if lost > max_lost:
                    prev_center = None
    return frame_names, indices


def cmd_track(args):
    if args.video:
        targets = [args.sam_dir / video_id(args.video)]
    else:
        targets = sorted(p for p in args.sam_dir.iterdir() if p.is_dir())
    if not targets:
        raise ValueError(f"No video directories found in {args.sam_dir}")
    for video_dir in targets:
        if not video_dir.is_dir():
            raise FileNotFoundError(video_dir)
        frame_names, indices = track_video_bboxes(
            video_dir,
            start_frame=args.start_frame,
            start_person=args.start_person,
            fill_value=args.fill_value,
            max_dist=args.max_dist,
            max_lost=args.max_lost,
        )
        if not indices:
            continue
        payload = {
            "video_name": video_dir.name,
            "start_frame_num": args.start_frame,
            "start_frame_bbox_id": args.start_person,
            "fill_value_used": args.fill_value,
            "total_frames": len(indices),
            "frame_names": frame_names,
            "selected_indices": indices,
        }
        out_path = video_dir / "trajectory.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Track] {video_dir.name}: {len(indices)} frames -> {out_path}", flush=True)


def nonzero_pose_frames(frames):
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 3 or frames.shape[1:] != (17, 3) or not np.isfinite(frames).all():
        raise ValueError("Expected finite [frames, 17, 3] pose array")
    frames = frames[np.any(frames != 0, axis=(1, 2))]
    if len(frames) == 0:
        raise ValueError("Expected at least one nonzero pose frame")
    return frames


def keypoint_summary(frames, mode="mean"):
    frames = nonzero_pose_frames(frames)
    pose = frames[len(frames) // 2] if mode == "center" else frames.mean(axis=0)
    return torch.tensor(np.asarray(pose), dtype=torch.float32)


def motion_tree(frames, segments=64, fps=30.0, uniform_split=False):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive")
    if segments < 1:
        raise ValueError("Segments must be positive")
    frames = nonzero_pose_frames(frames)
    total = len(frames)
    if uniform_split:
        bounds = np.clip(np.round(np.linspace(0, total, segments + 1)).astype(int), 0, total)
        windows = [
            frames[int(bounds[i]) : int(bounds[i + 1])]
            if int(bounds[i + 1]) > int(bounds[i])
            else frames[min(int(bounds[i]), total - 1) : min(int(bounds[i]), total - 1) + 1]
            for i in range(segments)
        ]
    else:
        length = total // segments
        if length == 0:
            raise ValueError(f"Need at least {segments} nonzero frames")
        windows = [
            frames[i * length : (i + 1) * length if i < segments - 1 else None]
            for i in range(segments)
        ]
    rows = []
    for window in windows:
        second = len(window) / float(fps)
        row = []
        for a, b, c in KINEMATIC_JOINTS:
            joint = window[:, a]
            angles = [joint_angle(frame[a], frame[b], frame[c]) for frame in window]
            distance = sum(float(np.linalg.norm(y - x)) for x, y in itertools.pairwise(joint))
            position = unit(joint.mean(axis=0))
            vec = np.array([float(np.mean(angles)), distance / second, *position], dtype=np.float32)
            row.extend(unit(vec).tolist())
        rows.append(row)
    return torch.tensor(np.asarray(rows, dtype=np.float32), dtype=torch.float32)


def load_sam3d_pose_sequence(video_dir):
    _, traj = find_trajectory_json(video_dir)
    if traj is None:
        return None
    selected_indices = traj["selected_indices"]
    frame_dirs = list_frame_dirs(video_dir)
    frame_names = traj.get("frame_names")
    if frame_names and len(frame_names) == len(selected_indices):
        pairs = [(video_dir / fname, int(pid)) for fname, pid in zip(frame_names, selected_indices)]
    elif len(frame_dirs) == len(selected_indices):
        pairs = [(fdir, int(pid)) for fdir, pid in zip(frame_dirs, selected_indices)]
    else:
        pairs = [(video_dir / str(i + 1), int(pid)) for i, pid in enumerate(selected_indices)]
    sequence = []
    pending = 0
    last_kp = None
    max_joint_id = max(MHR_TO_H36M17)
    for frame_dir, pid in pairs:
        if pid < 0 or not frame_dir.is_dir():
            pending += 1
            continue
        fnum = frame_number_of(frame_dir.name)
        patterns = [f"{frame_dir.name}_p{pid}_joints.npy"]
        if fnum is not None:
            patterns.append(f"{fnum:06d}_p{pid}_joints.npy")
        npy_path = find_in_frame_dir(frame_dir, patterns)
        if npy_path is None:
            pending += 1
            continue
        joints = np.load(npy_path, allow_pickle=False)
        if joints.ndim == 3:
            joints = joints[0]
        if joints.ndim != 2 or joints.shape[0] <= max_joint_id or joints.shape[1] < 3:
            pending += 1
            continue
        selected = joints[list(MHR_TO_H36M17), :3].astype(np.float32)
        if not np.isfinite(selected).all():
            pending += 1
            continue
        if pending > 0:
            sequence.extend([selected] * pending)
            pending = 0
        sequence.append(selected)
        last_kp = selected
    if pending > 0 and last_kp is not None:
        sequence.extend([last_kp] * pending)
    if not sequence:
        return None
    return np.stack(sequence, axis=0)


def iter_pose_sequences(source):
    npz_files = sorted(source.glob("*.npz")) + sorted(source.glob("*/output_3D/*.npz"))
    if npz_files:
        for path in npz_files:
            name = path.stem if path.parent == source else path.parent.parent.name
            with np.load(path, allow_pickle=False) as archive:
                yield name, archive["reconstruction"], False
        return
    video_dirs = sorted(p for p in source.iterdir() if p.is_dir())
    found = False
    for video_dir in video_dirs:
        seq = load_sam3d_pose_sequence(video_dir)
        if seq is not None:
            found = True
            yield video_dir.name, seq, True
    if not found:
        raise ValueError(f"No NPZ pose archives or SAM 3D Body trajectories found in {source}")


def save_tensor(tensor, path, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Duplicate or existing feature: {path}")
    mode = "wb" if overwrite else "xb"
    with path.open(mode) as stream:
        torch.save(tensor.cpu(), stream)


def cmd_pose(args):
    if args.keypoint_out is None and args.knowledge_out is None:
        raise ValueError("Provide --keypoint-out and/or --knowledge-out")
    count = 0
    for name, frames, is_sam3d in iter_pose_sequences(args.source):
        stem = video_id(name)
        if args.keypoint_out is not None:
            kp = keypoint_summary(frames, mode=args.mode)
            save_tensor(kp, args.keypoint_out / f"{stem}.pt", args.overwrite)
        if args.knowledge_out is not None:
            tree = motion_tree(
                frames, segments=args.segments, fps=args.fps, uniform_split=is_sam3d
            )
            save_tensor(tree, args.knowledge_out / f"{stem}.pt", args.overwrite)
        count += 1
    print(f"[Pose] Processed {count} videos", flush=True)


def rebuild_top4_skinning(state_dict, n_verts=MHR_EXPECTED_VERTS, topk=4):
    for key in (MHR_KEY_VERT, MHR_KEY_JIDX, MHR_KEY_WGHT):
        if key not in state_dict:
            raise KeyError(f"Missing MHR skinning key: {key}")
    vert = state_dict[MHR_KEY_VERT].detach().cpu().numpy().astype(np.int32)
    jidx = state_dict[MHR_KEY_JIDX].detach().cpu().numpy().astype(np.int32)
    wght = state_dict[MHR_KEY_WGHT].detach().cpu().numpy().astype(np.float32)
    per_v = [[] for _ in range(n_verts)]
    for v, j, w in zip(vert, jidx, wght):
        if w > 0 and 0 <= v < n_verts:
            per_v[v].append((int(j), float(w)))
    skin_idx = np.zeros((n_verts, topk), dtype=np.int32)
    skin_w = np.zeros((n_verts, topk), dtype=np.float32)
    for v in range(n_verts):
        pairs = per_v[v]
        if not pairs:
            continue
        pairs.sort(key=lambda x: x[1], reverse=True)
        pairs = pairs[:topk]
        ids = np.array([p[0] for p in pairs], dtype=np.int32)
        ws = np.array([p[1] for p in pairs], dtype=np.float32)
        total = float(ws.sum())
        if total > 1e-8:
            ws /= total
        skin_idx[v, : len(ids)] = ids
        skin_w[v, : len(ws)] = ws
    return skin_idx, skin_w


def weight_for_joint(skin_idx, skin_w, joint_id):
    wj = np.zeros((skin_idx.shape[0],), dtype=np.float32)
    for k in range(skin_idx.shape[1]):
        mask = skin_idx[:, k] == joint_id
        wj[mask] = np.maximum(wj[mask], skin_w[mask, k])
    return wj


def select_joint_faces(faces, skin_idx, skin_w, joint_ids, n_verts=50, n_faces=20, min_w=0.05):
    result = []
    for joint_id in joint_ids:
        if not (0 <= int(joint_id) < MHR_EXPECTED_JOINTS):
            raise ValueError(f"Joint ID out of range: {joint_id}")
        wj = weight_for_joint(skin_idx, skin_w, int(joint_id))
        cand = np.where(wj >= min_w)[0]
        if cand.size < n_verts:
            cand = np.where(wj > 0)[0]
        if cand.size > 0:
            cand = cand[np.argsort(-wj[cand])[: min(n_verts, cand.size)]]
        face_scores = wj[faces].mean(axis=1)
        collected = []
        used = set()
        if cand.size > 0:
            in_cand = np.isin(faces, cand).sum(axis=1)
            for req in (3, 2, 1):
                f_cand = np.where(in_cand >= req)[0]
                if f_cand.size == 0:
                    continue
                order = f_cand[np.argsort(-face_scores[f_cand])]
                for idx in order:
                    ii = int(idx)
                    if ii not in used:
                        collected.append(ii)
                        used.add(ii)
                        if len(collected) >= n_faces:
                            break
                if len(collected) >= n_faces:
                    break
        if len(collected) < n_faces:
            for idx in np.argsort(-face_scores):
                ii = int(idx)
                if ii not in used:
                    collected.append(ii)
                    used.add(ii)
                    if len(collected) >= n_faces:
                        break
        result.append(np.asarray(collected[:n_faces], dtype=np.int32))
    return result


def encode_mesh_frame(vertices, faces, joint_faces, n_faces=20):
    feats = np.zeros((len(joint_faces), n_faces, 12), dtype=np.float32)
    for j, f_sel in enumerate(joint_faces):
        count = min(len(f_sel), n_faces)
        if count == 0:
            continue
        vidx = faces[f_sel[:count]].astype(np.int32)
        vpos = vertices[vidx].astype(np.float32)
        feats[j, :count, 0:3] = vidx.astype(np.float32)
        feats[j, :count, 3:12] = vpos.reshape(count, 9)
    return torch.from_numpy(feats.reshape(len(joint_faces), n_faces * 12))


def load_ply_mesh_tensor(ply_path, skin_idx, skin_w, face_cache, n_verts, n_faces, min_w):
    import trimesh

    mesh = trimesh.load(str(ply_path), process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if vertices.shape[0] != MHR_EXPECTED_VERTS or not np.isfinite(vertices).all():
        return None
    topo_key = (faces.shape, hashlib.blake2b(faces.tobytes(), digest_size=16).digest())
    joint_faces = face_cache.get(topo_key)
    if joint_faces is None:
        joint_faces = select_joint_faces(
            faces,
            skin_idx,
            skin_w,
            MHR_TO_H36M17,
            n_verts=n_verts,
            n_faces=n_faces,
            min_w=min_w,
        )
        face_cache[topo_key] = joint_faces
    return encode_mesh_frame(vertices, faces, joint_faces, n_faces=n_faces)


def extract_video_mesh_feature(video_dir, frames_dir, skin_idx, skin_w, face_cache, args):
    _, traj = find_trajectory_json(video_dir)
    if traj is None:
        return None
    selected_indices = traj["selected_indices"]
    proc_dirs = list_frame_dirs(video_dir)
    frame_names = traj.get("frame_names")
    mapping = {}
    if frame_names and len(frame_names) == len(selected_indices):
        for fname, pid in zip(frame_names, selected_indices):
            fnum = frame_number_of(fname)
            if fnum is not None:
                mapping[fnum] = (video_dir / fname, int(pid))
    else:
        for fdir, pid in zip(proc_dirs, selected_indices):
            fnum = frame_number_of(fdir.name)
            if fnum is not None:
                mapping[fnum] = (fdir, int(pid))
    if frames_dir is not None and (frames_dir / video_dir.name).is_dir():
        real_imgs = sorted(
            (
                p
                for p in (frames_dir / video_dir.name).iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ),
            key=natural_frame_key,
        )
        timeline = [frame_number_of(p.stem) for p in real_imgs if frame_number_of(p.stem) is not None]
    else:
        timeline = sorted(mapping.keys())
    if not timeline:
        return None
    tensors = []
    pending = 0
    last_tensor = None
    for fnum in timeline:
        entry = mapping.get(fnum)
        feat = None
        if entry is not None:
            frame_dir, pid = entry
            if pid >= 0 and frame_dir.is_dir():
                patterns = [f"{frame_dir.name}_mesh_{pid:03d}.ply", f"{fnum:06d}_mesh_{pid:03d}.ply"]
                ply_path = find_in_frame_dir(frame_dir, patterns)
                if ply_path is not None:
                    try:
                        feat = load_ply_mesh_tensor(
                            ply_path,
                            skin_idx,
                            skin_w,
                            face_cache,
                            args.n_verts,
                            args.n_faces,
                            args.min_weight,
                        )
                    except Exception:
                        feat = None
        if feat is not None:
            if pending > 0:
                tensors.extend([feat] * pending)
                pending = 0
            tensors.append(feat)
            last_tensor = feat
        elif last_tensor is not None:
            tensors.append(last_tensor)
        else:
            pending += 1
    if not tensors:
        return torch.zeros((len(MHR_TO_H36M17), args.n_faces * 12), dtype=torch.float32)
    return torch.stack(tensors, dim=0).mean(dim=0)


def cmd_mesh(args):
    if not args.mhr_model.is_file():
        raise FileNotFoundError(args.mhr_model)
    mhr = torch.jit.load(str(args.mhr_model), map_location="cpu")
    skin_idx, skin_w = rebuild_top4_skinning(mhr.state_dict())
    del mhr
    face_cache = {}
    video_dirs = sorted(p for p in args.sam_dir.iterdir() if p.is_dir())
    if not video_dirs:
        raise ValueError(f"No video directories found in {args.sam_dir}")
    count = 0
    for video_dir in video_dirs:
        feat = extract_video_mesh_feature(
            video_dir, args.frames, skin_idx, skin_w, face_cache, args
        )
        if feat is None:
            continue
        save_tensor(feat, args.output / f"{video_id(video_dir.name)}.pt", args.overwrite)
        count += 1
    print(f"[Mesh] Processed {count} videos", flush=True)


@torch.no_grad()
def cmd_comment(args):
    from transformers import T5EncoderModel, T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(args.model)
    encoder = T5EncoderModel.from_pretrained(args.model).eval().to(args.device)
    count = 0
    for row in read_rows(args.source):
        inputs = tokenizer(row["comment"], return_tensors="pt", truncation=True).to(args.device)
        embedding = encoder(**inputs).last_hidden_state.mean(dim=1).squeeze(0)
        if embedding.shape != (768,):
            raise ValueError("Expected T5-base comment width 768")
        save_tensor(embedding, args.output / f"{video_id(row['name'])}.pt", args.overwrite)
        count += 1
    print(f"[Comment] Processed {count} videos", flush=True)


def sample_frames(frame_count, fps):
    if frame_count < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video length or FPS")
    last = frame_count - 1
    count = max(128, min(512, 4 * int((last / fps) // 4)))
    step = last / count
    return (step / 2 + np.round(step * np.arange(count))).astype(int).clip(0, last)


@torch.no_grad()
def cmd_feature(args):
    from decord import VideoReader, cpu
    from PIL import Image
    from torchvision import transforms as T
    from transformers import AutoModel

    files = sorted(args.source.glob("*.mp4"))
    if not files:
        raise ValueError("Expected a directory of .mp4 videos")
    if not args.trust_model_code:
        raise ValueError(
            "Review the local InternVideo model code before enabling --trust-model-code"
        )
    encoder = AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    encoder = encoder.eval().to(device=args.device, dtype=torch.bfloat16)
    transform = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    count = 0
    for path in files:
        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        indices = sample_frames(len(reader), reader.get_avg_fps())
        frames = [
            transform(Image.fromarray(reader[int(i)].asnumpy()).convert("RGB").resize((448, 448)))
            for i in indices
        ]
        pixels = torch.stack(frames).to(device=args.device, dtype=torch.bfloat16)
        tokens = encoder.extract_feature(pixels).mean(dim=0)
        if tokens.shape != (16, 4096):
            raise ValueError(f"{path}: expected (16,4096) visual tokens, got {tuple(tokens.shape)}")
        save_tensor(tokens, args.output / f"{video_id(path.stem)}.pt", args.overwrite)
        count += 1
    print(f"[Feature] Processed {count} videos", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"

    p_frames = sub.add_parser("frames")
    p_frames.add_argument("--videos", type=Path, required=True)
    p_frames.add_argument("--output", type=Path, required=True)
    p_frames.add_argument("--fps", type=float, default=1.0)
    p_frames.set_defaults(func=cmd_frames)

    p_sam = sub.add_parser("sam3d")
    p_sam.add_argument("--frames", type=Path, required=True)
    p_sam.add_argument("--output", type=Path, required=True)
    p_sam.add_argument("--model", default="facebook/sam-3d-body-dinov3")
    p_sam.add_argument("--detector", default="vitdet")
    p_sam.add_argument("--fov", default="moge2")
    p_sam.add_argument("--device", default=default_device)
    p_sam.add_argument("--save-vis", action="store_true")
    p_sam.set_defaults(func=cmd_sam3d)

    p_track = sub.add_parser("track")
    p_track.add_argument("--sam-dir", type=Path, required=True)
    p_track.add_argument("--video")
    p_track.add_argument("--start-frame", type=int, default=1)
    p_track.add_argument("--start-person", type=int, default=0)
    p_track.add_argument("--fill-value", type=int, default=0)
    p_track.add_argument("--max-dist", type=float, default=500.0)
    p_track.add_argument("--max-lost", type=int, default=10)
    p_track.set_defaults(func=cmd_track)

    p_pose = sub.add_parser("pose")
    p_pose.add_argument("--source", type=Path, required=True)
    p_pose.add_argument("--keypoint-out", type=Path)
    p_pose.add_argument("--knowledge-out", type=Path)
    p_pose.add_argument("--mode", choices=("mean", "center"), default="mean")
    p_pose.add_argument("--segments", type=int, default=64)
    p_pose.add_argument("--fps", type=float, default=30.0)
    p_pose.add_argument("--overwrite", action="store_true")
    p_pose.set_defaults(func=cmd_pose)

    p_mesh = sub.add_parser("mesh")
    p_mesh.add_argument("--sam-dir", type=Path, required=True)
    p_mesh.add_argument("--mhr-model", type=Path, required=True)
    p_mesh.add_argument("--output", type=Path, required=True)
    p_mesh.add_argument("--frames", type=Path)
    p_mesh.add_argument("--n-verts", type=int, default=50)
    p_mesh.add_argument("--n-faces", type=int, default=20)
    p_mesh.add_argument("--min-weight", type=float, default=0.05)
    p_mesh.add_argument("--overwrite", action="store_true")
    p_mesh.set_defaults(func=cmd_mesh)

    p_comment = sub.add_parser("comment")
    p_comment.add_argument("--source", type=Path, required=True)
    p_comment.add_argument("--output", type=Path, required=True)
    p_comment.add_argument("--model", default="google-t5/t5-base")
    p_comment.add_argument("--device", default=default_device)
    p_comment.add_argument("--overwrite", action="store_true")
    p_comment.set_defaults(func=cmd_comment)

    p_feat = sub.add_parser("feature")
    p_feat.add_argument("--source", type=Path, required=True)
    p_feat.add_argument("--output", type=Path, required=True)
    p_feat.add_argument("--model", type=Path, required=True)
    p_feat.add_argument("--device", default=default_device)
    p_feat.add_argument("--trust-model-code", action="store_true")
    p_feat.add_argument("--overwrite", action="store_true")
    p_feat.set_defaults(func=cmd_feature)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
