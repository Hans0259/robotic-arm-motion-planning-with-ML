"""NumPy-only shard validation and atomic checkpoint writing."""

import os
from pathlib import Path
import tempfile

import numpy as np

SAMPLE_KEYS = ("start", "goal", "obstacles", "obstacle_mask", "trajectory",
               "scene_id", "scene_seed")
LOWER = np.array([-3.14, -3.14, -2.861, -3.14, -3.14, -3.14])
UPPER = -LOWER


def atomic_npz(path, arrays):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def validate_scene(data, scene_id, scene_seed, expected_count, obstacles):
    for key in SAMPLE_KEYS:
        if key not in data:
            raise ValueError(f"Scene {scene_id}: missing {key}")
    count = len(data["start"])
    if 'straight_valid' in data:
        labels = data['straight_valid']
        if labels.shape != (count,) or not np.isin(labels, [0, 1]).all():
            raise ValueError(f'Scene {scene_id}: invalid straight_valid labels')
    if expected_count is not None and count != expected_count:
        raise ValueError(f"Scene {scene_id}: expected {expected_count} samples, got {count}")
    shapes = dict(start=(count, 6), goal=(count, 6),
                  obstacles=(count, 20, 4), obstacle_mask=(count, 20),
                  trajectory=(count, 32, 6), scene_id=(count,), scene_seed=(count,))
    for key, shape in shapes.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Scene {scene_id}: invalid {key} shape/values")
    if not (data["scene_id"] == scene_id).all() or not (data["scene_seed"] == scene_seed).all():
        raise ValueError(f"Scene {scene_id}: wrong scene identity")
    if count == 0:
        return
    mask = data["obstacle_mask"]
    if not np.isin(mask, [0, 1]).all() or not (mask.sum(axis=1) == obstacles).all():
        raise ValueError(f"Scene {scene_id}: invalid obstacle mask/count")
    if not (data["obstacles"] == data["obstacles"][0]).all() or not (mask == mask[0]).all():
        raise ValueError(f"Scene {scene_id}: layout changes within shard")
    if not (data["obstacles"][mask == 1, 3] > 0).all():
        raise ValueError(f"Scene {scene_id}: nonpositive sphere radius")
    trajectory = data["trajectory"]
    if not np.allclose(trajectory[:, 0], data["start"], atol=1e-4, rtol=0):
        raise ValueError(f"Scene {scene_id}: start mismatch")
    if not np.allclose(trajectory[:, -1], data["goal"], atol=1e-4, rtol=0):
        raise ValueError(f"Scene {scene_id}: goal mismatch")
    if (trajectory < LOWER - 1e-6).any() or (trajectory > UPPER + 1e-6).any():
        raise ValueError(f"Scene {scene_id}: joint limit violation")
    pairs = np.concatenate([data["start"], data["goal"]], axis=1)
    if len(np.unique(pairs, axis=0)) != count:
        raise ValueError(f"Scene {scene_id}: duplicated start/goal pairs")
