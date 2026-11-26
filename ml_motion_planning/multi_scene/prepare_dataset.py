"""Validate all completed scenes and split by scene, never by trajectory.

No MoveIt required. Output NPZ files retain the original training field names.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scene_data import SAMPLE_KEYS, atomic_npz, load_npz, validate_scene

HERE = Path(__file__).resolve().parent


def prepare(input_dir, output_dir, val_scenes=50, test_scenes=50, seed=42,
            check_only=False):
    settings = json.loads((input_dir / "collection.json").read_text())
    total = settings["num_environments"]
    count = settings["trajectories_per_environment"]
    if not check_only and (min(val_scenes, test_scenes) < 0 or val_scenes + test_scenes >= total):
        raise ValueError("Split sizes must be nonnegative and leave at least one training scene")
    fingerprints = set()
    # Validate before creating any split files. Partial shards are never merged.
    for scene_id in range(total):
        path = input_dir / f"scene_{scene_id:04d}.npz"
        if not path.exists():
            raise ValueError(f"Missing complete shard {path}; collection is incomplete")
        data = load_npz(path)
        validate_scene(data, scene_id, settings["scene_seed"] + scene_id,
                       count, settings["obstacles"])
        if not settings.get('blocked_only', True) and 'straight_valid' not in data:
            raise ValueError(f'Mixed scene is missing straight_valid labels: {path}')
        key = data["obstacles"][0].tobytes()
        if key in fingerprints:
            raise ValueError(f"Repeated environment layout: {path}")
        fingerprints.add(key)
    print(f"Validated {total} distinct scenes x {count} = {total * count} trajectories")
    if check_only:
        return
    order = np.random.default_rng(seed).permutation(total)
    train_count = total - val_scenes - test_scenes
    splits = dict(train=order[:train_count],
                  val=order[train_count:train_count + val_scenes],
                  test=order[train_count + val_scenes:])
    # A fresh destination avoids silently replacing an existing dataset split.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Split output directory must be empty; choose a new --output")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "source": str(input_dir.resolve()), "scenes": {}}
    for name, ids in splits.items():
        manifest["scenes"][name] = ids.tolist()
        if not len(ids):
            continue
        shards = [load_npz(input_dir / f"scene_{i:04d}.npz") for i in ids]
        arrays = {key: np.concatenate([shard[key] for shard in shards]) for key in SAMPLE_KEYS}
        if not settings.get('blocked_only', True):
            arrays['straight_valid'] = np.concatenate([shard['straight_valid'] for shard in shards])
        atomic_npz(output_dir / f"{name}_dataset.npz", arrays)
        print(f"{name}: {len(ids)} scenes, {len(arrays['start'])} trajectories")
    (output_dir / "split.json").write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "data" / "scenes")
    parser.add_argument("--output", type=Path, default=HERE / "data" / "splits")
    parser.add_argument("--val-scenes", type=int, default=50)
    parser.add_argument("--test-scenes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    prepare(args.input, args.output, args.val_scenes, args.test_scenes,
            args.seed, args.check_only)


if __name__ == "__main__":
    main()
