"""Collect fixed-size scene shards, reusing the original MoveIt collector.

Run --help without ROS; actual collection requires a running CR10 MoveIt demo.
Only this directory's data is written. No training is started.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from scene_data import atomic_npz, load_npz, validate_scene

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-environments", type=int, default=500)
    parser.add_argument("--trajectories-per-environment", type=int, default=200)
    parser.add_argument("--max-attempts-per-environment", type=int, default=10000)
    parser.add_argument("--obstacles", type=int, default=10)
    parser.add_argument("--scene-seed", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7, help="Start/goal RNG seed")
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="Checkpoint every N attempts, including failed attempts")
    parser.add_argument("--planning-time", type=float, default=5.0)
    parser.add_argument("--include-straight", action="store_true",
                        help="Also accept collision-free straight paths; their ratio follows sampling")
    parser.add_argument("--output", type=Path,
                        help="Default: data/scenes_mixed with --include-straight, otherwise data/scenes")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ("num_environments", "trajectories_per_environment",
                 "max_attempts_per_environment", "checkpoint_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 1 <= args.obstacles <= 20:
        parser.error("--obstacles must be between 1 and 20")
    if args.scene_seed < 0 or args.seed < 0 or args.planning_time <= 0:
        parser.error("Seeds must be nonnegative and planning time positive")
    if args.output is None:
        args.output = HERE / 'data' / ('scenes_mixed' if args.include_straight else 'scenes')
    args.output = args.output.resolve()
    return args


def load_original():
    # The original module imports dataset.py by its unqualified name.
    sys.path.insert(0, str(PARENT))
    spec = importlib.util.spec_from_file_location(
        "original_moveit_collector", PARENT / "collect_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def apply_environment(node, scene_seed):
    from dobot_planning_scene.grid_random_algorithm import generate_grid_spheres
    from dobot_planning_scene.random_scene import apply_scene, remove_spheres

    objects = generate_grid_spheres(
        num_spheres=node.args.obstacles, random_seed=scene_seed
    )
    # The current generator can return None if it cannot place every sphere.
    if objects is None or len(objects) != node.args.obstacles:
        raise RuntimeError(f"Scene seed {scene_seed}: could not place all spheres")
    encoded = []
    for obj in objects:
        if obj.header.frame_id != node.args.frame:
            raise RuntimeError(f"Unexpected obstacle frame: {obj.header.frame_id}")
        if not obj.primitives or not obj.primitive_poses:
            raise RuntimeError("Sphere has no primitive/pose")
        position = obj.primitive_poses[0].position
        encoded.append([position.x, position.y, position.z,
                        obj.primitives[0].dimensions[0]])
    if node.previous_ids:
        remove_spheres(node, node.apply, node.previous_ids)
    apply_scene(node, node.apply, objects)
    node.previous_ids = [obj.id for obj in objects]
    return np.asarray(encoded, dtype=np.float32)


def prepare_run(args, original_config):
    """Keep resumed runs from silently mixing different collection settings."""
    settings = dict(original_config)
    for key in ("samples", "max_attempts", "output"):
        settings.pop(key, None)
    settings.update(
        seed=args.seed, obstacles=args.obstacles, planning_time=args.planning_time,
        num_environments=args.num_environments,
        trajectories_per_environment=args.trajectories_per_environment,
        scene_seed=args.scene_seed, format_version=1,
        blocked_only=not getattr(args, 'include_straight', False),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "collection.json"
    if manifest.exists():
        if not args.resume:
            raise ValueError("Output already contains a run. Use --resume or a new --output.")
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("Collection settings differ from the saved run; use a new --output.")
    else:
        if list(args.output.iterdir()):
            raise ValueError("Output is not empty and has no collection.json; use a new directory.")
        with manifest.open("x") as stream:
            json.dump(settings, stream, indent=2, sort_keys=True)
    return settings


def pack_checkpoint(samples, scene_id, scene_seed, args, node, attempts):
    # Empty checkpoints also store RNG/attempt progress for difficult scenes.
    arrays = {
        "start": np.empty((0, 6), np.float32),
        "goal": np.empty((0, 6), np.float32),
        "obstacles": np.empty((0, 20, 4), np.float32),
        "obstacle_mask": np.empty((0, 20), np.float32),
        "trajectory": np.empty((0, 32, 6), np.float32),
    }
    if samples:
        arrays = {key: np.stack([sample[key] for sample in samples])
                  for key in arrays}
    if getattr(args, 'include_straight', False):
        arrays['straight_valid'] = np.asarray(
            [sample['straight_valid'] for sample in samples], dtype=bool)
    count = len(samples)
    arrays.update(
        scene_id=np.full(count, scene_id, dtype=np.int64),
        scene_seed=np.full(count, scene_seed, dtype=np.int64),
        attempts=np.asarray(attempts, dtype=np.int64),
        rng_state=np.asarray(json.dumps(node.rng.bit_generator.state)),
    )
    return arrays


def collect(node, args, original, set_scene=apply_environment):
    from dataset import create_sample

    # Check finished shards before changing the live scene.
    fingerprints = set()
    completed = set()
    for scene_id in range(args.num_environments):
        path = args.output / f"scene_{scene_id:04d}.npz"
        if path.exists():
            arrays = load_npz(path)
            validate_scene(arrays, scene_id, args.scene_seed + scene_id,
                           args.trajectories_per_environment, args.obstacles)
            key = arrays["obstacles"][0].tobytes()
            if key in fingerprints:
                raise ValueError(f"Duplicate obstacle layout: {path}")
            fingerprints.add(key)
            completed.add(scene_id)

    for scene_id in range(args.num_environments):
        if scene_id in completed:
            print(f"Scene {scene_id}: complete, skipping", flush=True)
            continue
        scene_seed = args.scene_seed + scene_id
        final = args.output / f"scene_{scene_id:04d}.npz"
        partial = args.output / f"scene_{scene_id:04d}.partial.npz"
        obs = set_scene(node, scene_seed)
        template = create_sample(np.zeros(6), np.zeros(6), obs, np.zeros((32, 6)))
        fingerprint = template["obstacles"].tobytes()
        if fingerprint in fingerprints:
            raise ValueError(f"Scene {scene_id} repeats another environment")

        node.rng = np.random.default_rng(np.random.SeedSequence([args.seed, scene_id]))
        attempts = 0
        samples = []
        pairs = set()
        if partial.exists():
            arrays = load_npz(partial)
            validate_scene(arrays, scene_id, scene_seed, None, args.obstacles)
            if len(arrays["start"]) > args.trajectories_per_environment:
                raise ValueError("Partial shard has too many samples")
            if len(arrays["start"]) and not np.array_equal(
                arrays["obstacles"][0], template["obstacles"]
            ):
                raise ValueError("Regenerated scene differs from checkpoint")
            samples = [{key: arrays[key][i] for key in template}
                       for i in range(len(arrays["start"]))]
            if getattr(args, 'include_straight', False):
                if 'straight_valid' not in arrays:
                    raise ValueError('Mixed checkpoint is missing straight_valid labels')
                for i, sample in enumerate(samples):
                    sample['straight_valid'] = arrays['straight_valid'][i]
            attempts = int(arrays["attempts"])
            node.rng.bit_generator.state = json.loads(str(arrays["rng_state"]))
            pairs = {np.concatenate([sample["start"], sample["goal"]]).tobytes()
                     for sample in samples}
        print(f"Scene {scene_id + 1}/{args.num_environments}, seed={scene_seed}: "
              f"resuming at {len(samples)} samples, {attempts} attempts", flush=True)

        try:
            while (len(samples) < args.trajectories_per_environment
                   and attempts < args.max_attempts_per_environment):
                attempts += 1
                try:
                    start = node.sample_valid_configuration()
                    goal = node.sample_valid_configuration() if start is not None else None
                    if goal is None:
                        continue
                    straight = node.straight_path_valid(start, goal)
                    include_straight = getattr(args, 'include_straight', False)
                    if straight:
                        if not include_straight:
                            continue
                        # A safe direct path is already an expert solution.
                        sampled = np.linspace(start, goal, 32).astype(np.float32)
                    else:
                        raw = node.plan(start, goal)
                        if raw is None or len(raw) < 2:
                            continue
                        sampled = original.resample_joint_path(raw)
                    if not node.path_valid(sampled):
                        continue
                    # Exact saved endpoints; MoveIt goal tolerances may shift goal.
                    sample = create_sample(sampled[0], sampled[-1], obs, sampled)
                    if include_straight:
                        # Label the actual saved endpoints, including float32
                        # rounding and MoveIt goal tolerance shifts.
                        sample['straight_valid'] = node.straight_path_valid(sampled[0], sampled[-1])
                    pair = np.concatenate([sample["start"], sample["goal"]]).tobytes()
                    if pair in pairs:
                        continue
                    pairs.add(pair)
                    samples.append(sample)
                    node.get_logger().info(
                        f"Scene {scene_id + 1}/{args.num_environments}: "
                        f"{len(samples)}/{args.trajectories_per_environment} "
                        f"(attempt {attempts})"
                    )
                except ValueError as exc:
                    node.get_logger().warning(f"Rejected candidate: {exc}")
                # Service failures deliberately propagate: don't consume 10000
                # attempts while MoveIt is unavailable or the scene is uncertain.
                finally:
                    if attempts % args.checkpoint_every == 0:
                        atomic_npz(partial, pack_checkpoint(
                            samples, scene_id, scene_seed, args, node, attempts))
        finally:
            # Save accepted samples on Ctrl+C or service errors as well.
            atomic_npz(partial, pack_checkpoint(
                samples, scene_id, scene_seed, args, node, attempts))

        if len(samples) != args.trajectories_per_environment:
            raise RuntimeError(
                f"Scene {scene_id} has {len(samples)}/{args.trajectories_per_environment} "
                f"after {attempts} attempts. Saved {partial}. Increase "
                "--max-attempts-per-environment and use --resume; "
                "this scene was NOT counted as complete."
            )
        arrays = pack_checkpoint(samples, scene_id, scene_seed, args, node, attempts)
        validate_scene(arrays, scene_id, scene_seed,
                       args.trajectories_per_environment, args.obstacles)
        atomic_npz(final, arrays)
        fingerprints.add(fingerprint)
        print(f"Saved {final}", flush=True)
        if getattr(args, 'include_straight', False):
            direct = int(arrays['straight_valid'].sum())
            print(f"Scene {scene_id}: straight-valid={direct}, blocked={len(samples)-direct}", flush=True)


def main():
    args = parse_args()
    original = load_original()
    prepare_run(args, original.CONFIG)
    node_args = argparse.Namespace(**{
        **original.CONFIG, "seed": args.seed, "obstacles": args.obstacles,
        "planning_time": args.planning_time,
    })
    original.rclpy.init()
    node = None
    try:
        node = original.Collector(node_args)
        collect(node, args, original)
    except KeyboardInterrupt:
        print("Stopped. Run the same command with --resume to continue.")
    finally:
        if node is not None:
            node.destroy_node()
        if original.rclpy.ok():
            original.rclpy.shutdown()


if __name__ == "__main__":
    main()
