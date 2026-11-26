"""Replay an exported generated/expert trajectory without overwriting old data.

Requires MoveIt/RViz. Updates the shared planning scene to this example's layout.
Do not run simultaneously with collection/evaluation that uses the same scene.
"""

import argparse
from pathlib import Path
import sys

import numpy as np


def read_trajectory(path, expert=False):
    with np.load(path, allow_pickle=False) as data:
        key = "expert_trajectory" if expert else "generated_trajectory"
        trajectory = np.asarray(data[key], dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[1] != 6 or len(trajectory) < 2:
        raise ValueError(f"Invalid trajectory shape: {trajectory.shape}")
    if not np.isfinite(trajectory).all():
        raise ValueError("Trajectory contains NaN/inf")
    return trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--expert", action="store_true", help="Replay expert instead of generated path")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--segment-duration", type=float, default=0.4)
    parser.add_argument("--check", action="store_true", help="Recheck selected path with MoveIt before playback; requires PyTorch")
    args = parser.parse_args()
    if args.segment_duration <= 0:
        parser.error("Segment duration must be positive")
    trajectory = read_trajectory(args.file, args.expert)
    print(f"{'EXPERT' if args.expert else 'GENERATED'}: {args.file.resolve()}", flush=True)
    print("Visualization only; does not command the robot.", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import visualize_trajectory as viewer

    if args.check:
        import rclpy
        import evaluate as evaluation
        from collect_dataset import Collector, CONFIG
        rclpy.init()
        node = None
        try:
            node = Collector(argparse.Namespace(**CONFIG))
            with np.load(args.file, allow_pickle=False) as data:
                evaluation.set_scene(node, data["obstacles"], data["obstacle_mask"])
            valid = evaluation.trajectory_valid(node, trajectory)
            print(f"Current MoveIt validity: {'PASS' if valid else 'FAIL'}", flush=True)
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()
    viewer.DATA_PATH = args.file.resolve()
    viewer.LOOP = args.loop
    viewer.SEGMENT_DURATION = args.segment_duration
    viewer.load_trajectory = lambda: trajectory
    viewer.main()


if __name__ == "__main__":
    main()
