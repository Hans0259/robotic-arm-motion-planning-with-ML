"""Evaluate the existing Flow Matching checkpoint across held-out scenes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def select_cases(scene_ids, per_scene, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for scene in np.unique(scene_ids):
        ids = np.flatnonzero(scene_ids == scene)
        selected.extend(ids if per_scene == 0 else np.sort(
            rng.choice(ids, min(per_scene, len(ids)), replace=False)))
    return np.asarray(selected, dtype=int)


def metrics(flags, expert, straight):
    return dict(cases=len(flags), expert_valid=float(np.mean(expert)),
                straight_valid=float(np.mean(straight)),
                success_at_1=float(flags[:, 0].mean()),
                per_candidate_success=float(flags.mean()),
                success_at_k=float(flags.any(axis=1).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--data', type=Path, default=HERE / 'data/splits_completed_164')
    parser.add_argument('--model', type=Path, default=HERE / 'runs/flow_completed_164/flow_model.pth')
    parser.add_argument('--per-scene', type=int, default=5, help='Tasks per scene; 0 means all')
    parser.add_argument('--candidates', type=int, default=8)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, help='Fresh result directory')
    parser.add_argument('--dry-run', action='store_true', help='Inspect selection without ROS or PyTorch')
    args = parser.parse_args()
    if args.per_scene < 0 or args.candidates < 1 or args.steps < 1:
        parser.error('per-scene must be >= 0; candidates and steps must be positive')
    dataset_path = args.data / f'{args.split}_dataset.npz'
    with np.load(dataset_path, allow_pickle=False) as data:
        scenes = data['scene_id'].copy()
    indices = select_cases(scenes, args.per_scene, args.seed)
    if not len(indices):
        raise ValueError('No evaluation cases')
    print(f'{args.split}: {len(np.unique(scenes))} scenes, {len(indices)} tasks, '
          f'{args.candidates} candidates/task', flush=True)
    print('Model:', args.model, flush=True)
    if args.dry_run:
        return

    import rclpy
    import torch
    import evaluate as evaluation
    from torch_dataset import RobotTrajectoryDataset
    from model_factory import model_from_checkpoint

    output = args.output
    if output is None:
        from datetime import datetime
        output = HERE / 'runs' / f'eval_{args.split}_{datetime.now():%Y%m%d_%H%M%S}'
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.model, map_location=evaluation.DEVICE, weights_only=True)
    model = model_from_checkpoint(checkpoint).to(evaluation.DEVICE)
    model.eval()
    res_std = checkpoint['res_std'].to(evaluation.DEVICE)
    dataset = RobotTrajectoryDataset(dataset_path)
    flags = np.zeros((len(indices), args.candidates), dtype=bool)
    expert_ok = np.zeros(len(indices), dtype=bool)
    straight_ok = np.zeros(len(indices), dtype=bool)
    rclpy.init()
    node = None
    try:
        node = evaluation.Collector(argparse.Namespace(**evaluation.CONFIG))
        scene_key = None
        for row, index in enumerate(indices):
            sample = dataset[int(index)]
            obstacles = sample['obstacles'].numpy()
            mask = sample['obstacle_mask'].numpy()
            key = obstacles.tobytes() + mask.tobytes()
            if key != scene_key:
                evaluation.set_scene(node, obstacles, mask)
                scene_key = key
            expert = sample['trajectory'].numpy().astype(np.float64)
            expert_ok[row] = evaluation.trajectory_valid(node, expert)
            straight_ok[row] = evaluation.trajectory_valid(
                node, np.linspace(expert[0], expert[-1], len(expert)))
            candidates = evaluation.generate(model, res_std,
                *(sample[k].to(evaluation.DEVICE) for k in
                  ('start', 'goal', 'obstacles', 'obstacle_mask')),
                args.candidates, args.steps)
            for k, trajectory in enumerate(candidates):
                flags[row, k] = evaluation.trajectory_valid(node, trajectory)
            print(f'[{row+1}/{len(indices)}] scene={scenes[index]} '
                  f'expert={expert_ok[row]} valid={flags[row].sum()}/{args.candidates}', flush=True)
            np.savez_compressed(output / 'cases.npz', indices=indices[:row+1],
                scene_id=scenes[indices[:row+1]], flags=flags[:row+1],
                expert_valid=expert_ok[:row+1], straight_valid=straight_ok[:row+1])
        summary = dict(model=str(args.model.resolve()), dataset=str(dataset_path.resolve()),
            seed=args.seed, candidates=args.candidates, steps=args.steps,
            overall=metrics(flags, expert_ok, straight_ok), by_scene={})
        for scene in np.unique(scenes[indices]):
            mask = scenes[indices] == scene
            summary['by_scene'][str(scene)] = metrics(flags[mask], expert_ok[mask], straight_ok[mask])
        summary['by_task_type'] = {}
        for name, mask in (('straight', straight_ok), ('blocked', ~straight_ok)):
            if mask.any():
                summary['by_task_type'][name] = metrics(
                    flags[mask], expert_ok[mask], straight_ok[mask])
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary['overall'], indent=2), flush=True)
        print(json.dumps(summary['by_task_type'], indent=2), flush=True)
        print('Results:', output, flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
