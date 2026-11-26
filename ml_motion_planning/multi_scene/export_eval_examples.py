"""Regenerate selected evaluation rows for RViz, without changing MoveIt's scene.

Historical validity flags describe the OLD evaluation, not the regenerated paths.
Use replay_example.py --check to check a regenerated path with MoveIt again.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def generate(model, std, sample, noise, steps, device):
    import torch
    from flow_model import straight_line_middle

    k = len(noise)
    start, goal, obstacles, mask = [
        sample[key].to(device).unsqueeze(0).expand(k, *sample[key].shape)
        for key in ("start", "goal", "obstacles", "obstacle_mask")
    ]
    x = noise
    with torch.no_grad():
        for step in range(steps):
            t = torch.full((k, 1), step / steps, device=device)
            x = x + model(x, t, start, goal, obstacles, mask) / steps
        middle = (straight_line_middle(start, goal, model.num_waypoints)
                  + x.reshape(k, model.num_waypoints - 2, model.dof) * std)
        return torch.cat([start[:, None], middle, goal[:, None]], dim=1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 5, 60])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.evaluation / "summary.json").read_text())
    with np.load(args.evaluation / "cases.npz", allow_pickle=False) as archive:
        cases = {key: archive[key] for key in archive.files}
    rows = sorted(set(args.rows))
    if not rows or rows[0] < 0 or rows[-1] >= len(cases["indices"]):
        parser.error("Row index out of range")
    if args.output.exists():
        parser.error("Use a fresh output directory to avoid overwriting examples")

    import torch
    sys.path.insert(0, str(HERE.parent))
    from flow_model import FlowMatchingModel
    from torch_dataset import RobotTrajectoryDataset

    # Limit CPU inference threads; this is a small offline diagnostic, not training.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(summary["seed"])
    checkpoint = torch.load(summary["model"], map_location=device, weights_only=True)
    # Initialization consumes CPU RNG in the original evaluation too.
    model = FlowMatchingModel(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    std = checkpoint["res_std"].to(device)
    dataset = RobotTrajectoryDataset(summary["dataset"])
    args.output.mkdir(parents=True)
    examples = []
    for row in range(rows[-1] + 1):
        # Advance noise RNG for skipped rows. Inference itself is deterministic.
        noise = torch.randn(summary["candidates"], model.trajectory_dim, device=device)
        if row not in rows:
            continue
        index = int(cases["indices"][row])
        sample = dataset[index]
        scene = int(cases["scene_id"][row])
        trajectories = generate(model, std, sample, noise, summary["steps"], device)
        chosen = {0}
        successful = np.flatnonzero(cases["flags"][row])
        if len(successful):
            chosen.add(int(successful[0]))
        for candidate in sorted(chosen):
            name = f"row{row:03d}_scene{scene:04d}_candidate{candidate:02d}.npz"
            path = args.output / name
            trajectory = trajectories[candidate]
            lower = np.array([-3.14, -3.14, -2.861, -3.14, -3.14, -3.14])
            within_limits = bool(np.isfinite(trajectory).all()
                                 and (trajectory >= lower).all()
                                 and (trajectory <= -lower).all())
            with path.open("xb") as stream:
                np.savez_compressed(stream,
                    start=sample["start"].numpy(), goal=sample["goal"].numpy(),
                    obstacles=sample["obstacles"].numpy(),
                    obstacle_mask=sample["obstacle_mask"].numpy(),
                    generated_trajectory=trajectory,
                    expert_trajectory=sample["trajectory"].numpy())
            entry = dict(file=name, row=row, dataset_index=index, scene_id=scene,
                         candidate=candidate,
                         historical_valid=bool(cases["flags"][row, candidate]),
                         historical_successful_candidates=successful.tolist(),
                         regenerated_within_limits=within_limits,
                         regenerated_collision_checked=False,
                         max_joint_jump_rad=float(np.abs(np.diff(trajectory, axis=0)).max()))
            examples.append(entry)
            print(json.dumps(entry), flush=True)
    manifest = dict(evaluation=str(args.evaluation.resolve()), device=str(device),
                    note="Regenerated, not archived original trajectories. Historical flags may not match. "
                         "Device, software or checkpoint changes can change paths. Recheck with MoveIt.",
                    examples=examples)
    (args.output / "examples.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
