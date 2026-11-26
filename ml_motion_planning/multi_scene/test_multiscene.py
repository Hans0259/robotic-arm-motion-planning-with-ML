"""Offline tests for collection boundaries, resume and scene-separated splits."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from collect_multiscene import collect, prepare_run
from prepare_dataset import prepare
from scene_data import atomic_npz, load_npz, validate_scene


class FakeNode:
    def __init__(self, fail_after=None):
        self.rng = np.random.default_rng(0)
        self.calls = 0
        self.fail_after = fail_after
        self.scenes = []

    def sample_valid_configuration(self):
        self.calls += 1
        if self.calls == self.fail_after:
            raise KeyboardInterrupt
        return self.rng.uniform(-1, 1, 6)

    def straight_path_valid(self, start, goal):
        return False

    def plan(self, start, goal):
        return np.linspace(start, goal, 32)

    def path_valid(self, path):
        return True

    def get_logger(self):
        return self

    def info(self, message):
        pass

    def warning(self, message):
        pass


class FakeOriginal:
    @staticmethod
    def resample_joint_path(raw):
        return raw.astype(np.float32)


def fake_scene(node, seed):
    node.scenes.append(seed)
    return np.array([[seed / 10000, 0, 0.5, 0.1]], dtype=np.float32)


class MultiSceneTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.args = argparse.Namespace(
            output=self.root / "scenes", num_environments=3,
            trajectories_per_environment=4, max_attempts_per_environment=100,
            obstacles=1, scene_seed=1000, seed=7, checkpoint_every=2,
            planning_time=5.0, resume=False,
        )
        prepare_run(self.args, {})

    def tearDown(self):
        self.temporary.cleanup()

    def run_collection(self, node=None):
        collect(node or FakeNode(), self.args, FakeOriginal, fake_scene)

    def test_exact_counts_one_scene_application_and_disjoint_splits(self):
        node = FakeNode()
        self.run_collection(node)
        self.assertEqual(node.scenes, [1000, 1001, 1002])
        for scene_id in range(3):
            shard = load_npz(self.args.output / f"scene_{scene_id:04d}.npz")
            validate_scene(shard, scene_id, 1000 + scene_id, 4, 1)
        output = self.root / "splits"
        prepare(self.args.output, output, val_scenes=1, test_scenes=1)
        ids = []
        for name in ("train", "val", "test"):
            data = load_npz(output / f"{name}_dataset.npz")
            self.assertEqual(data["trajectory"].shape, (4, 32, 6))
            ids.extend(np.unique(data["scene_id"]).tolist())
        self.assertEqual(sorted(ids), [0, 1, 2])

    def test_interruption_resume_keeps_progress_and_skips_complete_scenes(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_collection(FakeNode(fail_after=5))
        partial = load_npz(self.args.output / "scene_0000.partial.npz")
        self.assertEqual(len(partial["start"]), 2)
        self.args.resume = True
        prepare_run(self.args, {})
        self.run_collection()
        final = load_npz(self.args.output / "scene_0000.npz")
        np.testing.assert_array_equal(final["trajectory"][:2], partial["trajectory"])
        node = FakeNode()
        self.run_collection(node)
        self.assertEqual(node.scenes, [])
        self.assertEqual(node.calls, 0)

    def test_attempt_limit_does_not_mark_incomplete_scene_complete(self):
        self.args.max_attempts_per_environment = 2
        with self.assertRaisesRegex(RuntimeError, "NOT counted as complete"):
            self.run_collection()
        self.assertFalse((self.args.output / "scene_0000.npz").exists())
        self.assertTrue((self.args.output / "scene_0000.partial.npz").exists())
        with self.assertRaisesRegex(ValueError, "Missing complete shard"):
            prepare(self.args.output, self.root / "splits", check_only=True)

    def test_resume_rejects_changed_settings(self):
        self.args.resume = True
        self.args.seed += 1
        with self.assertRaisesRegex(ValueError, "settings differ"):
            prepare_run(self.args, {})

    def test_repeated_layout_is_rejected(self):
        self.run_collection()
        first = load_npz(self.args.output / "scene_0000.npz")
        path = self.args.output / "scene_0001.npz"
        second = load_npz(path)
        second["obstacles"] = first["obstacles"]
        atomic_npz(path, second)
        with self.assertRaisesRegex(ValueError, "Repeated environment"):
            prepare(self.args.output, self.root / "splits", check_only=True)

    def mixed_args(self):
        self.args.output = self.root / 'mixed'
        self.args.include_straight = True
        prepare_run(self.args, {})

    def test_mixed_accepts_safe_direct_paths_without_planner_and_keeps_labels(self):
        self.mixed_args()

        class DirectNode(FakeNode):
            def straight_path_valid(self, start, goal):
                return True

            def plan(self, start, goal):
                raise AssertionError('Safe direct paths must not call planner')

        self.run_collection(DirectNode())
        output = self.root / 'mixed_splits'
        prepare(self.args.output, output, val_scenes=1, test_scenes=1)
        for name in ('train', 'val', 'test'):
            data = load_npz(output / f'{name}_dataset.npz')
            self.assertTrue(data['straight_valid'].all())
            for s, g, path in zip(data['start'], data['goal'], data['trajectory']):
                np.testing.assert_allclose(path, np.linspace(s, g, 32), atol=1e-6)

    def test_mixed_resume_retains_both_labels(self):
        self.mixed_args()

        class MixedNode(FakeNode):
            def straight_path_valid(self, start, goal):
                return bool(start[0] > 0)

        with self.assertRaises(KeyboardInterrupt):
            self.run_collection(MixedNode(fail_after=5))
        partial = load_npz(self.args.output / 'scene_0000.partial.npz')
        self.args.resume = True
        prepare_run(self.args, {})
        self.run_collection(MixedNode())
        final = load_npz(self.args.output / 'scene_0000.npz')
        np.testing.assert_array_equal(final['straight_valid'][:2], partial['straight_valid'])
        for sid in range(3):
            data = load_npz(self.args.output / f'scene_{sid:04d}.npz')
            np.testing.assert_array_equal(data['straight_valid'], data['start'][:, 0] > 0)
        self.args.include_straight = False
        with self.assertRaisesRegex(ValueError, 'settings differ'):
            prepare_run(self.args, {})

    def test_direct_paths_still_require_path_validation(self):
        self.mixed_args()
        self.args.max_attempts_per_environment = 2

        class InvalidNode(FakeNode):
            def straight_path_valid(self, start, goal):
                return True

            def path_valid(self, path):
                return False

        with self.assertRaisesRegex(RuntimeError, 'NOT counted as complete'):
            self.run_collection(InvalidNode())
        partial = load_npz(self.args.output / 'scene_0000.partial.npz')
        self.assertEqual(len(partial['start']), 0)
        self.assertEqual(partial['straight_valid'].shape, (0,))


if __name__ == "__main__":
    unittest.main()
