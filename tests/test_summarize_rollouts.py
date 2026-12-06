import importlib.util
import pathlib
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / 'scripts/eval/summarize_rollouts.py'
spec = importlib.util.spec_from_file_location('summarize_rollouts', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class TestSummary(unittest.TestCase):
    def test_two_policies(self):
        rows = mod.summarize([
            {'policy': 'act', 'split': 'id', 'success': True, 'started': True,
             'grasped': True, 'placed': True, 'completion_time_s': 10.0,
             'inference_ms': [10, 20]},
            {'policy': 'act', 'split': 'id', 'success': False, 'started': False,
             'grasped': False, 'placed': False, 'inference_ms': [30]},
            {'policy': 'smolvla', 'split': 'ood', 'success': False},
        ])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['success_rate_pct'], 50.0)
        self.assertEqual(rows[0]['startup_fail_pct'], 50.0)
        self.assertEqual(rows[0]['avg_success_time_s'], 10)
        self.assertEqual(rows[1]['startup_fail_pct'], None)

    def test_grasp_failure_denominator(self):
        cases = [
            dict(policy='act', success=False, grasp_attempted=False, grasped=False),
            dict(policy='act', success=False, grasp_attempted=True, grasped=False),
            dict(policy='act', success=True, grasp_attempted=True, grasped=True),
        ]
        row = mod.summarize(cases)[0]
        self.assertEqual(row['grasp_attempts'], 2)
        self.assertEqual(row['grasp_fail_pct_per_attempt'], 50.)
        self.assertEqual(row['grasp_fail_pct_all'], 66.67)

    def test_reject_invalid_records(self):
        for event in [[], {'policy': [], 'success': True},
                      {'policy': '', 'success': True},
                      {'policy': 'act', 'success': 1},
                      {'policy': 'act', 'success': True, 'inference_ms': [float('nan')]},
                      {'policy': 'act', 'success': True, 'inference_ms': [-1]},
                      {'policy': 'act', 'success': True, 'completion_time_s': True},
                      {'policy': 'act', 'success': True, 'started': 'false'}]:
            with self.subTest(event=event), self.assertRaises(ValueError):
                mod.summarize([event])

    def test_reject_duplicate_and_mixed_checkpoint(self):
        first = dict(policy='act', split='id', success=True, episode=0, seed=42,
                     checkpoint='model', checkpoint_sha256='a', checkpoint_config_sha256='c')
        with self.assertRaisesRegex(ValueError, 'duplicate episode'):
            mod.summarize([first, dict(first)])
        with self.assertRaisesRegex(ValueError, 'mixed checkpoint'):
            mod.summarize([first, dict(first, episode=1, seed=43, checkpoint_sha256='b')])
        with self.assertRaisesRegex(ValueError, 'mixed checkpoint'):
            mod.summarize([first, dict(first, split='ood', checkpoint_config_sha256='d')])
        self.assertEqual(mod.summarize([first, dict(first, episode=1, seed=43,
                                                    checkpoint='copied-model')])[0]['episodes'], 2)

    def test_strict_protocol(self):
        rows = [dict(policy='act', split='id', success=i < 89, episode=i,
                     seed=42+i, evaluation_seed=42, checkpoint_sha256='a',
                     checkpoint_config_sha256='c') for i in range(100)]
        self.assertEqual(mod.summarize(rows, strict=True)[0]['success_rate_pct'], 89.)
        with self.assertRaisesRegex(ValueError, '100 scored'):
            mod.summarize(rows[:-1], strict=True)
        with self.assertRaises(ValueError):
            mod.summarize([dict(row, evaluation_seed=43) for row in rows], strict=True)

    def test_wilson(self):
        lo, hi = mod.wilson_interval(0, 20)
        self.assertLess(lo, hi)
        self.assertEqual(lo, 0.0)


if __name__ == '__main__':
    unittest.main()
