"""Guard the new-task boundary across collection, training and evaluation."""
import ast
import os
import subprocess
import sys
from pathlib import Path
import unittest
import yaml
from scripts.eval.eval_mujoco import parse_args

ROOT = Path(__file__).resolve().parents[1]


class RedCubeDefaults(unittest.TestCase):
    def test_collection_and_deploy_share_new_dataset(self):
        for name in ('collect_data', 'collect_batch', 'collect_manual', 'deploy_act'):
            cfg = yaml.safe_load((ROOT / f'configs/{name}.yaml').read_text())
            self.assertEqual(cfg.get('root', cfg.get('dataset_root')), './data/red_cube_blue_box')
            self.assertEqual(cfg.get('repo_name', cfg.get('dataset_repo_id')), 'local/so101_red_cube_blue_box')
            self.assertEqual(cfg['pick_body_name'], 'body_obj_block_1')
            self.assertEqual(cfg.get('task_name', cfg.get('task')), 'Pick up the red cube and place it in the blue box.')
        self.assertEqual(cfg['checkpoint'], './outputs/train/act/checkpoints/last/pretrained_model')
        self.assertEqual(cfg['camera_profile'], 'front_wrist')

    def test_python_defaults_do_not_use_legacy_data(self):
        for name in ('collect/manual_collect_data.py', 'collect/batch_collect_data.py',
                     'deploy/deploy_act.py'):
            tree = ast.parse((ROOT / 'scripts' / name).read_text())
            values = {node.value for node in ast.walk(tree)
                      if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            self.assertFalse(values & {'demo_data_so101', 'so101_pnp', 'act_y', 'BrianMIR1/EE5108_batch_sim'})
            self.assertIn('red_cube_blue_box', values)
            self.assertIn('local/so101_red_cube_blue_box', values)

    def test_act_entrypoints_share_default_dataset_and_checkpoint(self):
        env = dict(os.environ)
        for key in ("DATASET_ROOT", "DATASET_REPO_ID", "OUTPUT_DIR", "TRAIN_STEPS", "BATCH_SIZE", "TRAIN_SEED"):
            env.pop(key, None)
        wrapper = subprocess.check_output([sys.executable, str(ROOT / 'scripts/train/train_act.py'), '--dry-run'], env=env, text=True)
        shell = subprocess.check_output(['bash', str(ROOT / 'scripts/train/train_act.sh'), '--dry-run'], env=env, text=True)
        self.assertEqual(wrapper, shell)
        self.assertIn('local/so101_red_cube_blue_box', wrapper)
        self.assertIn('data/red_cube_blue_box', wrapper)
        self.assertIn('outputs/train/act', wrapper)
        self.assertIn('--steps=30000', wrapper)

    def test_unified_evaluation_targets_red_cube(self):
        cfg = parse_args(['--policy', 'act', '--checkpoint', '/tmp/missing-model',
                          '--dataset-root', '/tmp/missing-data', '--dry-run'])
        self.assertEqual(cfg.pick_body_name, 'body_obj_block_1')
        self.assertEqual(cfg.task, 'Pick up the red cube and place it in the blue box.')
        self.assertEqual(cfg.spawn_min_dist, 0.04)
        self.assertEqual(cfg.spawn_x_max, 0.27)
