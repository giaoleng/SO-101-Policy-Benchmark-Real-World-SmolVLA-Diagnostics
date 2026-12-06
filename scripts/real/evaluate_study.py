#!/usr/bin/env python3
"""Score one registered SO-101 evaluation cell using the guarded real runner.

Each trial requires manual scene setup and operator scoring. Evaluation runs by
default; use --dry-run to inspect the plan without accessing hardware.
"""
from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.real.deploy_policy import metadata
from scripts.real.evaluate_policy import read_outcome
from scripts.real.runtime import RealPolicyRunner, local_path, PolicyActionError
from scripts.real.study_protocol import (
    EVAL_CELLS, MODEL_CONDITIONS, TRAINING_SEEDS, SCORED_EPISODES,
    TOTAL_SCORED_EPISODES, WARMUP_EPISODES, RECOVERY_TESTS_PER_MODEL,
    evaluation_plan, recovery_plan,
)
from scripts.eval.act_rollout import JsonlRecorder


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/real/so101.yaml')
    p.add_argument('--condition', choices=MODEL_CONDITIONS, required=True,
                   help='baseline uses original demonstrations; improved uses the merged four-condition dataset')
    p.add_argument('--cell', choices=(*EVAL_CELLS, 'recovery'), required=True,
                   help='recovery is a separate ten-trial controlled-drop protocol')
    p.add_argument('--seed', type=int, choices=TRAINING_SEEDS, required=True,
                   help='Seed of the trained checkpoint (not an inference RNG seed)')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--training-manifest', type=Path, required=True, help='Matching study_manifest.json from training run')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--start-scored-episode', type=int, default=1, help='Resume at an unscored episode in a new JSONL; retain prior logs')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--execute', dest='execute', action='store_true', help='Run real evaluation (default)')
    mode.add_argument('--dry-run', dest='execute', action='store_false', help='Print evaluation plan only')
    p.set_defaults(execute=True)
    return p


def _prepare_runner_config(args):
    from scripts.real.runtime import load_config
    cfg = load_config(args.config)
    if cfg['policy']['type'] != 'smolvla' or cfg['conditioning']['mode'] != 'language':
        raise ValueError('Study evaluation requires SmolVLA with language conditioning')
    cfg['policy']['checkpoint'] = str(local_path(args.checkpoint))
    return cfg


def map_cameras_to_policy_features(cameras, rename):
    """Map local front/wrist camera handles to the feature keys used at training."""
    uses_overhead_dataset_key = 'observation.images.overhead' in rename
    aliases = {'front': 'overhead'} if uses_overhead_dataset_key else {}
    mapped = {}
    for camera_name, settings in cameras.items():
        source_name = aliases.get(camera_name, camera_name)
        raw_feature = 'observation.images.' + source_name
        new_feature = rename.get(raw_feature, raw_feature)
        if not isinstance(new_feature, str) or not new_feature.startswith('observation.images.'):
            raise ValueError(f'Invalid renamed camera feature: {new_feature}')
        target_name = new_feature.removeprefix('observation.images.')
        if not target_name or target_name in mapped:
            raise ValueError('Camera rename_map would create an empty or duplicate camera key')
        mapped[target_name] = settings
    return mapped


def classify_stopped_trial(*, is_recovery, warmup, exc=None, input_fn=None):
    """机械臂停止后归因；只计入已确认有效的恢复回合。"""
    input_fn = input if input_fn is None else input_fn
    if warmup or isinstance(exc, KeyboardInterrupt):
        return {'completed': False, 'success': False, 'error_attribution': 'unresolved'}
    try:
        if isinstance(exc, PolicyActionError):
            attribution = 'policy'
        else:
            answer = input_fn('安全停止。依据日志确认归因：policy / external / unresolved： ').strip().lower()
            attribution = answer if answer in ('policy', 'external') else 'unresolved'
        result = {'completed': attribution == 'policy', 'success': False, 'error_attribution': attribution}
        if attribution == 'policy' and is_recovery:
            if input_fn('是否已发生符合协议的有效可控掉落？输入 yes 确认： ').strip().lower() != 'yes':
                result['completed'] = False
            else:
                # 保留真实阶段标注，不因异常默认全部为 false。
                while True:
                    outcome = read_outcome(input_fn=input_fn, require_recovery=True)
                    if not outcome['success']:
                        result.update(outcome)
                        break
                    print('归因于策略的安全停止不能登记为成功；请重新核对标签。')
        return result
    except (EOFError, KeyboardInterrupt):
        return {'completed': False, 'success': False, 'error_attribution': 'unresolved'}


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    cfg = _prepare_runner_config(args)
    is_recovery = args.cell == 'recovery'
    cells = recovery_plan(args.condition) if is_recovery else evaluation_plan(args.cell)
    expected_scored = RECOVERY_TESTS_PER_MODEL if is_recovery else SCORED_EPISODES[args.cell]
    total_scored = RECOVERY_TESTS_PER_MODEL if is_recovery else TOTAL_SCORED_EPISODES
    if not 1 <= args.start_scored_episode <= expected_scored:
        p.error('Invalid start-scored-episode')
    cells = [item for item in cells if item['warmup'] or item['scored_episode'] >= args.start_scored_episode]
    warmup_count = 0 if is_recovery else WARMUP_EPISODES
    summary = {'condition': args.condition, 'eval_cell': args.cell,
               'protocol': 'controlled_drop_recovery' if is_recovery else 'formal_id_ood',
               'independent_of_formal_id_ood': is_recovery,
               'seed': args.seed, 'checkpoint': cfg['policy']['checkpoint'],
               'training_manifest': str(local_path(args.training_manifest)),
               'scored_episodes': expected_scored,
               'total_scored_episodes_per_model': total_scored,
               'warmup_episodes': warmup_count,
               'output': str(local_path(args.output)), 'will_execute': args.execute}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.execute:
        return
    manifest = json.loads(local_path(args.training_manifest).read_text(encoding='utf-8'))
    if (manifest.get('condition') != args.condition or manifest.get('seed') != args.seed or
            manifest.get('steps') != 10000 or manifest.get('batch_size') != 32):
        p.error('Training manifest condition/seed/budget does not match this evaluation')
    # Align camera feature names with the rename map saved by the training run.
    rename = manifest.get('rename_map', {})
    if not isinstance(rename, dict):
        p.error('Malformed training rename_map')
    try:
        cfg['robot']['cameras'] = map_cameras_to_policy_features(cfg['robot']['cameras'], rename)
    except ValueError as exc:
        p.error(str(exc))
    cfg['policy']['dataset_root'] = str(Path(manifest['dataset_root']))
    model_cfg = json.loads((Path(cfg['policy']['checkpoint']) / 'config.json').read_text(encoding='utf-8'))
    expected_inference = {'chunk_size': 50, 'n_action_steps': 50, 'num_steps': 10}
    if any(model_cfg.get(key) != value for key, value in expected_inference.items()):
        p.error('Checkpoint inference configuration differs from the registered SmolVLA recipe')
    weights = Path(cfg['policy']['checkpoint']) / 'model.safetensors'
    with weights.open('rb') as fh:
        digest = hashlib.file_digest(fh, 'sha256').hexdigest()
    if digest != manifest.get('model_sha256'):
        p.error('Checkpoint weights do not match the training manifest')
    if Path(local_path(args.output)).exists():
        p.error('Output JSONL already exists; refuse to overwrite')
    recorder = JsonlRecorder(local_path(args.output), {
        **metadata(cfg), 'training_manifest': str(local_path(args.training_manifest)),
        'model_condition': args.condition, 'training_seed': args.seed,
        'checkpoint_sha256': digest, **expected_inference,
    })
    try:
        runner = RealPolicyRunner(cfg)
        for item in cells:
            label = ('warmup (not scored)' if item['warmup']
                     else f"scored {item['scored_episode']}/{expected_scored}")
            if is_recovery:
                prompt = (f"[{args.condition}/seed{args.seed} recovery] trial {item['episode']}/10\n"
                          "按既定可控掉落流程准备场景，确认目标可见、可达且机械臂处于安全起始姿态；"
                          "执行后不进行人工接管。按 Enter 运行： ")
            else:
                prompt = (f"[{args.condition}/seed{args.seed} {args.cell}] episode {item['episode']} {label}\n"
                          f"Position={item['position_id']}, color={item['cube_color']}, lighting={item['lighting']}, "
                          f"distractors={item['distractors']}. Confirm physical scene + safe home; Enter to run: ")
            input(prompt)
            common = {'train_condition': args.condition, 'eval_cell': args.cell,
                      'seed': args.seed, 'episode': item['episode'],
                      'position_id': item['position_id'], 'cube_color': item['cube_color'],
                      'lighting': item['lighting'], 'distractors': item['distractors'],
                      'is_warmup': item['warmup']}
            try:
                motion = runner.run_episode('cube')
                if motion['reason'] == 'stop_file':
                    score = classify_stopped_trial(is_recovery=is_recovery, warmup=item['warmup'])
                    recorder({**common, **motion, **score, 'reason': 'policy_failure' if score['completed'] else 'stop_file'})
                    break
                if item['warmup']:
                    recorder({**common, **motion, 'completed': False})
                    print('Warmup recorded without success label; excluded from scored results.')
                    continue
                outcome = read_outcome(require_recovery=is_recovery)
                recorder({**common, **motion, **outcome, 'completed': True})
            except BaseException as exc:
                score = classify_stopped_trial(is_recovery=is_recovery, warmup=item['warmup'], exc=exc)
                recorder({**common, **score,
                          'reason': 'policy_failure' if score['completed'] else ('interrupted' if isinstance(exc, KeyboardInterrupt) else 'error'),
                          'error_type': type(exc).__name__})
                raise
    finally:
        recorder.close()


if __name__ == '__main__':
    main()
