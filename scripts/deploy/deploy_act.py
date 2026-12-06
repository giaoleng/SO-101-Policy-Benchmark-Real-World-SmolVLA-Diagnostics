#!/usr/bin/env python
"""ACT 部署入口：统一使用 LeRobot 闭环评测器。"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import math
import yaml

# 获取项目根目录（scripts/的父目录）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.eval_mujoco import ACTION_SEMANTICS, main as evaluate


@dataclass
class DeployConfig:
    checkpoint: str = str(PROJECT_ROOT / "outputs" / "train" / "act" / "checkpoints" / "last" / "pretrained_model")
    dataset_root: str = str(PROJECT_ROOT / "data" / "red_cube_blue_box")
    dataset_repo_id: str = "local/so101_red_cube_blue_box"
    xml_path: str = str(PROJECT_ROOT / "asset" / "scene_so101_y.xml")
    pick_body_name: str = "body_obj_block_1"
    place_body_name: str = "body_obj_bin"
    task: str = "Pick up the red cube and place it in the blue box."
    hz: int = 20
    seed: int = 42
    device: str = "auto"
    image_size: int = 256
    spawn_x_min: float = 0.21
    spawn_x_max: float = 0.27
    spawn_y_min: float = 0.04
    spawn_y_max: float = 0.16
    spawn_z_min: float = 0.815
    spawn_z_max: float = 0.815
    spawn_min_dist: float = 0.04
    spawn_xy_margin: float = 0.0
    spawn_fallback_min_dist: float = 0.1
    camera_profile: str = 'front_wrist'
    num_trials: int = 100
    trial_timeout_s: float = 60.0
    timeout_clock: str = "sim"
    rollout_jsonl: str | None = None
    eval_split: str = "id"


def parse_args() -> argparse.Namespace:
    bootstrap_parser = argparse.ArgumentParser(add_help=False)
    bootstrap_parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "deploy_act.yaml"),
        help="Path to YAML config file.",
    )
    bootstrap_args, _ = bootstrap_parser.parse_known_args()

    default_cfg = DeployConfig()
    merged_defaults = default_cfg.__dict__.copy()
    if os.path.exists(bootstrap_args.config):
        with open(bootstrap_args.config, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f) or {}
        unknown_keys = [k for k in yaml_cfg.keys() if k not in merged_defaults]
        if unknown_keys:
            raise ValueError(f"Unknown keys in config file {bootstrap_args.config}: {unknown_keys}")
        merged_defaults.update(yaml_cfg)
        print(f"[deploy_act] Loaded config: {bootstrap_args.config}")
    else:
        print(f"[deploy_act] Config not found: {bootstrap_args.config}. Using built-in defaults.")

    p = argparse.ArgumentParser(description="Deploy a trained ACT policy in MuJoCo.")
    p.add_argument("--config", default=bootstrap_args.config, help="Path to YAML config file.")
    p.add_argument(
        "--checkpoint",
        default=merged_defaults["checkpoint"],
        help="Path to the LeRobot pretrained_model directory.",
    )
    p.add_argument(
        "--dataset-root",
        default=merged_defaults["dataset_root"],
        help="Local dataset root used to load dataset stats/features for normalization.",
    )
    p.add_argument("--dataset-repo-id", default=merged_defaults["dataset_repo_id"], help="LeRobot dataset repo id used for metadata.")
    p.add_argument(
        "--xml-path",
        default=merged_defaults["xml_path"],
        help="MuJoCo scene XML path.",
    )
    p.add_argument("--pick-body-name", default=merged_defaults["pick_body_name"])
    p.add_argument("--place-body-name", default=merged_defaults["place_body_name"])
    p.add_argument("--task", default=merged_defaults["task"])
    p.add_argument("--hz", type=int, default=merged_defaults["hz"], help="Control loop rate in Hz.")
    p.add_argument("--seed", type=int, default=merged_defaults["seed"])
    p.add_argument("--image-size", type=int, default=merged_defaults["image_size"])
    p.add_argument("--spawn-x-min", type=float, default=merged_defaults["spawn_x_min"])
    p.add_argument("--spawn-x-max", type=float, default=merged_defaults["spawn_x_max"])
    p.add_argument("--spawn-y-min", type=float, default=merged_defaults["spawn_y_min"])
    p.add_argument("--spawn-y-max", type=float, default=merged_defaults["spawn_y_max"])
    p.add_argument("--spawn-z-min", type=float, default=merged_defaults["spawn_z_min"])
    p.add_argument("--spawn-z-max", type=float, default=merged_defaults["spawn_z_max"])
    p.add_argument("--spawn-min-dist", type=float, default=merged_defaults["spawn_min_dist"])
    p.add_argument("--spawn-xy-margin", type=float, default=merged_defaults["spawn_xy_margin"])
    p.add_argument("--spawn-fallback-min-dist", type=float, default=merged_defaults["spawn_fallback_min_dist"])
    p.add_argument("--camera-profile", choices=("legacy_top_side", "front_wrist"), default=merged_defaults["camera_profile"])
    p.add_argument(
        "--num-trials",
        type=int,
        default=merged_defaults["num_trials"],
        help="Number of scored evaluation trials (positive integer).",
    )
    p.add_argument(
        "--trial-timeout-s",
        type=float,
        default=merged_defaults["trial_timeout_s"],
        help="Maximum seconds per trial before it is counted as a timeout/failure.",
    )
    p.add_argument(
        "--device",
        default=merged_defaults["device"],
        choices=["auto", "cpu", "cuda"],
        help="Device to run policy on.",
    )
    p.add_argument("--timeout-clock", choices=["wall", "sim"], default=merged_defaults["timeout_clock"])
    p.add_argument("--rollout-jsonl", default=merged_defaults["rollout_jsonl"], help="新建逐Episode JSONL；拒绝覆盖已有文件")
    p.add_argument("--eval-split", default=merged_defaults["eval_split"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--processors", choices=("saved", "dataset"), default="saved")
    args = p.parse_args()
    if args.hz <= 0 or args.num_trials <= 0 or not math.isfinite(args.trial_timeout_s) or args.trial_timeout_s <= 0:
        p.error("hz/timeout必须为正，num-trials必须为正")
    return args


def main():
    args = parse_args()
    flags = {
        "policy": "act", "checkpoint": args.checkpoint, "dataset-root": args.dataset_root,
        "xml-path": args.xml_path, "pick-body-name": args.pick_body_name,
        "place-body-name": args.place_body_name, "task": args.task, "hz": args.hz,
        "seed": args.seed, "device": args.device, "num-trials": args.num_trials,
        "timeout-s": args.trial_timeout_s, "timeout-clock": args.timeout_clock,
        "split": args.eval_split, "camera-profile": args.camera_profile,
        "processors": args.processors, "action-semantics": ACTION_SEMANTICS,
    }
    for key in ("spawn_x_min", "spawn_x_max", "spawn_y_min", "spawn_y_max",
                "spawn_z_min", "spawn_z_max", "spawn_min_dist",
                "spawn_xy_margin", "spawn_fallback_min_dist"):
        flags[key.replace("_", "-")] = getattr(args, key)
    if args.rollout_jsonl:
        flags["output"] = args.rollout_jsonl
    argv = [part for key, value in flags.items() for part in ("--" + key, str(value))]
    if args.dry_run:
        argv.append("--dry-run")
    evaluate(argv)


if __name__ == "__main__":
    main()
