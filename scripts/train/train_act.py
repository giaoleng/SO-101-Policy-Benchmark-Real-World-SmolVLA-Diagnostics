#!/usr/bin/env python3
"""ACT 训练入口：与 train_act.sh 共用同一 LeRobot 训练配置。"""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    raise SystemExit(subprocess.call(["bash", str(Path(__file__).with_name("train_act.sh")), *sys.argv[1:]]))
