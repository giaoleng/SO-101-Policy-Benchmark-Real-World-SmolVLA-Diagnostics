#!/usr/bin/env python3
"""Use only the two project cameras without changing original pretrained files."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile

CAMERA3 = "observation.images.camera3"
CAMERAS = {"observation.images.camera1", "observation.images.camera2"}


def two_camera_config(config):
    """Remove only the unused official third visual input; preserve other features."""
    cfg = copy.deepcopy(config)
    if cfg.get("type") != "smolvla":
        return cfg
    features = cfg.get("input_features", {})
    if CAMERA3 in features:
        if features[CAMERA3].get("type") != "VISUAL" or not all(
            features.get(key, {}).get("type") == "VISUAL" for key in CAMERAS
        ):
            raise ValueError("Cannot remove camera3 from an unexpected SmolVLA schema")
        del features[CAMERA3]
    cfg["empty_cameras"] = 0
    return cfg


def apply_camera_config(model_config, effective):
    """Apply the validated schema to the actual loaded policy config."""
    if effective.get("type") == "smolvla":
        model_config.input_features = {
            key: value for key, value in model_config.input_features.items()
            if key in effective["input_features"]
        }
        model_config.empty_cameras = effective["empty_cameras"]


@contextmanager
def two_camera_training_command(command):
    """Stage config only; link all original weights/processors, then clean up."""
    command = list(command)
    indices = [i for i, arg in enumerate(command) if arg.startswith("--policy.path=")]
    if len(indices) != 1:
        raise ValueError("Expected exactly one local --policy.path")
    index = indices[0]
    source = Path(command[index].split("=", 1)[1]).expanduser().resolve()
    config_path = source / "config.json"
    original = json.loads(config_path.read_text(encoding="utf-8"))
    if original.get("type") != "smolvla":
        raise ValueError("Expected SmolVLA checkpoint")
    effective = two_camera_config(original)
    if effective == original:
        yield command
        return
    with tempfile.TemporaryDirectory(prefix="so101-smolvla-two-camera-") as directory:
        target = Path(directory)
        for child in source.iterdir():
            if child.name != "config.json":
                (target / child.name).symlink_to(child.resolve(), target_is_directory=child.is_dir())
        (target / "config.json").write_text(json.dumps(effective, indent=2), encoding="utf-8")
        command[index] = "--policy.path=" + str(target)
        yield command


def main():
    with two_camera_training_command(sys.argv[1:]) as command:
        return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
