import json
from pathlib import Path
import tempfile
import unittest

from scripts.train.smolvla_two_camera import two_camera_training_command, two_camera_config, CAMERA3


class TwoCameraTraining(unittest.TestCase):
    def test_stage_config_and_preserve_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            config = {"type": "smolvla", "empty_cameras": 0, "input_features": {
                "observation.state": {"type": "STATE", "shape": [6]},
                **{f"observation.images.camera{i}": {"type": "VISUAL", "shape": [3, 480, 640]}
                   for i in range(1, 4)},
            }}
            (source / "config.json").write_text(json.dumps(config))
            (source / "model.safetensors").write_bytes(b"weights")
            cmd = ["lerobot-train", f"--policy.path={source}", "--steps=10000"]
            with two_camera_training_command(cmd) as staged:
                target = Path(staged[1].split("=", 1)[1])
                self.assertNotIn(CAMERA3, json.loads((target / "config.json").read_text())["input_features"])
                self.assertEqual((target / "model.safetensors").resolve(), (source / "model.safetensors").resolve())
                self.assertEqual(staged[2], "--steps=10000")
            self.assertFalse(target.exists())
            self.assertEqual(json.loads((source / "config.json").read_text()), config)

    def test_other_model_unchanged(self):
        config = {"type": "act", "input_features": {CAMERA3: {"type": "VISUAL"}}}
        self.assertEqual(two_camera_config(config), config)
