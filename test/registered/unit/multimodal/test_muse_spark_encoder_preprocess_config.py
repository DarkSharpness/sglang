"""Muse Spark EPD preprocessing must not reread processor_config.json per request.

The encoder-only hook runs for every media batch; a stalled network model
filesystem must not block it once the server has started.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.nn as nn
from PIL import Image

from sglang.srt.models.muse_spark_omni import MuseSparkForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import muse_spark_omni as processor_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _encoder_model():
    model = MuseSparkForConditionalGeneration.__new__(
        MuseSparkForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.encoder_only = True
    model.model = SimpleNamespace(
        vision_tower=SimpleNamespace(
            config=SimpleNamespace(patch_size=14, patch_temporal=2, merge_size=2)
        ),
        audio_tower=SimpleNamespace(patch_size=960),
    )
    return model


class TestMuseSparkEncoderPreprocessConfig(CustomTestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.dir, "processor_config.json")
        with open(self.config_path, "w") as f:
            json.dump({"video_processor": {"num_frames": 7, "fps": 1.5}}, f)
        patches = [
            patch.object(
                processor_mod,
                "get_model",
                return_value=SimpleNamespace(model_path=self.dir, revision=None),
            ),
            patch.object(
                processor_mod,
                "get_mm",
                return_value=SimpleNamespace(image_processor_backend="pil"),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_hook_reuses_config_loaded_at_init(self):
        model = _encoder_model()
        # Mirrors the encoder_only branch of __init__.
        model._encoder_preprocess_config = model._make_encoder_preprocess_config()
        self.assertEqual(model._encoder_preprocess_config.num_frames_per_video, 7)
        self.assertEqual(model._encoder_preprocess_config.sampling_fps, 1.5)

        # Simulate unavailable model storage after startup.
        os.remove(self.config_path)
        image = Image.new("RGB", (56, 56), (10, 20, 30))
        with patch.object(
            processor_mod,
            "cached_file",
            side_effect=AssertionError("processor_config.json reread"),
        ):
            for _ in range(3):
                out = model.preprocess_mm_for_encoder([image], Modality.IMAGE, None)
                self.assertIsNotNone(out)
        self.assertEqual(model._encoder_preprocess_config.num_frames_per_video, 7)

    def test_hook_loads_once_when_not_warmed(self):
        model = _encoder_model()
        image = Image.new("RGB", (56, 56), (10, 20, 30))
        real = processor_mod.cached_file
        with patch.object(processor_mod, "cached_file", side_effect=real) as spy:
            for _ in range(3):
                model.preprocess_mm_for_encoder([image], Modality.IMAGE, None)
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(model._encoder_preprocess_config.num_frames_per_video, 7)


if __name__ == "__main__":
    unittest.main()
