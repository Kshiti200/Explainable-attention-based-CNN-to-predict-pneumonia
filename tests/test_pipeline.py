"""Small, offline checks. Fixtures are generated and discarded locally."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from pneumonia.attention_model import build_model
from pneumonia.dataset_loader import CLASSES, classify, load_split
from pneumonia.gradcam import grad_cam
from pneumonia.preprocessing import apply_clahe, preprocess_image
from test_model_confusion_matrix import evaluate


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rgb = np.random.default_rng(42).integers(0, 256, (64, 80, 3), dtype=np.uint8)
        for label in CLASSES:
            (self.root / label).mkdir()
            Image.fromarray(self.rgb).save(self.root / label / "example.png")

    def test_float_pixels_are_not_rescaled_twice(self):
        np.testing.assert_array_equal(apply_clahe(self.rgb), apply_clahe(self.rgb.astype("float32")))

    def test_directory_and_single_image_agree(self):
        split = load_split(self.root, 1)
        self.assertEqual(split.class_indices, {"NORMAL": 0, "PNEUMONIA": 1})
        self.assertFalse(split.shuffle)
        actual = split[0][0]
        np.testing.assert_array_equal(actual, preprocess_image(split.filepaths[0]))
        np.testing.assert_array_equal(actual, split[0][0])
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(0 <= actual.min() < actual.max() <= 1)

    def test_training_only_augmentation(self):
        train = load_split(self.root, training=True)
        val = load_split(self.root)
        self.assertTrue(train.shuffle and train.image_data_generator.horizontal_flip)
        self.assertFalse(val.image_data_generator.horizontal_flip)
        self.assertEqual(val.image_data_generator.rotation_range, 0)
        self.assertEqual(val.image_data_generator.zoom_range, [1, 1])

    def test_bad_inputs(self):
        with self.assertRaises(FileNotFoundError):
            preprocess_image(self.root / "missing.png")
        (self.root / "OTHER").mkdir()
        with self.assertRaises(ValueError):
            load_split(self.root)
        with self.assertRaises(ValueError):
            classify(np.nan)

    def test_metrics_and_threshold(self):
        result = evaluate([0, 0, 0, 1, 1], [.2, .5, .9, .8, .7])
        self.assertEqual(result["confusion_matrix"], [[2, 1], [0, 2]])
        self.assertAlmostEqual(result["report"]["accuracy"], .8)
        positive = result["report"]["PNEUMONIA"]
        self.assertAlmostEqual(positive["precision"], 2 / 3)
        self.assertAlmostEqual(positive["recall"], 1.)
        self.assertAlmostEqual(positive["f1-score"], .8)

    def test_model_shape_and_zero_heatmap(self):
        model = build_model()
        self.assertEqual(model.output_shape, (None, 1))
        heatmap = grad_cam(model, np.zeros((1, 224, 224, 3), dtype=np.float32))
        self.assertEqual(heatmap.shape, (52, 52))
        self.assertTrue(np.all(heatmap == 0))
