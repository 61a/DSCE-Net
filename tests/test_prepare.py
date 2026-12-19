"""Checks for the optional ORAD-3D adapter. No models or dataset files required."""
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

import numpy as np

from dsce.sensors import labels, visual, visual_batch


class TestPrepare(unittest.TestCase):
    def test_mask_channels(self):
        mask = np.zeros((720, 1280), dtype=np.uint8)
        mask[:4, :8], mask[4:6, :8] = 255, 128
        color = np.repeat(mask[:, :, None], 3, axis=2)
        y, w = labels(color)
        np.testing.assert_array_equal((y, w), labels(mask))
        self.assertEqual((y[6, 0], w[6, 0], w[:6].sum()), (0.5, 0.75, 0))
        color[0, 0, 2] = 0
        with self.assertRaises(ValueError):
            labels(color)

    @unittest.skipUnless(find_spec("cv2"), "OpenCV is optional")
    def test_batch_matches_single_rgb(self):
        # Sample each patch without loading the pretrained encoder.
        encoder = Mock()
        encoder.get_intermediate_layers.side_effect = (
            lambda x, **kwargs: (x[:, :, ::16, ::16].repeat(1, 128, 1, 1),)
        )
        images = np.zeros((2, 720, 1280, 3), dtype=np.uint8)
        images[0, :2, :, 2] = 255
        images[1, :, :, 0] = 255
        batch = visual_batch(images, encoder, bgr=True)
        self.assertEqual(batch.shape, (2, 384, 24, 40))
        self.assertEqual(batch.dtype, np.float16)
        self.assertEqual(encoder.get_intermediate_layers.call_count, 1)
        x = encoder.get_intermediate_layers.call_args.args[0]
        self.assertEqual(tuple(x.shape), (2, 3, 384, 640))
        self.assertTrue((x[0, 0, :25] > 0).all())
        self.assertTrue((x[0, 0, 25:] < 0).all())
        self.assertTrue((x[1, 2] > 0).all())
        for i, bgr in enumerate(images):
            np.testing.assert_array_equal(batch[i], visual(bgr[:, :, ::-1], encoder))


if __name__ == "__main__":
    unittest.main()
