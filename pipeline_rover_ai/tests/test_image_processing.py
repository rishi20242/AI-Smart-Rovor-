import unittest

from pipeline_rover_ai.image_processing import ImageProcessor, ProcessingConfig


def _make_uniform_frame(val: int, w: int = 24, h: int = 24):
    return [[[val, val, val] for _ in range(w)] for _ in range(h)]


def _make_textured_frame(w: int = 24, h: int = 24):
    frame = []
    for r in range(h):
        row = []
        for c in range(w):
            v = 160 if (r + c) % 2 == 0 else 80
            row.append([v, v, v])
        frame.append(row)
    return frame


class TestImageProcessing(unittest.TestCase):
    def test_dark_blurry_frame_fails_quality_gate(self) -> None:
        proc = ImageProcessor(ProcessingConfig(enable_enhancement=False))
        dark = _make_uniform_frame(10)
        metrics = proc.assess_quality(dark)
        self.assertFalse(metrics.passed)
        self.assertGreaterEqual(len(metrics.issues), 2)

    def test_sharp_balanced_frame_passes_quality_gate(self) -> None:
        proc = ImageProcessor(
            ProcessingConfig(
                brightness_delta=10,
                contrast_alpha=1.1,
                min_sharpness_laplacian=20.0,
            )
        )
        textured = _make_textured_frame()
        enhanced, metrics = proc.process_and_validate(textured)
        self.assertEqual(len(enhanced), 24)
        self.assertTrue(metrics.passed, f"Unexpected quality issues: {metrics.issues}")


if __name__ == "__main__":
    unittest.main()
