"""Offline regression test for retrying an existing precise mirror sequence."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from mirrors import split_views, upright_view


class JointRetryTest(unittest.TestCase):
    def test_bottom_crop(self):
        for height, kept in ((2592, 2074), (576, 461)):
            raw = np.arange(height * 20, dtype=np.int32).reshape(height, 20)
            upright = raw[::-1, ::-1]
            np.testing.assert_array_equal(upright_view(raw), upright[:kept])
            left, right = split_views(raw, 2)
            np.testing.assert_array_equal(left, upright[:kept, :8])
            np.testing.assert_array_equal(right, upright[:kept, 12:])
            legacy, _ = split_views(raw, 2, True, height=height)
            np.testing.assert_array_equal(legacy, upright[:, 12:])

    def test_shared_lens_from_saved_shots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "calibration" / "precise_20261229_132403_126491"
            folder.mkdir(parents=True)
            existing = root / "calibration.npz"
            existing.write_bytes(b"preserve original")
            self.render(folder)
            command = [sys.executable, str(Path(__file__).with_name("calibration_sequence.py").resolve()),
                       "--precise", "--joint", "--retry", "--trim", "32"]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(existing.read_bytes(), b"preserve original")
            self.assertIn("validation", (root / "calibration_joint.csv").read_text())
            with np.load(root / "calibration_joint.npz") as cal:
                self.assertEqual(tuple(cal["size"]), (608, 384))
                self.assertAlmostEqual(np.linalg.norm(cal["T"]), 60., delta=3.)
                self.assertFalse(cal["swap"])
                np.testing.assert_allclose(cal["D1"], cal["D2"])
                self.assertAlmostEqual(cal["K1"][0, 2] - cal["K2"][0, 2], 672.)
                self.assertTrue(1.5 <= cal["vertical_limit"] <= 3.)

    @staticmethod
    def render(folder):
        rng = np.random.default_rng(42)
        board = np.kron(np.indices((7, 10)).sum(0) % 2, np.ones((50, 50))).astype("uint8") * 255
        corners = np.float32([[0, 0, 0], [200, 0, 0], [200, 140, 0], [0, 140, 0]])
        source = np.float32([[0, 0], [500, 0], [500, 350], [0, 350]])
        for stage in ("left", "right", "stereo"):
            for shot in range(1, 13):
                rotation = cv2.Rodrigues(rng.uniform(-.4, .4, 3))[0]
                t = rng.uniform([-90, -95, 490], [-40, -40, 710])
                views = []
                for side in (0, 1):
                    mirror = cv2.Rodrigues(np.array([0., .47 if side else -.47, 0.]))[0]
                    K = np.array([[600., 0, 640*(1-side)], [0, 600, 240], [0, 0, 1]])
                    pts = cv2.projectPoints(corners, mirror @ rotation,
                                            mirror @ (t - [side*60, 0, 0]), K, None)[0]
                    H = cv2.getPerspectiveTransform(source, pts)
                    image = cv2.warpPerspective(board, H, (640, 480), borderValue=180)
                    if stage == "stereo" and shot == 6 and side:
                        image = np.roll(image, 24, axis=0)
                    if stage == ("right", "left")[side]:
                        image.fill(0)
                    views.append(image)
                frame = cv2.rotate(np.hstack(views), cv2.ROTATE_180)
                cv2.imwrite(str(folder / f"{stage}_board{shot:02}.png"), frame)


if __name__ == "__main__":
    unittest.main()
