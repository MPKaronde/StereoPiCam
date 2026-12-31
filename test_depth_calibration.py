"""Offline tests for the tape-distance workflow."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import depth_calibration as dc
from depth_correction import corrected_points, fit


def synthetic_pair():
    image = np.full((480, 640), 255, np.uint8)
    image[140:340, 180:460] = dc.make_board(24.5).generateImage((280, 200))
    frame = cv2.rotate(np.hstack([image, np.roll(image, -36, axis=1)]), cv2.ROTATE_180)
    K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
    cal = dict(size=(640, 480), raw_size=(1280, 480), trim=0, swap=False, K1=K, K2=K,
               D1=np.zeros((1, 5)), D2=np.zeros((1, 5)), R=np.eye(3), T=np.array([[-60.],[0],[0]]))
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), cal


class TapeTest(unittest.TestCase):
    def test_capture(self):
        frame, cal = synthetic_pair()
        with tempfile.TemporaryDirectory() as tmp, patch.object(dc, "open_camera") as camera, \
                patch.object(dc, "live_preview"), patch("select.select", return_value=([1], [], [])), \
                patch("builtins.input", side_effect=["", ""]):
            path = Path(tmp) / "run"
            archive = Path(tmp) / "trial.npz"
            np.savez(archive, **cal)
            camera.return_value.__enter__.return_value.capture_array.side_effect = [frame*0, frame]
            args = SimpleNamespace(distances=[39.5], marker_mm=24.5, calibration=archive,
                                   live="web", positions=1, delay=0)
            dc.capture(args, cal, path)
            data = np.genfromtxt(path / "observations.csv", names=True, delimiter=",")
            self.assertEqual(len(data), 24)
            np.testing.assert_allclose(data["reference_mm"], 1003.3)
            np.testing.assert_allclose(data["depth_mm"], 1000, atol=.2)
            np.testing.assert_array_equal(cv2.imread(str(path / "shot_001.png")), frame)

    def test_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path / "base.npz"
            np.savez(source, a=1)
            with (path / "observations.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["shot","reference_mm","x_px","y_px","depth_mm"])
                for i, z in enumerate([508, 762, 1016, 1524, 2032, 2540, 3048]):
                    for x in range(10):
                        writer.writerow([i, z, 280+x, 200, z+50])
            fit(path, source, (640,480))
            model = path / "depth_correction.npz"
            pts = [(280,200,1050,.9), (10,20,5000,.7)]
            np.testing.assert_allclose(list(corrected_points(pts, model, source, (640,480))),
                                       [[280,200,1000,.9]])
            np.savez(source, a=2)
            with self.assertRaises(ValueError):
                list(corrected_points(pts, model, source, (640,480)))


if __name__ == "__main__":
    unittest.main()
