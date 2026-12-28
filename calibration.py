"""Calibrate from side-by-side stereo frames (left camera first)."""
import argparse

import cv2
import numpy as np


def read_pair(path):
    frame = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if frame is None or frame.shape[1] % 2:
        raise ValueError(f"{path}: expected a readable, even-width stereo image")
    return np.hsplit(frame, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="Stereo frames at different board poses")
    parser.add_argument("--square_size", type=float, default=20.0, help="Square edge in mm (default 20)")
    parser.add_argument("--board", nargs=2, type=int, default=(9, 6),
                        metavar=("COLS", "ROWS"), help="Inner corners (default 9 6)")
    parser.add_argument("--output", default="calibration.npz")
    args = parser.parse_args()
    if not np.isfinite(args.square_size) or args.square_size <= 0 or min(args.board) < 3:
        parser.error("Use a positive square size and at least 3 inner corners per axis")

    cols, rows = args.board
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * args.square_size
    left, right = [], []
    size = None
    for path in args.images:
        try:
            a, b = read_pair(path)
        except ValueError as error:
            parser.error(str(error))
        if size and a.shape[::-1] != size:
            parser.error(f"{path}: resolution changed")
        size = a.shape[::-1]
        ok1, p = cv2.findChessboardCornersSB(a, (cols, rows))
        ok2, q = cv2.findChessboardCornersSB(b, (cols, rows))
        if not (ok1 and ok2):
            print(f"Skipping {path}: board missing in one or both views")
            continue
        # Nearly parallel cameras can detect opposite ends of the board first.
        if np.dot((p[-1] - p[0]).ravel(), (q[-1] - q[0]).ravel()) < 0:
            q = q[::-1].copy()
        left.append(p)
        right.append(q)

    if len(left) < 3:
        parser.error("Need at least 3 usable stereo frames. Aim for 15–25 varied poses.")
    objects = [grid] * len(left)
    _, K1, D1, _, _ = cv2.calibrateCamera(objects, left, size, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(objects, right, size, None, None)
    rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        objects, left, right, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC)
    np.savez(args.output, size=size, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T)
    print(f"{len(left)} pairs, stereo RMS {rms:.3f} px, baseline {np.linalg.norm(T):.2f} mm")


if __name__ == "__main__":
    main()
