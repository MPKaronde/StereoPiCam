"""Calibrate from raw single-camera mirror frames."""
import argparse

import cv2
import numpy as np


from mirrors import split_views


def fit_view(objects, points, raw_size, offset):
    # Both halves share a lens whose principal point may lie outside the crop.
    full = [p + np.float32([offset, 0]) for p in points]
    _, K, D, _, _ = cv2.calibrateCamera(objects, full, raw_size, None, None)
    K[0, 2] -= offset
    return K, D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="Stereo frames at different board poses")
    parser.add_argument("--square_size", type=float, default=20.0, help="Square edge in mm (default 20)")
    parser.add_argument("--board", nargs=2, type=int, default=(9, 6),
                        metavar=("COLS", "ROWS"), help="Inner corners (default 9 6)")
    parser.add_argument("--output", default="calibration.npz")
    parser.add_argument("--trim", type=int, help="Pixels removed on each side of seam (default 5%% of frame width)")
    parser.add_argument("--preview", help="Save first upright cropped pair for inspection")
    args = parser.parse_args()
    if not np.isfinite(args.square_size) or args.square_size <= 0 or min(args.board) < 3:
        parser.error("Use a positive square size and at least 3 inner corners per axis")

    cols, rows = args.board
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * args.square_size
    left, right = [], []
    raw_size = None
    paths = []
    for path in args.images:
        frame = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if frame is None:
            parser.error(f"Cannot read {path}")
        if raw_size is None:
            raw_size = frame.shape[::-1]
            trim = raw_size[0] // 20 if args.trim is None else args.trim
        elif frame.shape[::-1] != raw_size:
            parser.error(f"{path}: resolution changed")
        try:
            a, b = split_views(frame, trim)
        except ValueError as error:
            parser.error(str(error))
        if args.preview and path == args.images[0]:
            if not cv2.imwrite(args.preview, np.hstack((a, b))):
                parser.error("Cannot save preview")
        size = a.shape[::-1]
        ok1, p = cv2.findChessboardCornersSB(a, (cols, rows))
        ok2, q = cv2.findChessboardCornersSB(b, (cols, rows))
        if not (ok1 and ok2):
            print(f"Skipping {path}: board missing in one or both views")
            continue
        # Nearly parallel cameras can detect opposite ends of the board first.
        if np.dot((p[-1] - p[0]).ravel(), (q[-1] - q[0]).ravel()) < 0:
            q = q[::-1].copy()
        paths.append(path)
        left.append(p)
        right.append(q)

    if len(left) < 3:
        parser.error("Need at least 3 usable stereo frames. Aim for 15–25 varied poses.")
    objects = [grid] * len(left)
    K1, D1 = fit_view(objects, left, raw_size, 0)
    K2, D2 = fit_view(objects, right, raw_size, raw_size[0] - size[0])
    rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        objects, left, right, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC)
    if abs(T[0, 0]) <= max(abs(T[1, 0]), abs(T[2, 0])):
        parser.error("Expected a horizontal baseline. Check board poses and mirror alignment.")
    swap = bool(T[0, 0] > 0)
    if swap:
        left, right = right, left
        K1, K2, D1, D2 = K2, K1, D2, D1
        R = R.T.copy()
        T = -R @ T
    r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY)
    for path, a, b in zip(paths, left, right):
        u = cv2.undistortPoints(a, K1, D1, R=r1, P=p1)
        v = cv2.undistortPoints(b, K2, D2, R=r2, P=p2)
        dy = u[:, 0, 1] - v[:, 0, 1]
        print(f"{path}: vertical RMS {np.sqrt(np.mean(dy**2)):.2f} px")
    print(f"Trim {trim} px per side, swap upright halves: {swap}")
    np.savez(args.output, raw_size=raw_size, trim=trim, swap=swap,
             size=size, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T)
    print(f"{len(left)} pairs, stereo RMS {rms:.3f} px, baseline {np.linalg.norm(T):.2f} mm")


if __name__ == "__main__":
    main()
