"""Calibrate from raw single-camera mirror frames."""
import argparse
from pathlib import Path

import cv2
import numpy as np


from mirrors import split_views


def detect_board(view, board):
    # Smaller images suppress sensor noise and limit peak memory on the Pi.
    h, w = view.shape
    for limit in (1200, 2000):
        scale = min(1, limit / max(h, w))
        small = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        ok, pts = cv2.findChessboardCornersSB(small, board, flags=flags)
        if not ok:
            ok, pts = cv2.findChessboardCorners(small, board)
        if ok:
            pts[:] = (pts + .5) / scale - .5
            spacing = np.linalg.norm(np.diff(pts.reshape(-1, board[0], 2), axis=1), axis=2)
            radius = int(np.clip(np.median(spacing) / 4, 2, 10))
            return cv2.cornerSubPix(view, pts, (radius, radius), (-1, -1),
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
        if scale == 1:
            break
    return None


def inspect_view(view, board, start, width, debug):
    pts = detect_board(view, board)
    if pts is None:
        # Retain the original full-resolution search for small, distant boards.
        ok, corners = cv2.findChessboardCornersSB(view[:, start:start + width], board)
        if ok:
            pts = corners.reshape(-1, 1, 2)
            pts[:, 0, 0] += start
    status = "no full grid"
    if pts is not None:
        pts = pts.reshape(-1, 1, 2)
        x = pts[:, 0, 0]
        status = "OK" if np.all((x >= start) & (x < start + width)) else "corners in trim"
    preview = None
    if debug:
        scale = min(1, 720 / view.shape[0])
        preview = cv2.cvtColor(cv2.resize(view, None, fx=scale, fy=scale), cv2.COLOR_GRAY2BGR)
        if width < view.shape[1]:
            edge = round((start or width) * scale)
            cv2.line(preview, (edge, 0), (edge, preview.shape[0]), (0, 0, 255), 2)
        if pts is not None:
            cv2.drawChessboardCorners(preview, board, pts * scale, True)
        cv2.putText(preview, status, (8, 26), 0, .7, (0, 255, 255), 2)
    if status != "OK":
        return None, status, preview
    pts[:, 0, 0] -= start
    return pts, status, preview


def fit_view(objects, points, raw_size, offset):
    # Both halves share a lens whose principal point may lie outside the crop.
    full = [p + np.float32([offset, 0]) for p in points]
    rms, K, D, _, _ = cv2.calibrateCamera(objects, full, raw_size, None, None)
    print(f"Upright {'right' if offset else 'left'}: {len(points)} shots, RMS {rms:.3f} px")
    K[0, 2] -= offset
    return K, D


def read_stage(images, side, raw_size, trim, args, parser):
    width = raw_size[0] // 2 - trim
    points = {}
    for path in images:
        frame = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if frame is None or frame.shape[::-1] != raw_size:
            parser.error(f"{path}: unreadable or inconsistent frame dimensions")
        view = split_views(frame, 0)[side]
        pts, status, preview = inspect_view(view, tuple(args.board), side * trim, width, args.debug_dir)
        print(f"{path}: {status}", flush=True)
        if args.debug_dir:
            target = args.debug_dir / (Path(path).stem + ".jpg")
            if not cv2.imwrite(str(target), preview):
                parser.error(f"Cannot save {target}")
        if pts is not None:
            points[path] = pts
    if len(points) < 3:
        parser.error(f"Need at least 3 usable {'right' if side else 'left'} shots")
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="Stereo frames at different board poses")
    parser.add_argument("--left-images", nargs="+", help="Raw frames for upright left intrinsics")
    parser.add_argument("--right-images", nargs="+", help="Raw frames for upright right intrinsics")
    parser.add_argument("--square_size", type=float, default=20.0, help="Square edge in mm (default 20)")
    parser.add_argument("--board", nargs=2, type=int, default=(9, 6),
                        metavar=("COLS", "ROWS"), help="Inner corners (default 9 6)")
    parser.add_argument("--joint", action="store_true", help="Benchmark shared lens on precise shots")
    parser.add_argument("--max-evals", type=int, default=80, help="Evaluation budget per joint fit")
    parser.add_argument("--output", help="Default calibration.npz or calibration_joint.npz")
    parser.add_argument("--trim", type=int, help="Pixels removed on each side of seam (default 5%% of frame width)")
    parser.add_argument("--preview", help="Save first upright cropped pair for inspection")
    parser.add_argument("--debug-dir", type=Path, help="Save annotated detection results for every shot")
    args = parser.parse_args()
    if args.joint and not args.left_images:
        parser.error("--joint requires both independent stages")
    if args.joint:
        try:
            from joint_calibration import benchmark
        except ImportError as exc:
            parser.error(f"Joint calibration import failed: {exc}. Check the project files before retrying.")
    if not args.output:
        args.output = "calibration_joint.npz" if args.joint else "calibration.npz"
    if bool(args.left_images) != bool(args.right_images):
        parser.error("Supply both --left-images and --right-images")
    if not np.isfinite(args.square_size) or args.square_size <= 0 or min(args.board) < 3:
        parser.error("Use a positive square size and at least 3 inner corners per axis")

    cols, rows = args.board
    if args.debug_dir:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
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
            if raw_size[0] % 2 or not 0 <= trim < raw_size[0] // 2:
                parser.error("Invalid frame width or trim")
            if args.left_images:
                first = read_stage(args.left_images, 0, raw_size, trim, args, parser)
                second = read_stage(args.right_images, 1, raw_size, trim, args, parser)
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
        # Keep the white border available during detection, even inside the trim.
        full_a, full_b = split_views(frame, 0) if trim else (a, b)
        p, sa, da = inspect_view(full_a, (cols, rows), 0, size[0], args.debug_dir)
        q, sb, db = inspect_view(full_b, (cols, rows), trim, size[0], args.debug_dir)
        print(f"{path}: upright left: {sa}, right: {sb}", flush=True)
        if args.debug_dir:
            target = args.debug_dir / (Path(path).stem + ".jpg")
            if not cv2.imwrite(str(target), np.hstack((da, db))):
                parser.error(f"Cannot save {target}")
        if p is None or q is None:
            continue
        # Nearly parallel cameras can detect opposite ends of the board first.
        if np.dot((p[-1] - p[0]).ravel(), (q[-1] - q[0]).ravel()) < 0:
            q = q[::-1].copy()
        paths.append(path)
        left.append(p)
        right.append(q)

    print(f"Accepted {len(left)}/{len(args.images)} shots", flush=True)
    if len(left) < 3:
        parser.error("Need at least 3 usable stereo frames. Aim for 15–25 varied poses.")
    objects = [grid] * len(left)
    if args.joint:
        try:
            benchmark(first, second, dict(zip(paths, zip(left, right))), grid, raw_size,
                      size, trim, args.output, args.max_evals)
        except (ValueError, ImportError, cv2.error) as exc:
            parser.error(str(exc))
        return
    if args.left_images:
        K1, D1 = fit_view([grid] * len(first), list(first.values()), raw_size, 0)
        K2, D2 = fit_view([grid] * len(second), list(second.values()), raw_size, raw_size[0] - size[0])
    else:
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
        dy = u.reshape(-1, 2)[:, 1] - v.reshape(-1, 2)[:, 1]
        print(f"{path}: vertical RMS {np.sqrt(np.mean(dy**2)):.2f} px")
    print(f"Trim {trim} px per side, swap upright halves: {swap}")
    np.savez(args.output, raw_size=raw_size, trim=trim, swap=swap,
             size=size, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T)
    print(f"{len(left)} pairs, stereo RMS {rms:.3f} px, baseline {np.linalg.norm(T):.2f} mm")


if __name__ == "__main__":
    main()
