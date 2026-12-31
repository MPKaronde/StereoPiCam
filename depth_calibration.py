"""Measure a flat ChArUco target at tape distances entered in inches."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import select
import sys
import time

import cv2
import numpy as np

from calibration_preview import live_preview
from depth_correction import fit, identity
from mirrors import split_views, vertical_basis
from stereo_vision import rectify
from test_shot import open_camera, SENSOR_SIZE


def make_board(marker_mm):
    if not hasattr(getattr(cv2, "aruco", None), "CharucoDetector"):
        raise ValueError("OpenCV with aruco.CharucoDetector required. Check python3-opencv on the Pi.")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard((7, 5), 35., marker_mm, dictionary)


def detect(view, detector):
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None:
        return {}
    return dict(zip(ids.ravel(), corners.reshape(-1, 2)))


def measure(frame, cal, detector):
    size = tuple(map(int, cal["size"]))
    if tuple(cal["raw_size"]) != frame.shape[:2][::-1]:
        raise ValueError("Camera resolution differs from calibration")
    views = split_views(frame, int(cal["trim"]), bool(cal["swap"]), height=size[1])
    if views[0].shape[:2][::-1] != size:
        raise ValueError("Calibration size and trim disagree")
    a, b = [detect(view, detector) for view in views]
    ids = np.array(sorted(a.keys() & b.keys()), dtype=int)
    if len(ids) < 6:
        print(f"Detected {len(a)} left, {len(b)} right, {len(ids)} shared. Need 6 shared corners.")
        return None
    xy = np.float32([a[i] for i in ids])
    uv = np.float32([b[i] for i in ids])
    K1, D1, K2, D2, R, T = (cal[k] for k in ("K1","D1","K2","D2","R","T"))
    r1, r2, p1, p2, *_ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T,
                                            flags=cv2.CALIB_ZERO_DISPARITY)
    if p2[0, 3] >= 0:
        raise ValueError("Expected a horizontal, left-first calibration")
    disp, dy = (rectify(xy, K1, D1, r1, p1) - rectify(uv, K2, D2, r2, p2)).T
    if "vertical_coeff" in cal:
        dy -= vertical_basis(xy, size) @ cal["vertical_coeff"]
    # IDs identify the same physical corner even with residual vertical drift.
    valid = np.isfinite(disp) & (disp >= 1) & (abs(dy) <= 25)
    if valid.sum() < 6 or len(set(ids[valid] // 6)) < 2 or len(set(ids[valid] % 6)) < 2:
        print("Need at least six valid corners spanning multiple rows and columns.")
        return None
    return np.column_stack((ids[valid], xy[valid], disp[valid], dy[valid], -p2[0,3]/disp[valid]))


def capture(args, cal, folder):
    board = make_board(args.marker_mm)
    detector = cv2.aruco.CharucoDetector(board)
    targets = [(0.5, 0.5)]
    if args.positions == 9:
        targets += [(x, y) for y in (.2, .5, .8) for x in (.2, .5, .8) if (x,y) != (.5,.5)]
    folder.mkdir(parents=True)
    (folder / "source.txt").write_text(identity(args.calibration))
    print(f"Saving measurements in {folder}", flush=True)
    with (folder / "observations.csv").open("w", newline="") as stream, live_preview(
            args.live, int(cal["trim"])) as show, open_camera(preview=True) as camera:
        writer = csv.writer(stream)
        writer.writerow(["shot","reference_mm","corner_id","x_px","y_px","disparity_px",
                         "vertical_error_px","depth_mm"])
        shot = 0
        status = ""
        for inches in args.distances:
            mm = round(inches * 25.4, 6)
            for position, target in enumerate(targets, 1):
                shot += 1
                prompt = f'{inches:g} in ({mm:g} mm)   {position}/{len(targets)}'
                print(f"{prompt}   Enter to shoot, s to skip, q to finish", flush=True)

                def preview(text):
                    show(camera, text, "stereo", target=target,
                         height=int(cal["size"][1]), swap=bool(cal["swap"]))

                while True:
                    preview(f"{prompt}   Enter in SSH   {status}")
                    if not select.select([sys.stdin], [], [], 0)[0]:
                        continue
                    key = input().strip().lower()
                    if key == "q":
                        return
                    if key == "s":
                        break
                    if key:
                        continue
                    end = time.monotonic() + args.delay
                    while (remaining := end - time.monotonic()) > .15:
                        preview(f"{prompt}   Hold still: {remaining:.1f}s")
                    time.sleep(max(0, end - time.monotonic()))
                    frame = camera.capture_array()
                    preview(f"{prompt}   Checking corners...")
                    rows = measure(frame, cal, detector)
                    if rows is None:
                        status = "Retry: show board in both views"
                        print(status, flush=True)
                        continue
                    path = folder / f"shot_{shot:03}.png"
                    if not cv2.imwrite(str(path), frame):
                        raise OSError(f"Could not save {path}")
                    for corner, x, y, d, dy, z in rows:
                        writer.writerow([shot, mm, int(corner), x, y, d, dy, z])
                    stream.flush()
                    status = f"Last: {len(rows)}/24, {np.median(rows[:, -1]):.1f} mm"
                    print(status, flush=True)
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=Path("trial.npz"))
    parser.add_argument("--distances", type=float, nargs="+", default=[20,30,40,60,80,100,120],
                        help="Tape distances in inches, decimals allowed")
    parser.add_argument("--positions", type=int, choices=(1,9), default=1)
    parser.add_argument("--marker-mm", type=float, default=24.5, help="Printed marker edge in mm")
    parser.add_argument("--delay", type=float, default=2, help="Seconds after Enter")
    parser.add_argument("--live", choices=("web","monitor"), default="web")
    parser.add_argument("--fit", type=Path, metavar="RUN", help="Refit a saved run without a camera")
    args = parser.parse_args()
    if not all(np.isfinite(d) and d > 0 for d in args.distances):
        parser.error("Use positive distances in inches")
    if not 0 < args.marker_mm < 35 or not np.isfinite(args.delay) or args.delay < 0:
        parser.error("Invalid marker size or delay")
    try:
        with np.load(args.calibration) as cal:
            if tuple(cal["raw_size"]) != SENSOR_SIZE:
                parser.error("Need a full-resolution mirror calibration")
            folder = args.fit or Path("depth_runs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            if args.fit:
                if (folder / "source.txt").read_text() != identity(args.calibration):
                    parser.error("Use the same stereo calibration archive as capture")
            else:
                capture(args, cal, folder)
            fit(folder, args.calibration, tuple(cal["size"]))
    except (OSError, ValueError, KeyError, ImportError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
