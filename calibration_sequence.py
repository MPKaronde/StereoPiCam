"""Capture 20 mirror frames at three-second intervals and run calibration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

import cv2

from test_shot import open_camera


def save_frame(path, frame):
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Cannot save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", action="store_true", help="Reuse the latest saved sequence")
    parser.add_argument("--trim", type=int, help="Override seam trim in pixels per side")
    args = parser.parse_args()
    folder = Path("calibration")
    folder.mkdir(exist_ok=True)
    if args.retry:
        latest = max(folder.glob("*_board[0-9][0-9].png"), default=None)
        if latest is None:
            parser.error("No saved sequence in calibration/")
        run = latest.name.rsplit("_board", 1)[0]
        paths = sorted(folder.glob(f"{run}_board[0-9][0-9].png"))
    else:
        paths = capture_sequence(folder)

    print(f"Calibrating {len(paths)} shots. Inspect calibration/debug/ for results.", flush=True)
    script = Path(__file__).with_name("calibration.py")
    options = [] if args.trim is None else ["--trim", str(args.trim)]
    return subprocess.call([sys.executable, str(script), "--preview", "crops.png",
                            "--debug-dir", str(folder / "debug"), *options, *map(str, paths)])


def capture_sequence(folder):
    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    paths = [folder / f"{run}_board{i:02}.png" for i in range(1, 21)]

    with open_camera() as camera, ThreadPoolExecutor(max_workers=1) as writer:
        print("First shot in 5 seconds. Hold the board still for each shot.", flush=True)
        deadline = time.monotonic() + 5
        pending = None
        for i, path in enumerate(paths, 1):
            time.sleep(max(0, deadline - time.monotonic()))
            if pending is not None:
                pending.result()
            deadline = time.monotonic() + 3
            frame = camera.capture_array()
            print(f"Captured {i}/20", flush=True)
            pending = writer.submit(save_frame, path, frame)
        pending.result()

    return paths


if __name__ == "__main__":
    sys.exit(main())
