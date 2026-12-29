"""Capture a timed sequence of mirror frames and run calibration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2

from test_shot import SENSOR_SIZE, open_camera
from calibration_preview import live_preview


def save_frame(path, frame):
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Cannot save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", action="store_true", help="Reuse the latest saved sequence")
    parser.add_argument("--trim", type=int, help="Override seam trim in pixels per side")
    parser.add_argument("--live", choices=["web", "monitor"], help="Preview before and during capture")
    parser.add_argument("--shots", type=int, default=20, help="Number of frames (minimum 3, default 20)")
    parser.add_argument("--interval", type=float, default=3, help="Seconds between shots (default 3)")
    args = parser.parse_args()
    if args.shots < 3:
        parser.error("--shots must be at least 3")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a positive finite number")
    if args.retry and args.live:
        parser.error("--live requires a new capture")
    if args.trim is not None and not 0 <= args.trim < SENSOR_SIZE[0] // 2:
        parser.error("Invalid seam trim")
    folder = Path("calibration")
    folder.mkdir(exist_ok=True)
    if args.retry:
        saved = [p for p in folder.glob("*_board*.png") if p.stem.rsplit("_board", 1)[1].isdigit()]
        latest = max(saved, default=None)
        if latest is None:
            parser.error("No saved sequence in calibration/")
        run = latest.name.rsplit("_board", 1)[0]
        paths = sorted((p for p in saved if p.name.startswith(f"{run}_board")),
                       key=lambda p: int(p.stem.rsplit("_board", 1)[1]))
    else:
        paths = capture_sequence(folder, args.live, args.trim, args.shots, args.interval)

    print(f"Calibrating {len(paths)} shots. Inspect calibration/debug/ for results.", flush=True)
    script = Path(__file__).with_name("calibration.py")
    options = [] if args.trim is None else ["--trim", str(args.trim)]
    return subprocess.call([sys.executable, str(script), "--preview", "crops.png",
                            "--debug-dir", str(folder / "debug"), *options, *map(str, paths)])


def capture_sequence(folder, live=None, trim=None, shots=20, interval=3):
    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    paths = [folder / f"{run}_board{i:02}.png" for i in range(1, shots + 1)]

    with live_preview(live, trim) as show, open_camera(preview=bool(live)) as camera, ThreadPoolExecutor(max_workers=1) as writer:
        if live:
            import select
            print("Check both views, then press Enter here to start.", flush=True)
            while True:
                show(camera, "Press Enter in SSH to start")
                if select.select([sys.stdin], [], [], 0)[0]:
                    input()
                    break
        print("First shot in 5 seconds. Hold the board still for each shot.", flush=True)
        deadline = time.monotonic() + 5
        pending = None
        for i, path in enumerate(paths, 1):
            if live:
                while (remaining := deadline - time.monotonic()) > .15:
                    show(camera, f"Shot {i}/{shots} in {remaining:.1f}s")
            time.sleep(max(0, deadline - time.monotonic()))
            if pending is not None:
                pending.result()
            deadline = time.monotonic() + interval
            frame = camera.capture_array()
            print(f"Captured {i}/{shots}", flush=True)
            pending = writer.submit(save_frame, path, frame)
        pending.result()

    return paths


if __name__ == "__main__":
    sys.exit(main())
