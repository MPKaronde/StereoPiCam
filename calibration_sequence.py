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
    parser.add_argument("--precise", action="store_true", help="Collect left, right, then stereo stages")
    parser.add_argument("--joint", action="store_true", help="Fit and benchmark a shared physical lens")
    parser.add_argument("--output", type=Path, help="Destination calibration .npz")
    parser.add_argument("--max-evals", type=int, help="Evaluation budget per joint fit (default 80)")
    parser.add_argument("--run-dir", type=Path, help="Specific precise retry directory")
    parser.add_argument("--shots", type=int, help="Shots per stage (default 20, or 25 with --precise)")
    parser.add_argument("--interval", type=float, default=3, help="Seconds between shots (default 3)")
    args = parser.parse_args()
    if args.run_dir and not (args.retry and args.precise):
        parser.error("--run-dir requires --precise --retry")
    if args.joint and not args.precise:
        parser.error("--joint requires --precise")
    if args.shots is None:
        args.shots = 25 if args.precise else 20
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
    options = [] if args.trim is None else ["--trim", str(args.trim)]
    if args.output:
        if args.output.suffix != ".npz":
            parser.error("--output must end in .npz")
        options.extend(["--output", str(args.output)])
    if args.max_evals is not None:
        if not args.joint or args.max_evals < 1:
            parser.error("--max-evals needs --joint and a positive integer")
        options.extend(["--max-evals", str(args.max_evals)])
    if args.joint:
        try:
            from scipy.optimize import least_squares
        except ImportError:
            parser.error("Install SciPy first: sudo apt install python3-scipy")
        options.append("--joint")
    if args.precise:
        if args.retry:
            directory = args.run_dir or max((p for p in folder.glob("precise_*") if p.is_dir()), default=None)
            if directory is None:
                parser.error("No precise runs found")
        else:
            directory = folder / datetime.now().strftime("precise_%Y%m%d_%H%M%S_%f")
            directory.mkdir()
            with live_preview(args.live, args.trim) as show, open_camera(preview=bool(args.live)) as camera:
                for stage in ("left", "right", "stereo"):
                    capture_stage(directory, stage, camera, show, args.shots, args.interval)
        groups = {}
        for stage in ("left", "right", "stereo"):
            groups[stage] = sorted(directory.glob(f"{stage}_board*.png"))
            if len(groups[stage]) < 3:
                parser.error(f"Incomplete {stage} stage in {directory}")
        paths = groups["stereo"]
        options.extend(["--left-images", *map(str, groups["left"]),
                        "--right-images", *map(str, groups["right"])])
        folder = directory
    elif args.retry:
        saved = [p for p in folder.glob("*_board*.png") if p.stem.rsplit("_board", 1)[1].isdigit()]
        latest = max(saved, default=None)
        if latest is None:
            parser.error("No saved sequence in calibration/")
        run = latest.name.rsplit("_board", 1)[0]
        paths = sorted((p for p in saved if p.name.startswith(f"{run}_board")),
                       key=lambda p: int(p.stem.rsplit("_board", 1)[1]))
    else:
        paths = capture_sequence(folder, args.live, args.trim, args.shots, args.interval)

    print(f"Calibrating with {len(paths)} stereo shots. Inspect {folder / 'debug'} for results.", flush=True)
    script = Path(__file__).with_name("calibration.py")
    preview = folder / "joint_crops.png" if args.joint else "crops.png"
    return subprocess.call([sys.executable, str(script), "--preview", str(preview),
                            "--debug-dir", str(folder / "debug"), *map(str, paths), *options])


def capture_sequence(folder, live=None, trim=None, shots=20, interval=3):
    with live_preview(live, trim) as show, open_camera(preview=bool(live)) as camera:
        return capture_stage(folder, None, camera, show, shots, interval)


def capture_stage(folder, stage, camera, show, shots, interval):
    run = stage or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    paths = [folder / f"{run}_board{i:02}.png" for i in range(1, shots + 1)]
    label = stage.capitalize() if stage else "Shot"
    if show:
        import select
        print(f"{label}: check framing, then press Enter in SSH.", flush=True)
        while True:
            show(camera, f"{label} 0/{shots}  Press Enter in SSH", stage)
            if select.select([sys.stdin], [], [], 0)[0]:
                input()
                break
    elif stage:
        print(f"Starting {label} stage", flush=True)
    with ThreadPoolExecutor(max_workers=1) as writer:
        print("First shot in 5 seconds. Hold the board still for each shot.", flush=True)
        deadline = time.monotonic() + 5
        pending = None
        for i, path in enumerate(paths, 1):
            if show:
                while (remaining := deadline - time.monotonic()) > .15:
                    show(camera, f"{label} {i}/{shots} in {remaining:.1f}s", stage)
            time.sleep(max(0, deadline - time.monotonic()))
            if pending is not None:
                pending.result()
            deadline = time.monotonic() + interval
            frame = camera.capture_array()
            print(f"Captured {label} {i}/{shots}", flush=True)
            pending = writer.submit(save_frame, path, frame)
        pending.result()

    return paths


if __name__ == "__main__":
    sys.exit(main())
