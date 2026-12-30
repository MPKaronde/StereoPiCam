"""Stream the upright mirror view over the calibration web interface."""
import argparse

from calibration_preview import live_preview
from test_shot import open_camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include the enclosure lip for inspection")
    args = parser.parse_args()
    try:
        with live_preview("web", None, full=args.full) as show, open_camera(preview=True) as camera:
            print("Streaming. Press Ctrl+C to stop.", flush=True)
            while True:
                show(camera)
    except KeyboardInterrupt:
        print("Preview stopped.")


if __name__ == "__main__":
    main()
