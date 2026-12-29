"""Save a single Pi camera frame to check mirror coverage."""
import argparse
import time

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--output", default="test.png", help="Image path (default test.png)")
    args = parser.parse_args()

    from picamera2 import Picamera2
    from libcamera import controls

    camera = Picamera2(args.camera)
    try:
        # Match the calibration view so the edges reflect the stereo workflow.
        config = camera.create_preview_configuration(
            main={"size": (1280, 720), "format": "RGB888"},
            controls={"AfMode": controls.AfModeEnum.Manual, "LensPosition": 1.0},
            queue=False)
        camera.configure(config)
        camera.start()
        time.sleep(1)
        frame = camera.capture_array()
    finally:
        camera.close()

    if not cv2.imwrite(args.output, frame):
        parser.error(f"Could not save {args.output}")
    print(f"Saved camera {args.camera} to {args.output}")


if __name__ == "__main__":
    main()
