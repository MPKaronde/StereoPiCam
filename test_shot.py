"""Save a single Pi camera frame to check mirror coverage."""
import argparse
from contextlib import contextmanager
import time

import cv2
from mirrors import upright_view


SENSOR_SIZE = (4608, 2592)


@contextmanager
def open_camera(index=0, *, preview=False):
    from picamera2 import Picamera2
    from libcamera import controls

    camera = Picamera2(index)
    try:
        # Match the calibration view so the edges reflect the stereo workflow.
        config = camera.create_still_configuration(
            lores={"size": (1024, 576), "format": "YUV420"} if preview else None,
            main={"size": SENSOR_SIZE, "format": "RGB888"},
            controls={"AfMode": controls.AfModeEnum.Manual, "LensPosition": 1.0},
            queue=False)
        camera.configure(config)
        camera.start()
        yield camera
    finally:
        camera.close()


def capture_frame(index=0):
    with open_camera(index) as camera:
        time.sleep(1)
        return camera.capture_array()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--output", default="test.png", help="Image path (default test.png)")
    parser.add_argument("--raw", action="store_true", help="Save the original sensor frame for replay")
    args = parser.parse_args()

    frame = capture_frame(args.camera)
    if not args.raw:
        frame = upright_view(frame)
    if not cv2.imwrite(args.output, frame):
        parser.error(f"Could not save {args.output}")
    print(f"Saved camera {args.camera} to {args.output}")


if __name__ == "__main__":
    main()
