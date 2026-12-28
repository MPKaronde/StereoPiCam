"""Show sparse depth on the left image from two Pi Camera Module 3 cameras."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import time

import cv2
import numpy as np

def capture_pair(size, swap):
    from picamera2 import Picamera2
    from libcamera import controls

    with ExitStack() as stack:
        cameras = []
        for index in ((1, 0) if swap else (0, 1)):
            camera = Picamera2(index)
            stack.callback(camera.close)
            config = camera.create_preview_configuration(
                main={"size": size, "format": "RGB888"},  # BGR in NumPy
                controls={"AfMode": controls.AfModeEnum.Manual, "LensPosition": 1.0},
                queue=False)
            camera.configure(config)
            camera.start()
            cameras.append(camera)
        time.sleep(1)  # Let exposure and white balance settle.
        # Request both frames together. The sensors are not hardware synchronized.
        with ThreadPoolExecutor(2) as pool:
            return tuple(pool.map(lambda cam: cam.capture_array(), cameras))


def depths(left, right, cal):
    size = left.shape[:2][::-1]
    if tuple(cal["size"]) != size:
        raise ValueError("Image resolution differs from calibration")
    K1, D1, K2, D2, R, T = (cal[k] for k in ("K1", "D1", "K2", "D2", "R", "T"))
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY)
    if P2[0, 3] >= 0:
        raise ValueError("Expected horizontal cameras with the left view first")

    left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=1500)
    a, da = detector.detectAndCompute(left, None)
    b, db = detector.detectAndCompute(right, None)
    if da is None or db is None or len(db) < 2:
        return
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(db, da)}
    matches = [m for m, n in matcher.knnMatch(da, db, k=2)
               if m.distance < 0.75 * n.distance and reverse[m.trainIdx] == m.queryIdx]
    if not matches:
        return
    matches.sort(key=lambda m: m.distance)
    xy = np.float32([a[m.queryIdx].pt for m in matches])
    uv = np.float32([b[m.trainIdx].pt for m in matches])
    # Rectify only the matched points. Correspondences should share a scanline.
    p = cv2.undistortPoints(xy.reshape(-1, 1, 2), K1, D1, R=R1, P=P1)
    q = cv2.undistortPoints(uv.reshape(-1, 1, 2), K2, D2, R=R2, P=P2)
    for (x, y), ((u, v),), ((s, t),) in zip(xy, p, q):
        disparity = u - s
        if abs(v - t) <= 1.5 and disparity >= 1:
            # -P2[0, 3] is rectified focal length in pixels times baseline in mm.
            yield x, y, -P2[0, 3] / disparity


def annotate(image, points):
    height, width = image.shape[:2]
    scale = min(1, 1100 / width, 700 / height)
    view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = view.shape[:2]
    boxes = []
    for x, y, z in points:
        u, v = round(x * scale), round(y * scale)
        label = f"{z:.0f} mm"
        length = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0]
        a = u + 7 if u + length + 16 < w else u - length - 15
        b = max(0, min(v - 12, h - 25))
        box = (min(a, u - 6), b, max(a + length + 8, u + 6), b + 24)
        if box[0] < 0 or any(box[0] <= r and box[2] >= l and b <= bottom
                             and b + 24 >= top for l, top, r, bottom in boxes):
            continue
        boxes.append(box)
        cv2.rectangle(view, (a, b), (a + length + 8, b + 23), (20, 20, 20), -1)
        cv2.putText(view, label, (a + 4, b + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(view, (u, v), 5, (0, 0, 0), -1)
        cv2.circle(view, (u, v), 4, (0, 255, 255), -1)
        print(f"{x:.1f},{y:.1f},{z:.1f}")
        if len(boxes) == 20:
            break
    if not boxes:
        cv2.putText(view, "No depth matches", (10, 30), 0, .7, (0, 200, 255), 2)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("image", nargs="?", help="Optional side-by-side image")
    source.add_argument("--save-pair", metavar="PNG", help="Capture a calibration pair and exit")
    parser.add_argument("--swap", action="store_true", help="Use camera 1 as left")
    parser.add_argument("--output", help="Save annotated preview instead of opening a window")
    parser.add_argument("--calibration", default="calibration.npz")
    args = parser.parse_args()
    try:
        if args.save_pair:
            pair = capture_pair((1280, 720), args.swap)
            if not cv2.imwrite(args.save_pair, np.hstack(pair)):
                parser.error("Could not save calibration image")
            return
        with np.load(args.calibration) as cal:
            if args.image:
                frame = cv2.imread(args.image)
                if frame is None or frame.shape[1] % 2:
                    parser.error("Expected a readable, even-width stereo image")
                left, right = np.hsplit(frame, 2)
            else:
                left, right = capture_pair(tuple(map(int, cal["size"])), args.swap)
            print("left_x_px,left_y_px,rectified_depth_mm")
            view = annotate(left, depths(left, right, cal))
        if args.output:
            if not cv2.imwrite(args.output, view):
                parser.error("Could not save preview")
        else:
            cv2.imshow("Stereo depth - press any key to close", view)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, IndexError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
