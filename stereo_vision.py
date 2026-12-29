"""Show sparse depth on the left image from one Pi Camera Module 3 and mirrors."""
import argparse
import sys
import cv2
import numpy as np

from mirrors import split_views
from test_shot import capture_frame


def feature_pairs(left, right, features, scale):
    detector = cv2.ORB_create(nfeatures=features, fastThreshold=10)
    contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))

    def extract(image):
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return detector.detectAndCompute(contrast.apply(image), None)

    a, da = extract(left)
    b, db = extract(right)
    pairs = []
    if da is not None and db is not None and len(db) >= 2:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        reverse = {m.queryIdx: m.trainIdx for m in matcher.match(db, da)}
        for m, n in matcher.knnMatch(da, db, k=2):
            if m.distance < 0.75 * n.distance and reverse[m.trainIdx] == m.queryIdx:
                coords = np.float32([a[m.queryIdx].pt, b[m.trainIdx].pt])
                pairs.append((m.distance, (coords + .5) / scale - .5))
    print(f"{scale:g}x: {len(a)}/{len(b)} features, {len(pairs)} mutual matches", file=sys.stderr)
    return pairs


def depths(left, right, cal, features=3500):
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
    matches = feature_pairs(left, right, features, 1)
    matches.extend(feature_pairs(left, right, features, .5))
    if not matches:
        return
    matches.sort(key=lambda item: item[0])
    xy, uv = np.float32([pair for _, pair in matches]).transpose(1, 0, 2)
    # Rectify only the matched points. Correspondences should share a scanline.
    p = cv2.undistortPoints(xy.reshape(-1, 1, 2), K1, D1, R=R1, P=P1)
    q = cv2.undistortPoints(uv.reshape(-1, 1, 2), K2, D2, R=R2, P=P2)
    disparity, dy = (p.reshape(-1, 2) - q.reshape(-1, 2)).T
    aligned = np.abs(dy) <= 1.5
    valid = aligned & (disparity >= 1) & np.isfinite(disparity)
    print(f"{aligned.sum()} vertically aligned, {valid.sum()} pass disparity", file=sys.stderr)
    for (x, y), d in zip(xy[valid], disparity[valid]):
        yield x, y, -P2[0, 3] / d


def annotate(image, points, limit=50):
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
        if len(boxes) == limit:
            break
    print(f"{len(boxes)} depth labels", file=sys.stderr)
    if not boxes:
        cv2.putText(view, "No depth matches", (10, 30), 0, .7, (0, 200, 255), 2)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("image", nargs="?", help="Optional raw mirror frame")
    source.add_argument("--save-pair", metavar="PNG", help="Save a raw mirror frame and exit")
    parser.add_argument("--output", help="Save annotated preview instead of opening a window")
    parser.add_argument("--calibration", default="calibration.npz")
    parser.add_argument("--features", type=int, default=3500, help="ORB features per view per scale (3500)")
    parser.add_argument("--points", type=int, default=50, help="Maximum nonoverlapping labels (50)")
    args = parser.parse_args()
    if args.features < 2 or args.points < 1:
        parser.error("Use at least two features and one point")
    try:
        if args.save_pair:
            frame = capture_frame()
            if not cv2.imwrite(args.save_pair, frame):
                parser.error("Could not save calibration image")
            return
        with np.load(args.calibration) as cal:
            if "raw_size" not in cal and not args.image:
                parser.error("Recalibrate with raw mirror shots before live capture")
            frame = cv2.imread(args.image) if args.image else capture_frame()
            if frame is None:
                parser.error("Could not read input image")
            if "raw_size" in cal:
                if frame.shape[:2][::-1] != tuple(cal["raw_size"]):
                    parser.error("Raw resolution differs from calibration")
                left, right = split_views(frame, int(cal["trim"]), bool(cal["swap"]))
            else:
                # Original archives expect preassembled left-first pairs.
                left, right = np.hsplit(frame, 2)
            print("left_x_px,left_y_px,rectified_depth_mm")
            view = annotate(left, depths(left, right, cal, args.features), args.points)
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
