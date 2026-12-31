"""Show sparse depth on the left image from one Pi Camera Module 3 and mirrors."""
import argparse
import sys
import cv2
import numpy as np

from mirrors import split_views, vertical_basis
from test_shot import capture_frame


def regions(points, size, n=3):
    cells = np.clip((points * n / size).astype(int), 0, n - 1)
    return cells[:, 1] * n + cells[:, 0]


def feature_pairs(left, right, features, scale, coverage=None):
    detector = cv2.ORB_create(nfeatures=features * 3, fastThreshold=10)
    contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))

    def extract(image):
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        image = contrast.apply(image)
        keys = detector.detect(image, None)
        if len(keys) > features:
            # Pick strong corners from each tile before filling unused slots.
            ids = regions(np.float32([k.pt for k in keys]), image.shape[::-1], 6)
            counts = [0] * 36
            ranked = []
            for i in sorted(range(len(keys)), key=lambda i: -keys[i].response):
                cell = ids[i]
                ranked.append((counts[cell], -keys[i].response, i))
                counts[cell] += 1
            keys = [keys[i] for _, _, i in sorted(ranked)[:features]]
        return detector.compute(image, keys)

    a, da = extract(left)
    b, db = extract(right)
    if coverage is not None and a:
        locations = (np.float32([k.pt for k in a]) + .5) / scale - .5
        coverage += np.bincount(regions(locations, left.shape[::-1]), minlength=9)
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


def refine_matches(left, right, xy, uv):
    """Use ORB as the initial displacement, then verify local texture both ways."""
    xy = np.ascontiguousarray(xy.reshape(-1, 1, 2))
    uv = np.ascontiguousarray(uv.reshape(-1, 1, 2))
    opts = dict(winSize=(21, 21), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    forward, ok, error = cv2.calcOpticalFlowPyrLK(left, right, xy, uv.copy(), **opts)
    backward, back_ok, _ = cv2.calcOpticalFlowPyrLK(right, left, forward, xy.copy(), **opts)
    keep = (ok.ravel() == 1) & (back_ok.ravel() == 1) & (error.ravel() <= 20)
    keep &= np.linalg.norm((backward - xy).reshape(-1, 2), axis=1) <= 0.75
    keep &= np.linalg.norm((forward - uv).reshape(-1, 2), axis=1) <= 5
    print(f"{keep.sum()}/{len(xy)} pass local tracking", file=sys.stderr)
    return xy[keep].reshape(-1, 2), forward[keep].reshape(-1, 2)


def rectify(points, K, D, rotation, projection):
    # Off-axis mirror rays can require more than five undistortion iterations.
    undistort = getattr(cv2, "undistortPointsIter", cv2.undistortPoints)
    rays = undistort(
        np.ascontiguousarray(points.reshape(-1, 1, 2)), K, D, R=None, P=None,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .001))
    rays = np.column_stack((rays.reshape(-1, 2), np.ones(len(points))))
    original, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)
    residual = np.linalg.norm(original.reshape(-1, 2) - points, axis=1)
    projected = rays @ rotation.T @ projection[:, :3].T
    valid = (residual < .1) & (projected[:, 2] > 0)
    projected[~valid] = np.nan
    return projected[:, :2] / projected[:, 2:]


def report_alignment(label, dy, tolerance):
    finite = dy[np.isfinite(dy)]
    if not len(finite):
        print(f"{label}: no finite vertical residuals", file=sys.stderr)
        return
    low, median, high = np.percentile(finite, [10, 50, 90])
    count = np.count_nonzero(abs(finite) <= tolerance)
    print(f"{label}: signed dy median {median:+.2f} px, 10th–90th {low:+.2f} to "
          f"{high:+.2f} px, {count}/{len(finite)} within ±{tolerance:.2f} px", file=sys.stderr)


def local_residuals(xy, disparity, dy, size, tolerance):
    """Estimate vertical drift from other spatial cells, never the candidate's own."""
    residual = dy.copy()
    candidates = np.isfinite(disparity) & (disparity >= 1) & (abs(dy) <= 25)
    cells = {}
    for i in np.flatnonzero(candidates):
        key = tuple((xy[i] * 48 / size).astype(int))
        cells.setdefault(key, []).append(i)
    # One vote per cell prevents multiscale duplicates from dominating the fit.
    votes = {key: (np.median(dy[ids]), np.median(disparity[ids]))
             for key, ids in cells.items()}
    for (x, y), ids in cells.items():
        rejected = [i for i in ids if abs(dy[i]) > tolerance]
        if not rejected:
            continue
        neighbours = [votes[(x + dx, y + dy_cell)]
                      for dx in range(-4, 5) for dy_cell in range(-4, 5)
                      if 0 < dx*dx + dy_cell*dy_cell <= 16
                      and (x + dx, y + dy_cell) in votes]
        if len(neighbours) < 4:
            continue
        offsets, disparities = np.asarray(neighbours).T
        offset = np.median(offsets)
        agree = abs(offsets - offset) <= tolerance
        if agree.sum() < max(4, .7 * len(neighbours)):
            continue
        for i in rejected:
            similar = abs(disparities - disparity[i]) <= max(2., .1 * disparity[i])
            if (similar & agree).sum() >= 2:
                residual[i] -= offset
    return residual


def depths(left, right, cal, features=3500, check_board=False, confidence=False,
           local_alignment=False):
    size = left.shape[:2][::-1]
    if tuple(cal["size"]) != size:
        raise ValueError("Image resolution differs from calibration")
    K1, D1, K2, D2, R, T = (cal[k] for k in ("K1", "D1", "K2", "D2", "R", "T"))
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY)
    if P2[0, 3] >= 0:
        raise ValueError("Expected horizontal cameras with the left view first")
    print(f"Calibration: {size[0]}x{size[1]} per view, baseline {np.linalg.norm(T):.2f} mm, "
          f"swap={bool(cal.get('swap', False))}, converged={cal.get('converged', 'unknown')}",
          file=sys.stderr)

    left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    if check_board:
        from calibration import detect_board
        xy = detect_board(left, (9, 6))
        uv = detect_board(right, (9, 6))
        if xy is None or uv is None:
            raise ValueError("Need the full 9 x 6 inner corner grid in both cropped views")
        xy, uv = xy.reshape(-1, 2), uv.reshape(-1, 2)
        if (xy[-1] - xy[0]) @ (uv[-1] - uv[0]) < 0:
            uv = uv[::-1]
    else:
        coverage = np.zeros(9, dtype=int)
        matches = feature_pairs(left, right, features, 1, coverage)
        matches.extend(feature_pairs(left, right, features, .5, coverage))
        if not matches:
            return
        matches.sort(key=lambda item: item[0])
        xy, uv = np.float32([pair for _, pair in matches]).transpose(1, 0, 2)
        mutual = np.bincount(regions(xy, size), minlength=9)
        xy, uv = refine_matches(left, right, xy, uv)
    if not len(xy):
        return
    p = rectify(xy, K1, D1, R1, P1)
    q = rectify(uv, K2, D2, R2, P2)
    disparity, dy = (p.reshape(-1, 2) - q.reshape(-1, 2)).T
    tolerance = float(cal.get("vertical_limit", 1.5))
    finite = np.isfinite(disparity) & np.isfinite(dy)
    print(f"Valid rectified pairs: {finite.sum()}/{len(xy)}, "
          f"{(finite & (disparity >= 1)).sum()} with disparity >= 1 px before alignment",
          file=sys.stderr)
    report_alignment("Rectified", dy, tolerance)
    if "vertical_coeff" in cal:
        dy -= vertical_basis(xy, size) @ cal["vertical_coeff"]
        report_alignment("After vertical correction", dy, tolerance)
    original_dy = dy
    if local_alignment and not check_board:
        dy = local_residuals(xy, disparity, dy, size, tolerance)
        report_alignment("After local alignment", dy, tolerance)
    recovered = (abs(original_dy) > tolerance) & (abs(dy) <= tolerance)
    aligned = np.abs(dy) <= tolerance
    valid = aligned & (disparity >= 1) & np.isfinite(disparity)
    print(f"{aligned.sum()} vertically aligned, {valid.sum()} pass disparity", file=sys.stderr)
    if not check_board:
        area = regions(xy, size)
        print("Left view: features / mutual / tracked / aligned / pass disparity / median dy (px)",
              file=sys.stderr)
        for i in range(9):
            here = area == i
            offsets = original_dy[here & finite]
            median = f"{np.median(offsets):+.1f}" if len(offsets) else "--"
            name = ("top", "middle", "bottom")[i // 3] + "-" + ("left", "center", "right")[i % 3]
            print(f"{name:13} {coverage[i]} / {mutual[i]} / {here.sum()} / "
                  f"{aligned[here].sum()} / {valid[here].sum()} / {median}", file=sys.stderr)
    if check_board:
        # Include vertical outliers in diagnostics to avoid hiding calibration errors.
        for name, ids in zip(("left", "center", "right"), np.array_split(xy[:, 0].argsort(), 3)):
            ids = ids[np.isfinite(disparity[ids]) & (disparity[ids] >= 1)]
            if len(ids):
                z = -P2[0, 3] / disparity[ids]
                print(f"{name} third: {len(ids)}/18 corners, median {np.median(z):.1f} mm, "
                      f"vertical RMS {np.sqrt(np.mean(dy[ids]**2)):.2f} px", file=sys.stderr)
            else:
                print(f"{name} third: no usable disparities", file=sys.stderr)
    # Prefer small residuals and locally supported disparities. Avoid discarding
    # isolated measurements or smoothing across genuine depth boundaries.
    xy, disparity, dy = xy[valid], disparity[valid], dy[valid]
    quality = 1 / (1 + (dy / tolerance)**2)
    extra = recovered[valid]
    quality[extra] *= .45
    if not check_board:
        cells = {}
        for i, (x, y) in enumerate(xy):
            cells.setdefault((int(x // 40), int(y // 40), extra[i]), []).append(i)
        for i, (x, y) in enumerate(xy):
            neighbours = cells[int(x // 40), int(y // 40), extra[i]]
            if len(neighbours) < 5:
                continue
            nearby = disparity[neighbours]
            median = np.median(nearby)
            mad = np.median(abs(nearby - median))
            delta = abs(disparity[i] - median)
            if delta > max(4., .15 * median, 5 * mad) and np.sum(
                    abs(nearby - disparity[i]) < max(2., .05 * disparity[i])) == 1:
                quality[i] = 0
            elif delta > max(2., .05 * median):
                quality[i] *= .65
    if local_alignment:
        print(f"Additional locally supported measurements: {np.count_nonzero(quality[extra])}",
              file=sys.stderr)
    for i in np.argsort(-quality, kind="stable"):
        if quality[i] > 0:
            point = (*xy[i], -P2[0, 3] / disparity[i])
            yield (*point, quality[i]) if confidence else point


def depth_color(z):
    colors = [(40, 40, 255), (0, 150, 255), (0, 255, 255), (60, 230, 60), (255, 150, 40)]
    return colors[min(int(z // 500), 4)]


def annotate(image, points, limit=50):
    height, width = image.shape[:2]
    scale = min(1, 1100 / width, 700 / height)
    view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = view.shape[:2]
    boxes, markers = [], []
    for x, y, z, *confidence in points:
        u, v = round(x * scale), round(y * scale)
        markers.append((u, v, z))
        suffix = f",{confidence[0]:.3f}" if confidence else ""
        print(f"{x:.1f},{y:.1f},{z:.1f}{suffix}")
        if len(boxes) >= limit:
            continue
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
    for u, v, z in reversed(markers):
        cv2.circle(view, (u, v), 3, (0, 0, 0), -1)
        cv2.circle(view, (u, v), 2, depth_color(z), -1)
    print(f"{len(markers)} measurements, {len(boxes)} labels", file=sys.stderr)
    if not markers:
        cv2.putText(view, "No depth matches", (10, 30), 0, .7, (0, 200, 255), 2)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("image", nargs="?", help="Optional raw mirror frame")
    source.add_argument("--save-pair", metavar="PNG", help="Save a raw mirror frame and exit")
    parser.add_argument("--check-board", action="store_true", help="Measure the default checkerboard by thirds")
    parser.add_argument("--output", help="Save annotated preview instead of opening a window")
    parser.add_argument("--calibration", default="calibration.npz")
    parser.add_argument("--correction", help="Apply a validated tape-distance correction to sparse scene points")
    parser.add_argument("--features", type=int, default=3500, help="ORB features per view per scale (3500)")
    parser.add_argument("--points", type=int, default=50, help="Maximum nonoverlapping labels (50)")
    parser.add_argument("--confidence", action="store_true", help="Append match quality score to CSV")
    parser.add_argument("--coverage", action="store_true", help="Recover sparse matches with local vertical agreement")
    parser.add_argument("--dense", metavar="PNG", help="Save experimental rectified SGBM heatmap")
    args = parser.parse_args()
    if args.correction and (args.save_pair or args.check_board or args.dense):
        parser.error("--correction applies to sparse scene measurements only")
    if args.coverage and (args.check_board or args.save_pair):
        parser.error("--coverage is for sparse scene matching only")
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
                # Replay uses the same upright height that was used during calibration.
                left, right = split_views(frame, int(cal["trim"]), bool(cal["swap"]),
                                          height=int(cal["size"][1]))
            else:
                # Original archives expect preassembled left-first pairs.
                left, right = np.hsplit(frame, 2)
            print("left_x_px,left_y_px,rectified_depth_mm" + (",confidence" if args.confidence else ""))
            points = depths(left, right, cal, args.features, args.check_board, args.confidence,
                            args.coverage)
            if args.correction:
                from depth_correction import corrected_points
                points = corrected_points(points, args.correction, args.calibration, tuple(cal["size"]))
            view = annotate(left, points, args.points)
            if args.dense:
                from dense_depth import heatmap
                if not cv2.imwrite(args.dense, heatmap(left, right, cal)):
                    parser.error("Could not save heatmap")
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
