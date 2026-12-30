"""Joint calibration of mirror views, with whole stereo poses held out."""
import csv
from pathlib import Path

import cv2
import numpy as np

from mirrors import vertical_basis
from stereo_vision import rectify


def ordered(K1, D1, K2, D2, R, T):
    if abs(T[0, 0]) <= np.max(np.abs(T[1:])):
        raise ValueError("Expected a predominantly horizontal stereo baseline")
    swap = bool(T[0, 0] > 0)
    if swap:
        K1, K2, D1, D2 = K2, K1, D2, D1
        R = R.T.copy()
        T = -R @ T
    return dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, swap=swap)


def stereo_pose(grid, pairs, size, K1, D1, K2, D2):
    a, b = zip(*pairs.values())
    result = cv2.stereoCalibrate([grid] * len(a), list(a), list(b), K1, D1, K2, D2,
                                 size, flags=cv2.CALIB_FIX_INTRINSIC)
    return result[5:7]


def solve(stages, grid, raw, size, max_evals):
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    left, right, pairs = stages
    offset = raw[0] - size[0]
    shift = np.float32([offset, 0])
    # Each single shot has its own board pose. Paired shots share one pose.
    observations = [(k, a, None) for k, a in left.items()]
    observations += [(k, b + shift, None) for k, b in right.items()]
    observations += [(k, a, b + shift) for k, (a, b) in pairs.items()]
    views = [a for _, a, _ in observations] + [b + shift for _, b in pairs.values()]
    _, K, D, rotations, translations = cv2.calibrateCamera(
        [grid] * len(views), views, raw, None, None)
    right_K = K.copy()
    right_K[0, 2] -= offset
    R, T = stereo_pose(grid, pairs, size, K, D, right_K, D)
    # Parameter layout: shared lens (9), relative pose (6), board poses (6 each).
    poses = [np.r_[r.ravel(), t.ravel()] for r, t in zip(rotations, translations)]
    x0 = np.concatenate(([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], D.ravel(),
                         cv2.Rodrigues(R)[0].ravel(), T.ravel(), *poses[:len(observations)]))
    lengths = [len(grid) * (2 if b is None else 4) for _, _, b in observations]
    edges = np.cumsum([0] + lengths)
    pattern = lil_matrix((edges[-1], x0.size), dtype=np.int8)
    for i, (_, _, b) in enumerate(observations):
        rows = slice(edges[i], edges[i + 1])
        pattern[rows, :9] = 1
        pattern[rows, 15 + i*6:21 + i*6] = 1
        if b is not None:
            pattern[edges[i] + 2*len(grid):edges[i+1], 9:15] = 1

    def lens(x):
        return np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1.]])

    xyz = grid.astype(float)

    def residual(x):
        K = lens(x)
        R = cv2.Rodrigues(x[9:12])[0]
        errors = []
        for pose, (_, a, b) in zip(x[15:].reshape(-1, 6), observations):
            r, t = pose[:3], pose[3:]
            projected = cv2.projectPoints(xyz, r, t, K, x[4:9])[0]
            errors.append(projected.ravel() - a.ravel())
            if b is not None:
                rb = cv2.Rodrigues(R @ cv2.Rodrigues(r)[0])[0]
                projected = cv2.projectPoints(xyz, rb, R @ t + x[12:15], K, x[4:9])[0]
                errors.append(projected.ravel() - b.ravel())
        return np.concatenate(errors)

    result = least_squares(residual, x0, jac_sparsity=pattern.tocsr(), x_scale="jac",
                           loss="soft_l1", f_scale=2, max_nfev=max_evals, ftol=1e-6)
    print(f"Joint optimizer: {result.nfev}/{max_evals} evaluations", flush=True)
    if not result.success:
        print("Warning: joint optimizer stopped early:", result.message)
    x = result.x
    if min(x[:2]) <= 0 or not np.isfinite(x).all():
        raise ValueError("Invalid shared lens fit")
    K1 = lens(x)
    K2 = K1.copy()
    K2[0, 2] -= offset
    model = ordered(K1, x[4:9], K2, x[4:9], cv2.Rodrigues(x[9:12])[0], x[12:15, None])
    model["converged"] = result.success
    errors = {path: np.sqrt(2 * np.mean(result.fun[edges[i]:edges[i+1]]**2))
              for i, (path, _, _) in enumerate(observations)}
    return model, errors


def prune(stages, errors, size):
    # Protect the last view covering any cell, even at the edge of the frame.
    kept = []
    for stage in stages:
        values = np.array([errors[k] for k in stage])
        median = np.median(values)
        limit = median + max(1., 4.5 * np.median(abs(values - median)))
        cells = {}
        for path, points in stage.items():
            views = points if isinstance(points, tuple) else (points,)
            cells[path] = {(i, int(x), int(y)) for i, view in enumerate(views)
                           for x, y in (view.reshape(-1, 2) * 4 // size)}
        subset = stage.copy()
        for path in sorted(stage, key=errors.get, reverse=True):
            if errors[path] <= limit or len(subset) <= max(4, .85 * len(stage)):
                break
            others = set().union(*(cells[k] for k in subset if k != path))
            if cells[path] <= others:
                del subset[path]
                print(f"Trial exclusion: {path} ({errors[path]:.2f} px)")
        kept.append(subset)
    return kept


def measure(model, pairs, size, grid):
    K1, D1, K2, D2, R, T = (model[k] for k in ("K1","D1","K2","D2","R","T"))
    r1, r2, p1, p2, *_ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T,
                                            flags=cv2.CALIB_ZERO_DISPARITY)
    rows = []
    # Consecutive entries within each checkerboard row are one square apart.
    adjacent = np.diff(grid[:, 0]) > 0
    for path, (a, b) in pairs.items():
        if model["swap"]:
            a, b = b, a
        xy = a.reshape(-1, 2)
        u = rectify(xy, K1, D1, r1, p1)
        v = rectify(b.reshape(-1, 2), K2, D2, r2, p2)
        disp, dy = (u - v).T
        valid = np.isfinite(disp) & np.isfinite(dy) & (disp >= 1)
        rays = np.column_stack([u, np.ones(len(u))]) @ np.linalg.inv(p1[:, :3]).T
        xyz = rays * (-p2[0, 3] / np.where(valid, disp, np.nan))[:, None]
        pitch = np.linalg.norm(np.diff(xyz, axis=0), axis=1)[adjacent]
        rows.append((path, xy, dy, valid, abs(pitch - grid[1, 0])))
    return rows


def score(rows, correction=None, size=None):
    dy = np.concatenate([r[2] for r in rows])
    if correction is not None:
        dy -= vertical_basis(np.vstack([r[1] for r in rows]), size) @ correction
    good = np.concatenate([r[3] for r in rows])
    pitch = np.concatenate([r[4] for r in rows])
    if not good.any() or not np.isfinite(pitch).any():
        return np.inf, np.inf, 0.
    return np.sqrt(np.mean(dy[good]**2)), np.nanmedian(pitch), good.mean()


def choose_correction(basis, dy, validation, size):
    """Try simpler row-dependent errors before a full two-dimensional surface."""
    if len(validation) < 3 or not len(dy):
        return None
    target = .9 * score(validation)[0]
    best = None
    for name, columns in (("row linear", [0, 2]), ("row quadratic", [0, 2, 5]),
                          ("full quadratic", list(range(6)))):
        design = basis[:, columns]
        if np.linalg.cond(design) >= 100:
            continue
        coeff = np.zeros(6)
        coeff[columns] = np.linalg.lstsq(design, dy, rcond=None)[0]
        rms = score(validation, coeff, size)[0]
        print(f"Trial {name} correction: validation RMS {rms:.2f} px")
        if rms < target and all(score([row], coeff, size)[0] <= score([row])[0]
                                for row in validation):
            best = coeff
            target = rms
    return best


def benchmark(left, right, pairs, grid, raw, size, trim, output, max_evals=80):
    if len(pairs) < 8:
        raise ValueError("Joint comparison needs at least 8 usable stereo shots")
    test = dict(list(pairs.items())[3::4])
    train = {k: v for k, v in pairs.items() if k not in test}
    stages = [left, right, train]
    print(f"Joint fit: {len(train)} stereo training shots, {len(test)} held out", flush=True)
    report = []

    def evaluate(name, model, errors, training):
        rows = measure(model, test, size, grid)
        metrics = score(rows)
        baseline = np.linalg.norm(model["T"])
        print(f"{name}: validation vertical RMS {metrics[0]:.2f} px, median absolute "
              f"pitch error {metrics[1]:.2f} mm, usable {metrics[2]:.1%}, baseline {baseline:.2f} mm")
        for path, error in errors.items():
            report.append([name, path, "fit", error, "", "", "", baseline])
        for subset, data in (("train", measure(model, training, size, grid)), ("validation", rows)):
            for row in data:
                report.append([name, row[0], subset, "", *score([row]), baseline])
        return metrics, rows

    comparison = None
    try:
        matrices = []
        for stage, offset in ((left, 0), (right, raw[0]-size[0])):
            full = [p + np.float32([offset, 0]) for p in stage.values()]
            _, K, D, *_ = cv2.calibrateCamera([grid]*len(full), full, raw, None, None)
            K[0, 2] -= offset
            matrices.extend((K, D))
        reference = ordered(*matrices, *stereo_pose(grid, train, size, *matrices))
        comparison, _ = evaluate("independent", reference, {}, train)
    except (ValueError, cv2.error) as exc:
        print("Independent comparison failed:", exc)

    model, errors = solve(stages, grid, raw, size, max_evals)
    metrics, validation = evaluate("joint", model, errors, train)
    filtered = prune(stages, errors, size)
    if any(len(a) != len(b) for a, b in zip(stages, filtered)):
        candidate, trial_errors = solve(filtered, grid, raw, size, max_evals)
        trial, rows = evaluate("filtered", candidate, trial_errors, filtered[2])
        if trial[0] < metrics[0] and trial[1] <= metrics[1] and trial[2] >= metrics[2]:
            model, metrics, validation, train = candidate, trial, rows, filtered[2]
            print("Using filtered model")
    model["fit_name"] = "filtered" if train is filtered[2] else "joint"
    rows = measure(model, train, size, grid)
    xy = np.vstack([r[1] for r in rows])
    good = np.concatenate([r[3] for r in rows])
    dy = np.concatenate([r[2] for r in rows])[good]
    basis = vertical_basis(xy[good], size)
    coeff = choose_correction(basis, dy, validation, size)
    if coeff is not None:
        model["vertical_coeff"] = coeff
        metrics = score(validation, coeff, size)
        print("Using held-out validated vertical correction")
        for row in validation:
            report.append(["corrected", row[0], "validation", "", *score([row], coeff, size),
                           np.linalg.norm(model["T"])])
        dy = dy - basis @ coeff
    if len(dy):
        model["vertical_limit"] = np.clip(np.percentile(abs(dy), 90), 1.5, 3.)
        print(f"Vertical tolerance: {model['vertical_limit']:.2f} px")
    report_path = Path(output).with_suffix(".csv")
    with report_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model","shot","split","reprojection_rms_px","vertical_rms_px",
                         "median_abs_pitch_error_mm","valid_fraction","baseline_mm"])
        writer.writerows(report)
    if metrics[2] < .9 or not np.isfinite(metrics).all():
        raise ValueError(f"Insufficient valid validation geometry. See {report_path}")
    if not model["converged"]:
        print("Warning: selected fit reached the iteration limit. Verify before use.")
    if comparison and (metrics[0] > comparison[0] or metrics[1] > comparison[1]):
        print("Warning: independent calibration performed better on at least one metric.")
    print(f"Selected {model['fit_name']}: validation vertical RMS {metrics[0]:.2f} px, "
          f"median absolute pitch error {metrics[1]:.2f} mm")
    np.savez(output, raw_size=raw, trim=trim, size=size, **model)
    print(f"Saved {output} and {report_path}")
