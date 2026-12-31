"""Empirical tape-reference depth correction, separate from stereo calibration."""
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from mirrors import vertical_basis


def identity(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def design(xy, z, size, count):
    # First-order depth effect of disparity bias grows with squared range.
    t = z / 1000.
    spatial = vertical_basis(xy, size)
    return np.column_stack((np.ones(len(z)), t, t[:, None]**2 * spatial))[:, :count]


def estimate(xy, z, size, reference, count):
    matrix = design(xy, z, size, count)
    if np.linalg.cond(matrix) > 1000:
        raise ValueError("Insufficient range or spatial diversity")
    # Equal total weight per reference distance, then downweight large residuals.
    _, groups, totals = np.unique(reference, return_inverse=True, return_counts=True)
    base = 1 / totals[groups]
    weights = base
    for _ in range(6):
        w = np.sqrt(weights)
        coefficients = np.linalg.lstsq(matrix*w[:, None], (reference-z)*w, rcond=None)[0]
        error = abs(z + matrix @ coefficients - reference)
        weights = base * np.minimum(1, max(5, 2*np.median(error)) / np.maximum(error, .01))
    return coefficients


def apply_model(xy, z, size, coeff):
    return z + design(xy, z, size, len(coeff)) @ coeff


def corrected_points(points, path, calibration, size):
    with np.load(path) as model:
        if str(model["source"]) != identity(calibration):
            raise ValueError("Depth correction belongs to a different calibration archive")
        coeff, bounds, hull = model["coeff"], model["bounds"], model["hull"]
    points = list(points)
    if not points:
        return
    data = np.asarray(points)
    xy, z = data[:, :2], data[:, 2]
    depth = apply_model(xy, z, size, coeff)
    for (x, y, _, *rest), raw, value in zip(points, z, depth):
        if not bounds[0] <= raw <= bounds[1] or not np.isfinite(value) or value <= 0:
            continue
        if len(coeff) > 3 and cv2.pointPolygonTest(hull, (float(x), float(y)), False) < 0:
            continue
        yield (x, y, value, *rest)


def error_map(folder, xy, errors, size):
    """Signed raw depth bias in mm. Leave unobserved tiles blank."""
    image = np.full((510, 540, 3), 28, dtype=np.uint8)
    cv2.putText(image, "Median measured - tape (mm)", (12, 30), 0, .8, (240,240,240), 1)
    tiles = np.clip((xy * 6 / size).astype(int), 0, 5) @ np.array([1, 6])
    for i in range(36):
        x, y = i % 6 * 90, i // 6 * 78 + 42
        cv2.rectangle(image, (x,y), (x+89,y+77), (80,80,80), 1)
        if (tiles == i).any():
            bias = np.median(errors[tiles == i])
            color = (55,55,160) if bias > 0 else (165,85,35)
            cv2.rectangle(image, (x+1,y+1), (x+88,y+76), color, -1)
            cv2.putText(image, f"{bias:+.0f}", (x+5,y+45), 0, .58, (255,255,255), 1)
    if not cv2.imwrite(str(folder / "depth_error_heatmap.png"), image):
        raise OSError("Could not save error map")


def fit(folder, calibration, size):
    table = np.atleast_1d(np.genfromtxt(folder / "observations.csv", names=True, delimiter=","))
    xy = np.column_stack((table["x_px"], table["y_px"]))
    z, ref = table["depth_mm"], table["reference_mm"]
    error_map(folder, xy, z - ref, size)
    distances = np.unique(ref)
    if len(distances) < 4:
        print("Need at least four accepted distances to validate a correction.")
        return
    # Older single-board runs only have a shot number.
    fields = ["shot", "board_id"] if "board_id" in table.dtype.names else ["shot"]
    groups = table[fields]
    centers = np.array([xy[groups == key].mean(axis=0) for key in np.unique(groups)])
    tiles = np.clip((centers * 3 / size).astype(int), 0, 2)
    coverage = len(np.unique(tiles, axis=0))
    print(f"Board centers covered {coverage}/9 regions.")
    models = {"original": 0, "offset": 1, "affine": 2}
    if len(distances) >= 5:
        models["range"] = 3
        if coverage >= 6 or (coverage >= 5 and "board_id" in table.dtype.names
                             and len(np.unique(table["board_id"])) == 5):
            models.update(spatial_linear=5, spatial_quadratic=8)
    best = None
    regions = np.clip((xy * 3 / size).astype(int), 0, 2) @ np.array([1, 3])
    with (folder / "depth_validation.csv").open("w", newline="") as f:
        report = csv.writer(f)
        report.writerow(["model", "reference_mm", "median_absolute_error_mm", "p90_absolute_error_mm"])
        for name, count in models.items():
            predicted = z.copy()
            if count:
                try:
                    for distance in distances:
                        test = ref == distance
                        params = estimate(xy[~test], z[~test], size, ref[~test], count)
                        predicted[test] = apply_model(xy[test], z[test], size, params)
                    params = estimate(xy, z, size, ref, count)
                except ValueError:
                    continue
            errors = abs(predicted - ref)
            by_range = []
            for distance in distances:
                median, tail = np.percentile(errors[ref == distance], [50, 90])
                report.writerow([name, distance, median, tail])
                by_range.append(median)
            score = np.mean(by_range)
            regional = np.array([np.median(errors[regions == i]) for i in np.unique(regions)])
            print(f"{name}: mean of withheld distance median errors {score:.1f} mm")
            if not count:
                threshold = score * .9
                limits = np.maximum(regional * 1.15, regional + 5)
                range_limits = np.maximum(np.array(by_range)*1.15, np.array(by_range)+5)
            elif score < threshold and np.all(regional <= limits) and np.all(by_range <= range_limits):
                best = name, params
                threshold = score * .95
    out = folder / "depth_correction.npz"
    if best is None:
        print("No correction passed validation. Keep the original depth estimates.")
        return
    name, coeff = best
    np.savez(out, source=identity(calibration), coeff=coeff, model=name,
             bounds=[z.min(), z.max()], hull=cv2.convexHull(xy.astype(np.float32)))
    print(f"Selected {name}. Saved {out}")
