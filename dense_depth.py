"""Optional reduced-resolution StereoSGBM preview for the mirror rig."""
import cv2
import numpy as np

from mirrors import vertical_basis


def colorize_depth(depth, valid):
    """Stretch this frame's usable depths from red through green to blue."""
    mask = valid & np.isfinite(depth) & (depth > 0)
    hsv = np.zeros((*depth.shape, 3), dtype=np.uint8)
    values = depth[mask]
    if not values.size:
        return hsv

    # Keep a few extreme disparities from washing out the rest of the scene.
    near, far = np.percentile(values, [2, 98])
    if near == far:
        near, far = values.min(), values.max()
    if near == far:
        hsv[mask] = (60, 255, 255)
    else:
        fraction = np.clip((values - near) / (far - near), 0, 1)
        hsv[mask, 0] = np.rint(120 * fraction)
        hsv[mask, 1:] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def heatmap(left, right, cal):
    size = left.shape[:2][::-1]
    K1, D1, K2, D2, R, T = (cal[k] for k in ("K1", "D1", "K2", "D2", "R", "T"))
    r1, r2, p1, p2, *_ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY)
    scale = min(1., 800 / max(size))
    dims = tuple(round(v * scale) for v in size)
    if dims[0] < 96:
        raise ValueError("Image too narrow for dense stereo")

    def remap(frame, K, D, r, p):
        projection = p[:, :3].copy()
        projection[:2] *= scale
        x, y = cv2.initUndistortRectifyMap(K, D, r, projection, dims, cv2.CV_32FC1)
        if frame is left and "vertical_coeff" in cal:
            # Move left pixels by -dy in the rectified image via inverse sampling.
            coords = np.column_stack((x.ravel(), y.ravel()))
            delta = vertical_basis(coords, size) @ cal["vertical_coeff"]
            col, row = np.meshgrid(np.arange(dims[0]), np.arange(dims[1]))
            row = (row + scale * delta.reshape(row.shape)).astype(np.float32)
            col = col.astype(np.float32)
            x, y = (cv2.remap(m, col, row, cv2.INTER_LINEAR, borderValue=-1) for m in (x, y))
        valid = (x >= 0) & (x < size[0]-1) & (y >= 0) & (y < size[1]-1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.remap(gray, x, y, cv2.INTER_LINEAR), valid

    a, valid = remap(left, K1, D1, r1, p1)
    b, visible = remap(right, K2, D2, r2, p2)
    span = min(192, (dims[0] // 48) * 16)

    def match(a, b, minimum):
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=span,
            blockSize=5, P1=200, P2=800, uniquenessRatio=12, speckleWindowSize=80,
            speckleRange=2, disp12MaxDiff=1)
        return matcher.compute(a, b).astype(np.float32) / 16

    d = match(a, b, 0)
    reverse = match(b, a, 1 - span)
    y, x = np.indices(d.shape)
    xr = np.rint(x - d).astype(int)
    valid &= (d >= 1) & (xr >= 0) & (xr < dims[0])
    xr = np.clip(xr, 0, dims[0]-1)
    valid &= visible[y, xr] & (reverse[y, xr] > -span) & (abs(d + reverse[y, xr]) <= 1)
    z = -scale * p2[0, 3] / np.maximum(d, 1)
    return colorize_depth(z, valid)
