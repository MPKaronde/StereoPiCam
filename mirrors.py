"""Coordinate conventions shared by calibration and depth estimation."""
import cv2
import numpy as np


def vertical_basis(xy, size):
    """Quadratic surface in normalized upright left crop coordinates."""
    x, y = (2 * xy / size - 1).T
    return np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))


def split_views(frame, trim, swap=False):
    """Rotate the entire frame, then discard trim pixels either side of center."""
    mid = frame.shape[1] // 2
    if frame.shape[1] % 2 or not 0 <= trim < mid:
        raise ValueError("Use an even image width and a nonnegative trim below half-width")
    upright = cv2.rotate(frame, cv2.ROTATE_180)
    views = upright[:, :mid - trim], upright[:, mid + trim:]
    return views[::-1] if swap else views
