"""Coordinate conventions shared by calibration and depth estimation."""
import cv2
import numpy as np

# Temporary clearance for the plastic lip on the 65% enclosure.
BOTTOM_CROP = 0.20


def upright_view(frame, height=None):
    """Keep the top of the upright field without rescaling or shifting its origin."""
    if height is None:
        height = round(frame.shape[0] * (1 - BOTTOM_CROP))
    if not 0 < height <= frame.shape[0]:
        raise ValueError("Invalid upright crop height")
    return cv2.rotate(frame[-height:], cv2.ROTATE_180)


def vertical_basis(xy, size):
    """Quadratic surface in normalized upright left crop coordinates."""
    x, y = (2 * xy / size - 1).T
    return np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))


def split_views(frame, trim, swap=False, *, height=None):
    """Remove the upright bottom obstruction and trim the center seam."""
    mid = frame.shape[1] // 2
    if frame.shape[1] % 2 or not 0 <= trim < mid:
        raise ValueError("Use an even image width and a nonnegative trim below half-width")
    upright = upright_view(frame, height)
    views = upright[:, :mid - trim], upright[:, mid + trim:]
    return views[::-1] if swap else views
