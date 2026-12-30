# StereoPiCam development guide

## Project scope

Keep the basic workflow usable on Raspberry Pi OS with one Camera Module 3 and two reflected views. The user-facing commands and calibration procedure live in [README.md](README.md). Update those examples when changing flags, defaults, dependencies, or capture settings.

- `calibration.py` reads raw mirror images, detects checkerboard corners, fits each camera, and runs stereo calibration with fixed intrinsics.
- `stereo_vision.py` handles Pi capture, file replay, sparse depth estimation, and annotation. Keep Picamera2 and libcamera imports inside the capture path so saved images work on development machines.
- `Hardware/` contains physical design assets. Use measured calibration for geometry. The CAD dimensions are useful for a baseline sanity check.

## Geometry and data contracts

- The 65% enclosure uses `BOTTOM_CROP` in `mirrors.py` to hide the bottom 20% after rotation. Keep raw sequence frames intact. The stored `size` height controls the crop on replay. Bottom cropping preserves the upright pixel origin.

- Capture a single raw 4608 x 2592 still with manual focus via `test_shot.capture_frame`. Keep the raw file unchanged. Focus and camera identity are not recorded.
- Use `mirrors.split_views` for calibration and inference. Rotate 180 degrees before splitting and trimming the seam. Fit intrinsics in full-frame coordinates and translate the principal point into each crop. Calibration determines whether the upright halves need swapping to get left-first order.
- Defaults are `--board 9 6 --square_size 20` (10 × 7 squares). Board dimensions are inner corners in column, row order. Square size, translation, baseline, and depth use millimeters. Preserve the `--square_size` spelling.
- The NumPy archive contains `size` in width, height order, `K1`, `D1`, `K2`, `D2`, `R`, and `T`. Mirror archives also store `raw_size`, `trim`, and `swap`. Older archives are for file replay only. Keep the writer and reader compatible. Document any required recalibration.
- Rectify matched points for disparity and use upright cropped left-view coordinates for markers and CSV. The current horizontal model assumes positive left-minus-right disparity and zero disparity at infinity. Require at least 1 px disparity. Legacy vertical tolerance is 1.5 px. Joint archives can include `vertical_limit` and `vertical_coeff` for signed left-minus-right residuals.
- `calibration_sequence.py --precise --retry --joint` uses SciPy, compares fits on withheld stereo poses and preserves the ordinary archive. Keep camera imports optional on replay. `--points` limits labels only. Keep CSV and markers independent of label collisions.
- Keep the display optional for SSH users. `--output` saves an annotated preview. `--save-pair` saves the full stereo input without loading calibration.

## Verification

Run both help commands from the repo root. Use the local Python interpreter with NumPy and OpenCV installed. On Windows the existing environment uses `.venv\Scripts\python.exe`.

```bash
python3 calibration.py --help
python3 stereo_vision.py --help
```

There are no checked-in test frames. For geometry changes, use synthetic or recorded pairs in a temporary directory. Avoid overwriting a user's calibration. With a 600 px focal length, 60 mm horizontal baseline, and 36 px disparity, expected rectified depth is 1000 mm. Check the sign, units, original pixel coordinates, and annotation placement. Exercise blank images and a resolution mismatch too.

For Pi changes, verify camera 0 enumerates, capture both reflections in one shot, check left/right order, and test the desktop window and headless output. Compare measured depths against known distances at the center and edges. Report which checks ran on actual hardware and which were simulated.

For future manufacturing-error work, record per-pair reprojection errors, vertical residuals after rectification, and measured depth errors across the field before changing the distortion model. Keep rig-specific calibration files and captured images separate from source changes.
