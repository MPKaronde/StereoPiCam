# StereoPiCam development guide

## Project scope

Keep the basic workflow usable on Raspberry Pi OS with two Camera Module 3 cameras. The user-facing commands and calibration procedure live in [README.md](README.md). Update those examples when changing flags, defaults, dependencies, or capture settings.

- `calibration.py` reads side-by-side images, detects checkerboard corners, fits each camera, and runs stereo calibration with fixed intrinsics.
- `stereo_vision.py` handles Pi capture, file replay, sparse depth estimation, and annotation. Keep Picamera2 and libcamera imports inside the capture path so saved images work on development machines.
- `Hardware/` contains physical design assets. Use measured calibration for geometry. The CAD dimensions are useful for a baseline sanity check.

## Geometry and data contracts

- Keep stereo inputs left-first, equal width, and at the same per-camera resolution. Camera 0 defaults to left. `--swap` reverses live camera order only.
- Keep capture settings consistent for board collection and inference. Both use `capture_pair` with manual focus. Calibration files do not record focus, crop, or camera identity.
- Defaults are `--board 9 6 --square_size 20` (10 × 7 squares). Board dimensions are inner corners in column, row order. Square size, translation, baseline, and depth use millimeters. Preserve the `--square_size` spelling.
- The NumPy archive contains `size` in width, height order, `K1`, `D1`, `K2`, `D2`, `R`, and `T`. Keep the writer and reader compatible. Document any required recalibration.
- Rectify matched points for disparity and use original left-image coordinates for markers and CSV. The current horizontal model assumes positive left-minus-right disparity and zero disparity at infinity. Current gates allow at most 1.5 px vertical mismatch and require at least 1 px disparity.
- Keep the display optional for SSH users. `--output` saves an annotated preview. `--save-pair` saves the full stereo input without loading calibration.

## Verification

Run both help commands from the repo root. Use the local Python interpreter with NumPy and OpenCV installed. On Windows the existing environment uses `.venv\Scripts\python.exe`.

```bash
python3 calibration.py --help
python3 stereo_vision.py --help
```

There are no checked-in test frames. For geometry changes, use synthetic or recorded pairs in a temporary directory. Avoid overwriting a user's calibration. With a 600 px focal length, 60 mm horizontal baseline, and 36 px disparity, expected rectified depth is 1000 mm. Check the sign, units, original pixel coordinates, and annotation placement. Exercise blank images and a resolution mismatch too.

For Pi changes, verify both cameras enumerate, capture a pair, check left/right order, and test the desktop window and headless output. Compare measured depths against known distances at the center and edges. Report which checks ran on actual hardware and which were simulated.

For future manufacturing-error work, record per-pair reprojection errors, vertical residuals after rectification, and measured depth errors across the field before changing the distortion model. Keep rig-specific calibration files and captured images separate from source changes.
