# StereoPiCam

Estimate depth at selected points in a scene using one Raspberry Pi Camera Module 3 and a stereo mirror assembly. After calibration, run `python3 stereo_vision.py` to capture one stereo pair and display the left image with depth-colored markers and up to 50 labels in millimeters. Press any key in the window to close it.

## Set up the Raspberry Pi

Use Raspberry Pi OS and a Pi with a camera connector. Secure the camera and mirrors and keep the mount rigid. The [Hardware](Hardware/) directory contains the enclosure models and dimension drawing.

Run these commands from the repository root using the system Python on the Pi.

```bash
sudo apt update
sudo apt install python3-picamera2 python3-opencv python3-numpy
python3 -c 'from picamera2 import Picamera2; print(Picamera2.global_camera_info())'
```

Check that camera 0 appears before capturing. If you use a virtual environment on the Pi, create it with `--system-site-packages` so it can access the OS camera libraries. A Windows virtual environment cannot be reused on the Pi.

## Check mirror coverage

For a continuous view while adjusting the enclosure, connect from your computer with `ssh -L 8080:127.0.0.1:8080 pi@pi`. On the Pi run `python3 view.py` from the project root, then open [the live view](http://127.0.0.1:8080/) on your computer. The upright preview hides the bottom 20% to exclude the plastic lip on the 65% enclosure. Use `python3 view.py --full` to inspect all edges. Press Ctrl+C in SSH to release the camera.

Run `python3 test_shot.py` for an upright cropped preview saved as `test.png`. Use `python3 test_shot.py --raw` for a full sensor frame suitable for replay.

**Changing enclosures requires fresh calibration shots.** Calibration and depth processing use the same bottom crop on both reflections. The retained height is 2074 of 2592 pixels at full resolution and 461 of 576 in the live preview. The center seam trim is separate. Calibration sequences and `--save-pair` keep full raw images so the crop can be changed later. Adjust `BOTTOM_CROP` in `mirrors.py` and refit with `--retry` using shots from the same enclosure. Stereo vision honors the height stored in each archive, including older full-height calibrations.

## Automatic calibration

Run `python3 calibration_sequence.py` for the default 10 × 7 checkerboard with 20 mm squares. Once the camera starts, you have 5 seconds to get in position. The script captures 20 shots spaced 3 seconds apart. Move the board after each capture message and hold it still for the next shot.

The script saves timestamped raw PNGs in `calibration/` and passes only the current run to `calibration.py`. It updates `crops.png` and, on success, `calibration.npz` in the working directory. To retry with a different trim, use the manual calibration command below with the timestamp prefix of that run.

### Live preview over SSH

From your computer, connect with port forwarding (replace `pi` with the Pi hostname or IP as needed).

```bash
ssh -L 8080:127.0.0.1:8080 pi@pi
cd ~/Documents/StereoPiCam
python3 calibration_sequence.py --live web --shots 50 --interval 3
```

This example takes about 2 minutes 32 seconds from Enter to the last shot. All capture modes accept `--shots` (minimum 3, default 20) and `--interval` (positive seconds, decimals allowed, default 3). The initial delay stays at 5 seconds. Retry processes all saved shots from the latest sequence.

Open [the preview](http://127.0.0.1:8080/) on your computer. The server listens only on Pi loopback. Keep both reflections of the board outside the central strip between the red lines. Press Enter in SSH to begin the five-second countdown. The live preview closes after capture. The saved full-resolution frames contain no overlays. Preview speed and shot timing depend on camera and storage throughput.

For a monitor plugged into the Pi, log into the Pi desktop as the same user. From SSH run `DISPLAY=:0 python3 calibration_sequence.py --live monitor` if that desktop uses X display `:0`. If Qt cannot connect, use web mode and open the same URL in the Pi desktop browser. Both modes accept Enter from SSH. Ctrl+C stops capture.

### Three-stage mirror calibration

With the SSH tunnel above open, run

```bash
python3 calibration_sequence.py --precise --live web
```

Open [the preview](http://127.0.0.1:8080/). Press Enter **in SSH before each stage**. Each starts with a five-second delay and captures 25 frames at three-second intervals. The preview shows the stage, upcoming shot number and countdown. Use `--shots 15` for 15 per stage, or adjust `--interval`. Without live preview the stages advance automatically.

1. **Left** shows just the upright left crop. Fill different areas of that reflection with the board, including the edges. Keep the board sharp and the white border visible.
2. **Right** repeats this for the upright right crop. The board can be completely outside the inactive reflection during either single-side stage.
3. **Stereo** shows both crops side by side. Keep the entire board in both views and vary distance and tilt.

The stage names refer to upright image halves before automatic camera ordering. All 75 full-resolution frames are saved under `calibration/precise_<timestamp>/`. After capture, the script fits each side from its own shots, then holds those intrinsics fixed while fitting the stereo geometry. Check the run's `debug/` folder for detections. Success replaces `calibration.npz`. Back it up first to compare against the previous fit.

Use `python3 calibration_sequence.py --precise --retry` to refit the latest precise run. Repeat any custom `--trim` setting. Ordinary `--retry` still selects only ordinary runs.

### Reuse precise shots for a shared-lens fit

Install SciPy once on Raspberry Pi OS. Run from the project root with the same Python environment used for capture.

```bash
sudo apt install python3-scipy
python3 calibration_sequence.py --precise --retry --joint
```

This reads the latest `calibration/precise_*` folder without opening the camera. Use `--run-dir calibration/precise_YYYYMMDD_HHMMSS_ffffff` to select another precise run. Repeat any custom `--trim`. The input must contain the original `left_board*.png`, `right_board*.png` and `stereo_board*.png` files. At least three accepted frames per individual side and eight accepted stereo pairs are required. Omit `--retry` for a new collection.

The command writes **calibration_joint.npz** and **calibration_joint.csv** in the working directory. Repeating it replaces those files. The original `calibration.npz` and source images stay unchanged. The default for stereo vision remains `calibration.npz`, so explicitly select the new archive.

```bash
python3 stereo_vision.py --save-pair scene.png
python3 stereo_vision.py scene.png --output original.png > original.csv
python3 stereo_vision.py scene.png --calibration calibration_joint.npz --output joint.png --confidence > joint.csv
```

The joint fit shares focal lengths, principal point and distortion in full-sensor coordinates. It optimizes the relative mirror pose and board poses together. Every fourth accepted stereo shot is reserved for comparing the independent and shared fits. The saved fit excludes those shots. Check the validation rows in the CSV for vertical RMS, fraction of usable corners, and error in 3D horizontal checker spacing. Lower errors at comparable coverage are encouraging. These validation images influence model selection, so check absolute depth separately on a new measured target.

The script tries dropping unusually noisy training frames while keeping spatial coverage. It accepts a filtered fit only if validation vertical RMS improves without worse spacing error or coverage. The fit tests linear and quadratic corrections based on image row and a full two-dimensional quadratic surface. Each correction requires at least three validation poses, at least 10% overall improvement and no worse RMS on any validation pose. It leaves horizontal disparity unchanged. Joint vertical tolerance uses the training residuals and is bounded between 1.5 and 3 pixels. Older archives keep 1.5 pixels.

If the joint optimizer stops at 80 evaluations, compare another fit on the same saved images. This can take longer on the Pi. Each optimization gets its own evaluation budget. The optional output name also sets the CSV report name.

```bash
python3 calibration_sequence.py --precise --retry --joint --max-evals 400 --output trial.npz
python3 stereo_vision.py scene.png --calibration trial.npz --output trial.png
```

### Diagnose skipped shots

Run `python3 calibration_sequence.py --retry` to reprocess the latest timestamped sequence without using the camera. Check `calibration/debug/` for annotated JPEGs. Each shows both upright halves before automatic swapping. Red lines mark the seam crop. A retry refreshes the previews for that run.

- **No full grid** means the detector could not identify the complete pattern in that reflection. Check for 9 × 6 inner corners, a clear white border, sharp focus, and glare. Try moving closer if the board occupies only a small part of the frame.
- **Corners in trim** means the grid was detected but some corners fall in the excluded strip. If they look sharp, try `python3 calibration_sequence.py --retry --trim 100`. Avoid including the blurry seam.
- **OK** must appear on both sides for the shot to count. For manually selected frames add `--debug-dir calibration/debug` to the calibration command.

## 1. Capture checkerboard pairs manually

Print a checkerboard, mount it flat, and measure the edge of one printed square in millimeters. Count the **inner corner intersections** across and down. A board with 10 × 7 squares has 9 × 6 inner corners.

```bash
mkdir -p pairs
python3 stereo_vision.py --save-pair pairs/board01.png
```

Each shot contains both views. Aim for **20 to 25 usable shots**. Try five positions around the common field of view at several distances and tilts. Keep all corners away from the blurry center seam. Capture extra shots if the board is clipped or blurred.

To collect another 24 shots in Bash, reposition the board before pressing Enter and hold it still until capture finishes.

```bash
for i in {02..25}; do
    read -r -p "Press Enter to capture board$i "
    python3 stereo_vision.py --save-pair "pairs/board$i.png"
done
```

Vary distance, tilt, and position across the frame. Keep the entire checkerboard visible in both reflections, including a clear border. Avoid glare and motion blur. Both views come from the same exposure.

## 2. Calibrate

The default checkerboard has 10 columns × 7 rows of 20 mm squares (9 × 6 inner corners). In [Calib.io](https://calib.io/pages/camera-calibration-pattern-generator), use a 297 × 210 mm board for A4 landscape and print at 100% scale.

```bash
python3 calibration.py --preview crops.png pairs/board*.png
```

Inspect `crops.png` for two upright views of the first shot, shown in sensor order after rotation. Calibration rotates each raw image 180 degrees, splits at the midpoint and removes 5% of the full width from **each** side of the seam (230 px per side at full resolution). This is a starting estimate. If blur remains, rerun calibration with e.g. `--trim 300`. Use a smaller trim if useful board corners are being cut off. The original shots can be reused.

Calibration determines left/right order from the fitted horizontal translation and saves it with the crop. Compare the reported vertical RMS across shots. Large outliers merit inspection, especially if errors approach the 1.5 px vertical matching tolerance. Check poses and coverage if errors are consistently high.

If your printed squares differ, pass the measured edge length in millimeters with `--square_size`. Use `--board COLS ROWS` to change the inner corner counts.

[calibration.py](calibration.py) skips pairs where either view lacks a detected board and requires at least three usable pairs. It estimates intrinsics and distortion for each virtual view, then the rotation and translation between the cameras. This accounts for small mounting differences. The default output is `calibration.npz`. Use `--output rig.npz` to keep a separate calibration.

Check the reported baseline against the approximate expected separation of the virtual camera centers. The stereo RMS measures reprojection error in pixels. Lower is generally better, but validate depth separately with a textured target at several measured distances. An incorrect square size scales both baseline and depth even when RMS looks good.

## 3. Measure depth

```bash
# Capture and display one annotated image on the Pi desktop
python3 stereo_vision.py

# Capture over SSH and save the annotated preview without a display
python3 stereo_vision.py --output result.png

# Process a previously saved side-by-side scene with a named calibration
python3 stereo_vision.py scene.png --calibration rig.npz --output preview.png
```

To save an unannotated scene for replay, run `python3 stereo_vision.py --save-pair scene.png`. This mode exits immediately after saving and needs no calibration. File processing and calibration also work off the Pi with Python, NumPy, and OpenCV installed.

The matcher enhances local contrast and searches at full and half resolution. It requests up to 3,500 ORB features per view at each scale. Use `python3 stereo_vision.py --features 5000 --points 75 --output result.png` to search more features and allow more labels. More features increase processing time on the Pi. The label limit cannot create matches in a blank area.

ORB candidates are selected across a 6 × 6 grid so textured areas share the feature budget. The terminal reports counts for nine regions of the upright left image, combining both scales. Compare tracked and aligned counts. Many tracked points with few aligned points and a large signed median dy suggest local rectification error. A low initial feature count suggests little usable texture. The disparity column precedes local outlier filtering. Overlapping labels are skipped.

To compare sparse coverage on the same scene over SSH, capture once and replay twice.

```bash
python3 stereo_vision.py --save-pair scene.png
python3 stereo_vision.py scene.png --calibration trial.npz --output normal.png
python3 stereo_vision.py scene.png --calibration trial.npz --coverage --confidence --output coverage.png > coverage.csv
```

Experimental `--coverage` estimates vertical drift from other nearby cells. At least four cells must agree on the offset and two must also support the candidate disparity. Candidates beyond 25 px of vertical error are excluded. The archive tolerance still applies after correction. Regional median dy shows the original offset. Recovered points get lower confidence and can still be wrong on repetitive surfaces. Horizontal disparity, calibration files, checkerboard validation and dense maps are unchanged.

[stereo_vision.py](stereo_vision.py) prints CSV for every accepted point, including those without a label. The first two columns are pixel coordinates in the upright cropped left view, measured from its top-left corner, even when the preview is resized. The third is depth along the rectified camera's forward axis. Direct distance to an off-center point can be longer. Use `--confidence` to append a relative score from vertical alignment and local disparity agreement. It is a heuristic, not a probability. Strongly isolated disparity outliers in populated 40-pixel cells are suppressed.

Sparse markers use red below 500 mm, orange up to 1 m, yellow up to 1.5 m, green up to 2 m and blue beyond.

Add `--dense heatmap.png` alongside `--output joint.png` to save a rectified StereoSGBM heatmap. Each image gets its own continuous spectrum from red (near) through yellow, green and cyan to blue (far). The scale clips at the 2nd and 98th percentiles of valid depths to limit outlier effects. If those coincide, it uses the full valid range. A single depth appears green. Black indicates missing or inconsistent disparity. Colors are relative to each frame. Use the sparse CSV for comparisons in millimeters across images.

```csv
left_x_px,left_y_px,rectified_depth_mm
159.0,106.0,978.3
```

## Tape-distance calibration with ChArUco

Use this optional experiment after fitting the mirror geometry. It uses OpenCV's `aruco.CharucoDetector` and your existing archive, defaulting to `trial.npz`. The original checkerboard is still used for geometric calibration.

Print all five landscape A4 PDFs at **100% / actual size**. Verify a square measures 35 mm and the pattern measures 245 ? 175 mm. Mount the untrimmed sheets corner to corner on a flat rigid surface, with all headings upright. Allow 891 ? 630 mm (35.08 ? 24.80 inches).

| Left | Center | Right |
| --- | --- | --- |
| [1 Top left](misc/charuco_panel/1_top_left.pdf) | | [2 Top right](misc/charuco_panel/2_top_right.pdf) |
| | [3 Center](misc/charuco_panel/3_center.pdf) | |
| [4 Bottom left](misc/charuco_panel/4_bottom_left.pdf) | | [5 Bottom right](misc/charuco_panel/5_bottom_right.pdf) |

Each 7 ? 5 sheet uses 24.5 mm markers from DICT_4X4_100 starting at IDs 0, 18, 36, 54 and 72 respectively. Each has 24 inner corners. The CSV identifies each point by `board_id` and local `corner_id`. The original [single sheet](misc/charuco_7x5_35mm_A4.pdf) still works alone as sheet 1. Avoid duplicate sheets.

Keep the camera fixed. Mark a consistent tape origin on the enclosure and measure forward to the printed face. Keep that face parallel to the camera's frontal plane. When sliding the board sideways, keep its forward depth constant. A diagonal tape reading or turning the board toward the lens will introduce a false depth gradient. Corrected output estimates forward depth relative to this tape origin.

```bash
# From your computer
ssh -L 8080:127.0.0.1:8080 pi@pi
# On the Pi
cd ~/Documents/StereoPiCam
python3 depth_calibration.py --calibration trial.npz
```

Open [the live view](http://127.0.0.1:8080/). Aim sheet 3 at the yellow guide in the left view. The outer sheets can fall outside the frame at close range. The script prompts for 20, 30, 40, 60, 80, 100 and 120 inches. Press Enter in SSH once per placement. Hold still through the two-second delay. A failed detection repeats the prompt. Enter `s` to skip or `q` to finish early. Each sheet needs six valid corners shared between reflections across multiple rows and columns. One qualifying sheet is enough. The preview reports accepted sheet numbers and total corners. Watch the terminal for a summary after each shot. Use `--live monitor` for a Pi desktop.

For a more thorough run, collect nine board locations per distance. Fractional inches are supported.

```bash
python3 depth_calibration.py --calibration trial.npz --positions 9 --distances 24 36 48 60 72 96 118.11
```

Each run gets a new `depth_runs/<timestamp>/` directory with raw frames, `observations.csv` and a signed depth error map. Millimeters are used for all distance data (1 inch = 25.4 mm). Coordinates, disparities and vertical errors use pixels. Corner IDs allow a wider vertical check of 25 px for this experiment. Inspect the recorded residuals for poor alignment.

At least four distinct accepted distances trigger automatic fitting. The script holds out one entire distance at a time and writes `depth_validation.csv`. It tests offset and affine models, adds a quadratic range term at five distances, and tests spatial terms when sheet centers cover at least six of nine regions, or five regions with all five sheets represented across the run. A correction must improve mean per-distance median absolute error by more than 10% without increasing any sampled region or distance's median error by more than the larger of 5 mm and 15%. A more complex model must then improve the score a further 5%. Check the result at another measured distance before relying on it.

```bash
# Replace the example path with the folder printed at capture
RUN=depth_runs/your_timestamp
python3 depth_calibration.py --calibration trial.npz --fit "$RUN"
python3 stereo_vision.py --calibration trial.npz --coverage --correction "$RUN/depth_correction.npz" --output corrected.png
```

Refitting reads saved observations without the camera. Use the correction only if the fit reports success. It is bound to the original stereo archive and applies only to sparse scene measurements. It omits points outside the observed raw depth range and, for spatial models, outside the sampled convex hull. Recollect after changing calibration, optics or tape origin.

## Check depth accuracy

Use a fresh shot of the default 9 × 6 inner-corner board on a flat surface facing the rig. Keep the whole grid visible in both crops. Run this command once per position, changing the output filename to keep each preview.

```bash
python3 stereo_vision.py --check-board --output board-center.png
```

Slide the board left and right along the same plane without turning it toward the camera. Compare the median depths at each position, then repeat at a second measured distance. The three terminal summaries refer to thirds of the detected board. They include positive disparities of at least 1 px even when vertical error exceeds the normal label threshold. A tilt can create a real depth gradient. A repeatable bias with image position on a parallel plane warrants checking calibration coverage and mirror alignment.

Board mode uses detected corners directly. Normal scene mode refines ORB matches using subpixel optical flow and checks that tracking back returns within 0.75 px. This can reduce the number of labels. Both modes check that undistorted rays project back within 0.1 px of the observed points. Neither check guarantees accurate calibration.

## Capture settings and troubleshooting

- **Resolution and focus.** Capture uses a single 4608 x 2592 still at manual lens position 1.0, approximately one meter. Recalibrate after moving the mirrors or camera, changing focus, or changing capture settings. Old two-camera archives only support replay of their original side-by-side files. Make a fresh mirror calibration for live use.
- **No depth matches.** Try a well-lit, textured scene visible in both views. Blank walls, reflections, and repeating patterns can produce missing or false matches. Check camera order and calibration if the problem persists.
- **Tracking succeeds but zero pairs align.** Check the reported crop, baseline and archive date against the current enclosure. Few valid rectified pairs indicate rejected projections. A narrow signed vertical error range far from zero suggests systematic misalignment. Compare the counts before and after any vertical correction. Repeat on a fresh checkerboard shot with `--check-board` and the same `--calibration` file before changing tolerances.
- **Unexpected depths.** The script matches ORB features and checks that corresponding rectified points lie on nearly the same horizontal line. Depth equals focal length in pixels times baseline in millimeters divided by horizontal disparity in pixels. Small disparities make distant estimates sensitive to pixel errors. Individual matches can still be wrong.
- **Resolution error.** Use raw frames at the original calibration resolution. Do not manually rotate, crop or resize them.

Synthetic tests exercised calibration, depth estimation, and annotation. Physical camera capture, desktop display, and measurement accuracy still need verification on the assembled Pi rig.
