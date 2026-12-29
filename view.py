"""Stream the entire upright mirror view over the calibration web interface."""
from calibration_preview import live_preview
from test_shot import open_camera


def main():
    try:
        with live_preview("web", None) as show, open_camera(preview=True) as camera:
            print("Streaming full view. Press Ctrl+C to stop.", flush=True)
            while True:
                show(camera)
    except KeyboardInterrupt:
        print("Preview stopped.")


if __name__ == "__main__":
    main()
