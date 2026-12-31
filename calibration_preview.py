"""Local calibration preview using the camera's secondary stream."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from threading import Thread

import cv2

from test_shot import SENSOR_SIZE
from mirrors import upright_view


class PreviewHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            mime = "text/html"
            data = b"""<title>StereoPiCam</title><body style="background:#111">
            <img style="width:100%;height:95vh;object-fit:contain" src="/stream">"""
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last = None
            try:
                cond = self.server.condition
                while True:
                    with cond:
                        if not cond.wait_for(lambda: self.server.jpeg is not last, timeout=15):
                            return
                        last = self.server.jpeg
                        if last is None:
                            return
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + last + b"\r\n")
            except OSError:
                pass
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(data)


@contextmanager
def live_preview(mode, trim, *, full=False):
    if not mode:
        yield None
        return
    if mode == "monitor":
        if not os.getenv("DISPLAY"):
            raise SystemExit("Set DISPLAY to the Pi desktop display or use --live web")
    else:
        from threading import Condition
        server = ThreadingHTTPServer(("127.0.0.1", 8080), PreviewHandler)
        server.condition = Condition()
        server.jpeg = None
        Thread(target=server.serve_forever, daemon=True).start()
        print("Preview at http://127.0.0.1:8080", flush=True)

    def show(camera, message=None, stage=None, *, target=None, height=None, swap=False):
        yuv = camera.capture_array("lores")
        frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        if height is not None:
            height = round(height * frame.shape[0] / SENSOR_SIZE[1])
        view = upright_view(frame, frame.shape[0] if full else height)
        h, w = view.shape[:2]
        margin = round(w * (SENSOR_SIZE[0] // 20 if trim is None else trim) / SENSOR_SIZE[0])
        if stage:
            width = max(1, w // 2 - margin)
            left, right = view[:, :width], view[:, -width:]
            if stage == "stereo":
                if swap:
                    left, right = right, left
                if target is not None:
                    # Show both crops without obscuring the printed pattern.
                    for half in (left, right):
                        for i in (1, 2):
                            cv2.line(half, (width*i//3, 0), (width*i//3, h), (110, 110, 110), 1)
                            cv2.line(half, (0, h*i//3), (width, h*i//3), (110, 110, 110), 1)
                    x, y = target
                    cv2.circle(left, (int(x*width), int(y*h)), 10, (0, 255, 255), 2)
                view = cv2.hconcat([left, right])
            else:
                view = left if stage == "left" else right
        elif message:
            for x in (w // 2 - margin, w // 2 + margin):
                cv2.line(view, (x, 0), (x, h), (0, 0, 255), 2)
        if message:
            view = cv2.copyMakeBorder(view, 40, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(view, message, (8, 28), 0, .7, (0, 255, 255), 2)
        if mode == "monitor":
            cv2.imshow("Mirror calibration", view)
            cv2.waitKey(1)
        else:
            jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            with server.condition:
                server.jpeg = jpeg
                server.condition.notify_all()

    try:
        yield show
    finally:
        if mode == "monitor":
            cv2.destroyAllWindows()
        else:
            with server.condition:
                server.jpeg = None
                server.condition.notify_all()
            server.shutdown()
            server.server_close()
