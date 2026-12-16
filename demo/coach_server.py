"""Live demo server: python -m demo.coach_server  (from the repo root), then open http://localhost:8000

Options: --port 8000 --device cpu|mps --pose-model models/pose_landmarker_lite.task
"""

import argparse
import json
import os
import struct
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
ENGINE = None


def decode_frames(body):
    """Body = [u32 header length][JSON header][u32 len][jpeg] ... (sent by app.js)."""
    n = struct.unpack("<I", body[:4])[0]
    header = json.loads(body[4:4 + n])
    pos, frames = 4 + n, []
    while pos < len(body):
        size = struct.unpack("<I", body[pos:pos + 4])[0]
        img = cv2.imdecode(np.frombuffer(body[pos + 4:pos + 4 + size], np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
        pos += 4 + size
    return header, frames


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def log_message(self, fmt, *args):
        line = str(args[0]) if args else ""
        if "/api/" in line and "/api/check" not in line:  # the framing check runs ~3x/s
            super().log_message(fmt, *args)

    def _json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _guard(self, fn):
        from demo.coach_engine import DemoError
        try:
            self._json(fn())
        except DemoError as e:
            self._json({"error": str(e)}, 422)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": f"Something went wrong on our side ({type(e).__name__}). Please try again."}, 500)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/reference":
            stroke = parse_qs(url.query).get("stroke", ["Service flat"])[0]
            return self._guard(lambda: ENGINE.reference(stroke))
        return super().do_GET()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        path = urlparse(self.path).path
        if path == "/api/check":  # one JPEG (record-screen framing hint)
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
            return self._guard(lambda: ENGINE.check(img))
        if path == "/api/pose":
            def run():
                header, frames = decode_frames(body)
                return ENGINE.pose(frames, header["timestamps"][:len(frames)])
            return self._guard(run)
        data = json.loads(body or b"{}")
        if path == "/api/classify":
            return self._guard(lambda: ENGINE.classify(data["session"]))
        if path == "/api/coach":
            return self._guard(lambda: ENGINE.coach(data["session"], data["family"]))
        self._json({"error": "not found"}, 404)


def main():
    global ENGINE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--pose-model", default="models/pose_landmarker_lite.task")
    args = p.parse_args()
    os.chdir(ROOT)  # Part C reads results/*.csv relative to the repo root
    from demo.coach_engine import CoachEngine
    pose = Path(args.pose_model)
    if not pose.exists():
        alt = Path(os.environ.get("TENNIS_DATA_ROOT", "")) / "models" / "pose_landmarker_lite.task"
        pose = alt if alt.exists() else pose
    if not pose.exists():
        raise SystemExit(f"Pose model not found: {args.pose_model} (copy pose_landmarker_lite.task there)")
    ENGINE = CoachEngine(pose, args.device)
    print("Loading the classifier ...")
    from models.predict import predict
    predict(np.zeros((40, 23, 3), np.float32) + np.random.rand(40, 23, 3).astype(np.float32), 18.0,
            device=args.device)  # warm-up, also checks the 6 checkpoints
    print(f"AI Tennis Coach demo ready: http://localhost:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
