"""Local-only dual-camera viewer. Uses the system Python and OpenSSH."""

import argparse
from collections import deque
from dataclasses import dataclass, field
import http.server
import json
import pathlib
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import webbrowser

from cameras import FPS, FRAME_HEADER, HEIGHT, STREAM_SIGNATURE, WIDTH

ROOT = pathlib.Path(__file__).resolve().parent
stop_requested = threading.Event()
frame_available = threading.Condition()
session_path = "/" + secrets.token_urlsafe(18) + "/"


@dataclass
class CameraFeed:
    """Keep the latest JPEG and its arrival history together for one camera."""

    latest_image: bytes = b""
    frame_count: int = 0
    arrivals: deque = field(default_factory=lambda: deque(maxlen=FPS))

    def publish(self, image):
        """Store a complete frame and wake browsers waiting for an update."""
        with frame_available:
            self.latest_image = image
            self.frame_count += 1
            self.arrivals.append(time.monotonic())
            frame_available.notify_all()

    def status(self, now):
        """Estimate the received frame rate over the most recent arrivals."""
        age = now - self.arrivals[-1] if self.arrivals else None
        fps = 0
        if len(self.arrivals) > 1 and age < 2:
            elapsed = max(0.001, self.arrivals[-1] - self.arrivals[0])
            fps = (len(self.arrivals) - 1) / elapsed
        return {"frames": self.frame_count, "fps": round(fps, 1), "age": age}


feeds = [CameraFeed(), CameraFeed()]


def status():
    """Read both feeds at the same instant for the browser's status display."""
    with frame_available:
        now = time.monotonic()
        return [feed.status(now) for feed in feeds]


class ViewerHandler(http.server.BaseHTTPRequestHandler):
    """Serve the viewer page, camera feeds and controls on the Mac."""

    def log_message(self, *args):
        """Suppress routine HTTP logs so camera messages stay visible in Terminal."""
        pass

    def handle(self):
        """Process a browser connection and ignore disconnects and timeouts."""
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def send(self, content_type, data):
        """Send a single uncached response with its content type and byte count."""
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        """Stop the viewer only when the session path and stop header match."""
        if self.path != session_path + "stop" or self.headers.get("X-Viewer") != "stop":
            return self.send_error(403)
        self.send("text/plain", b"stopped")
        stop_requested.set()

    def do_GET(self):
        """Route a request to the page, frame statistics or one camera stream."""
        if not self.path.startswith(session_path):
            return self.send_error(404)
        resource = self.path[len(session_path) :]
        if resource == "":
            return self.send("text/html; charset=utf-8", self.server.page)
        if resource == "stats":
            return self.send("application/json", json.dumps(status()).encode())
        if resource not in ["0.mjpg", "1.mjpg"]:
            return self.send_error(404)
        self.stream_camera(int(resource[0]))

    def stream_camera(self, camera_id):
        """Keep one HTTP response open and send each new JPEG to the browser."""
        self.connection.settimeout(5)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=camframe")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        feed = feeds[camera_id]
        last_sent_count = 0
        while not stop_requested.is_set():
            with frame_available:
                # Wake when a new frame arrives. Slow browsers skip older frames.
                while feed.frame_count == last_sent_count and not stop_requested.is_set():
                    frame_available.wait(timeout=1)
                if stop_requested.is_set():
                    break
                last_sent_count = feed.frame_count
                image = feed.latest_image
            self.wfile.write(
                b"--camframe\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                % len(image)
                + image
                + b"\r\n"
            )


def receive_frames(ssh_output):
    """Publish only complete JPEGs, keeping just the newest frame per camera."""
    try:
        signature = ssh_output.read(len(STREAM_SIGNATURE))
        if signature != STREAM_SIGNATURE:
            print("No video session. See the SSH or Pi message above.", flush=True)
            return
        print("Connected to benpi. Starting cameras 0 and 1.", flush=True)
        while not stop_requested.is_set():
            # Both cameras share one SSH connection. The header identifies the
            # camera and tells us exactly how many bytes to read for this JPEG.
            header = ssh_output.read(FRAME_HEADER.size)
            if len(header) != FRAME_HEADER.size:
                break
            camera_id, size = FRAME_HEADER.unpack(header)
            if camera_id > 1 or not 4 <= size <= 8_000_000:
                raise ValueError("Invalid video header")
            image = ssh_output.read(size)
            if len(image) != size:
                break
            if not (image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9")):
                continue
            feed = feeds[camera_id]
            feed.publish(image)
            if feed.frame_count == 1:
                print(f"Camera {camera_id} is live.", flush=True)
    finally:
        stop_requested.set()


def parse_options(argv=None):
    """Read the browser and SSH login options from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--batch", action="store_true", help="Disable SSH prompts")
    return parser.parse_args(argv)


def ssh_command(options):
    """Build the SSH command that runs cameras.py on the Pi without saving a file."""
    args = [
        "/usr/bin/ssh",
        "-T",
        "-o",
        "ServerAliveInterval=8",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ClearAllForwardings=yes",
    ]
    ssh_socket = pathlib.Path.home() / ".ssh/benpi-camera"
    if ssh_socket.is_socket():
        args += ["-S", str(ssh_socket)]
    if options.batch:
        args += ["-o", "BatchMode=yes"]
    script = (ROOT / "cameras.py").read_text()
    script += "\nstream()\n"
    return args + ["benpi", "python3 -u -c " + shlex.quote(script)]


def close_stream(ssh_process):
    """Close the SSH input first so the Pi can release its cameras cleanly."""
    ssh_process.stdin.close()
    try:
        ssh_process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        ssh_process.terminate()
        try:
            ssh_process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            ssh_process.kill()
            ssh_process.wait()


def run_viewer(server, options):
    """Start SSH and HTTP, open the viewer after the first frame and clean up on exit."""
    url = f"http://127.0.0.1:{server.server_port}{session_path}"
    print("Connecting to benpi. Enter your Pi password if prompted.", flush=True)
    ssh_process = subprocess.Popen(
        ssh_command(options), stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=receive_frames, args=(ssh_process.stdout,), daemon=True).start()
    try:
        # Wait for the first image before opening the browser.
        with frame_available:
            while not any(feed.frame_count for feed in feeds) and not stop_requested.is_set():
                frame_available.wait(timeout=0.5)
        if not any(feed.frame_count for feed in feeds):
            print("No frames received. Check SSH and close any other camera apps.")
            return 1
        print("Viewer:", url, flush=True)
        if not options.no_browser:
            webbrowser.open(url)
        stop_requested.wait()
        return 0
    finally:
        stop_requested.set()
        close_stream(ssh_process)
        server.shutdown()


def main():
    """Prepare the page and start the viewer on an available local port."""
    options = parse_options()
    geometry = f"{WIDTH} × {HEIGHT}"
    page = (ROOT / "index.html").read_text()
    page = page.replace("__GEOMETRY__", geometry).replace("__TARGET__", str(FPS))

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop_requested.set())

    # Let macOS pick a free port. Only this Mac can access the viewer.
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), ViewerHandler) as server:
        server.page = page.encode()
        return run_viewer(server, options)


if __name__ == "__main__":
    sys.exit(main())
