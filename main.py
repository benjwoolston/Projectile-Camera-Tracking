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
from statistics import median
import subprocess
import sys
import threading
import time
import webbrowser

from cameras import COLOUR_GAINS, EXPOSURE_US, GAIN, exposure_controls
from cameras import FPS, SYNC_FPS, FRAME_HEADER, HEIGHT, PREVIEW_SIZE, STREAM_SIGNATURE, WIDTH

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

    skipped: int = 0
    compared_intervals: int = 0
    settings: dict = field(default_factory=dict)

    def publish(self, image, settings):
        """Store a complete frame and wake browsers waiting for an update."""
        with frame_available:
            # Sensor time reveals gaps even if SSH delivers several frames together.
            previous_ns = self.settings.get("sensor_ns")
            current_ns = settings.get("sensor_ns")
            sensor_fps = self.settings.get("sensor_fps")
            if previous_ns and current_ns and current_ns > previous_ns and sensor_fps:
                periods = (current_ns - previous_ns) * sensor_fps / 1e9
                self.skipped += max(0, round(periods) - 1)
                self.compared_intervals += 1
            self.settings = settings
            self.latest_image = image
            self.frame_count += 1
            self.arrivals.append((time.monotonic(), len(image)))
            frame_available.notify_all()

    def status(self, now):
        """Estimate the received frame rate over the most recent arrivals."""
        age = now - self.arrivals[-1][0] if self.arrivals else None
        fps = mb_per_s = 0
        if len(self.arrivals) > 1 and age < 2:
            start, first_size = self.arrivals[0]
            elapsed = max(0.001, self.arrivals[-1][0] - start)
            fps = (len(self.arrivals) - 1) / elapsed
            # The first packet arrived at the start of the measured interval.
            payload = sum(size for _, size in self.arrivals) - first_size
            mb_per_s = payload / elapsed / 1_000_000
        return {
            "frames": self.frame_count,
            "fps": round(fps, 1),
            "age": age,
            "mb_per_s": round(mb_per_s, 2),
            "skipped": self.skipped if self.compared_intervals else None,
            **self.settings,
        }


feeds = [CameraFeed(), CameraFeed()]


def status(pairs=None):
    """Read both feeds at the same instant for the browser's status display."""
    with frame_available:
        now = time.monotonic()
        return {
            "cameras": [feed.status(now) for feed in feeds],
            "pairs": pairs.status(now) if pairs else None,
        }


MIN_LIMIT_US = 25
DEFAULT_LIMIT_US = 75
MAX_LIMIT_US = 200


class StereoPairs:
    """Match ordered streams once per frame, keeping only the latest accepted JPEG pair."""

    def __init__(self):
        """Keep small queues for uneven delivery over SSH."""
        self.pending = [deque(), deque()]
        self.set_limit(DEFAULT_LIMIT_US)

    def set_limit(self, limit_us):
        """Start fresh statistics at a new threshold without losing queued frames."""
        if type(limit_us) is not int or not MIN_LIMIT_US <= limit_us <= MAX_LIMIT_US:
            raise ValueError("Invalid pairing threshold")
        if getattr(self, "limit_us", None) == limit_us:
            return
        self.limit_us = limit_us
        self.latest = None
        self.accepted = 0
        self.rejected = 0
        self.unmatched = [0, 0]
        self.recent = deque()

    def expire(self, now):
        """Bound memory during a stall and keep one second of accepted timing samples."""
        for camera_id, queue in enumerate(self.pending):
            while queue and (len(queue) > 16 or now - queue[0][2] > 0.25):
                queue.popleft()
                self.unmatched[camera_id] += 1
        while self.recent and now - self.recent[0][0] >= 1:
            self.recent.popleft()

    def add(self, camera_id, sensor_ns, image, now):
        """Compare sensor times in nanoseconds. Arrival time only controls expiry and rate."""
        self.expire(now)
        if not sensor_ns:
            self.unmatched[camera_id] += 1
            return
        self.pending[camera_id].append((sensor_ns, image, now))
        left, right = self.pending
        while left and right:
            delta_ns = right[0][0] - left[0][0]
            if abs(delta_ns) <= self.limit_us * 1000:
                self.latest = (left.popleft(), right.popleft())
                self.accepted += 1
                self.recent.append((now, abs(delta_ns) / 1000))
            elif abs(delta_ns) < 500_000_000 / SYNC_FPS:
                # Same nominal frame period, but too far apart to use.
                left.popleft()
                right.popleft()
                self.rejected += 1
            else:
                # A partner is missing. Preserve the newer frame for the next match.
                older = 0 if delta_ns > 0 else 1
                self.pending[older].popleft()
                self.unmatched[older] += 1
        self.expire(now)

    def status(self, now):
        """Report recent absolute skew and totals at the current threshold, excluding pending frames."""
        self.expire(now)
        skews = [skew for _, skew in self.recent]
        resolved = 2 * (self.accepted + self.rejected) + sum(self.unmatched)
        return {
            "limit": self.limit_us,
            "rate": len(skews),
            "latest": skews[-1] if skews else None,
            "median": median(skews) if skews else None,
            "maximum": max(skews, default=None),
            "accepted": self.accepted,
            "rejected": self.rejected,
            "unmatched": list(self.unmatched),
            "percent": 200 * self.accepted / resolved if resolved else None,
        }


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
        """Accept only the local viewer's stop, pairing and camera control requests."""
        action = self.headers.get("X-Viewer")
        if action not in ("controls", "threshold", "stop") or self.path != session_path + action:
            return self.send_error(403)
        if action == "stop":
            self.send("text/plain", b"stopped")
            stop_requested.set()
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 256:
                return self.send_error(400)
            settings = json.loads(self.rfile.read(length))
            if action == "threshold":
                if self.server.pairs is None:
                    return self.send_error(409)
                with frame_available:
                    self.server.pairs.set_limit(settings)
                return self.send("text/plain", b"updated")
            exposure_controls(**settings)
        except (TypeError, ValueError):
            return self.send_error(400)

        try:
            with self.server.control_lock:
                self.server.control_pipe.write(json.dumps(settings).encode() + b"\n")
                self.server.control_pipe.flush()
                self.server.settings = settings
        except (OSError, ValueError):
            return self.send_error(503)
        self.send("text/plain", b"sent")

    def do_GET(self):
        """Route a request to the page, frame statistics or one camera stream."""
        if not self.path.startswith(session_path):
            return self.send_error(404)
        resource = self.path[len(session_path) :]
        if resource == "":
            settings = json.dumps(self.server.settings).encode()
            page = self.server.page.replace(b"__CONTROLS__", settings)
            return self.send("text/html; charset=utf-8", page)
        if resource == "stats":
            return self.send("application/json", json.dumps(status(self.server.pairs)).encode())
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


def receive_frames(ssh_output, pairs=None):
    """Publish only complete JPEGs, keeping just the newest frame per camera."""
    try:
        signature = ssh_output.read(len(STREAM_SIGNATURE))
        if signature != STREAM_SIGNATURE:
            print("No video session. See the SSH or Pi message above.", flush=True)
            return
        print("Connected to benpi. Receiving both camera streams.", flush=True)
        while not stop_requested.is_set():
            # Both cameras share one SSH connection. The header identifies the
            # camera and tells us exactly how many bytes to read for this JPEG.
            header = ssh_output.read(FRAME_HEADER.size)
            if len(header) != FRAME_HEADER.size:
                break
            (camera_id, size, sensor_ns, duration_us, exposure, focus,
             gain, red, blue) = FRAME_HEADER.unpack(header)
            if camera_id > 1 or not 4 <= size <= 8_000_000:
                raise ValueError("Invalid video header")
            image = ssh_output.read(size)
            if len(image) != size:
                break
            if not (image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9")):
                continue
            feed = feeds[camera_id]
            feed.publish(image, {
                "sensor_fps": 1_000_000 / duration_us if duration_us else None,
                "sensor_ns": sensor_ns or None,
                "exposure_us": exposure or None,
                "focus": focus if focus >= 0 else None,
                "gain": gain if gain > 0 else None,
                "red": red if red > 0 else None,
                "blue": blue if blue > 0 else None,
            })
            if pairs is not None:
                with frame_available:
                    pairs.add(camera_id, sensor_ns, image, time.monotonic())
            if feed.frame_count == 1:
                print(f"Camera {camera_id} is live.", flush=True)
    finally:
        stop_requested.set()


def parse_options(argv=None):
    """Read the browser and SSH login options from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auto-exposure", action="store_true", help="Automatically adjust exposure and gain at startup")
    parser.add_argument("--no-sync", action="store_true", help="Preview independently at 120 fps")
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
    script += f"\nstream(auto_exposure={options.auto_exposure}, sync={not options.no_sync})\n"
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
    if not options.no_sync:
        print("Waiting for software sync on both cameras…", flush=True)
    ssh_process = subprocess.Popen(
        ssh_command(options), stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    server.pairs = None if options.no_sync else StereoPairs()
    server.control_pipe = ssh_process.stdin
    server.control_lock = threading.Lock()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=receive_frames, args=(ssh_process.stdout, server.pairs), daemon=True).start()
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
    geometry = f"Sensor {WIDTH} × {HEIGHT} · Preview {PREVIEW_SIZE[0]} × {PREVIEW_SIZE[1]}"
    page = (ROOT / "index.html").read_text()
    target = FPS if options.no_sync else SYNC_FPS
    page = page.replace("__GEOMETRY__", geometry).replace("__TARGET__", str(target))
    page = page.replace("__SYNC_ENABLED__", json.dumps(not options.no_sync))

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop_requested.set())

    # Let macOS pick a free port. Only this Mac can access the viewer.
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), ViewerHandler) as server:
        server.settings = {"auto": options.auto_exposure, "exposure": EXPOSURE_US, "gain": GAIN}
        mode = "Auto white balance" if COLOUR_GAINS is None else "Manual white balance"
        server.page = page.replace("__EXPOSURE_MODE__", mode).encode()
        return run_viewer(server, options)


if __name__ == "__main__":
    sys.exit(main())
