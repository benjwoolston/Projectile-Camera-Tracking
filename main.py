"""Local dual-camera viewer with Mac-side calibration and stereo previews."""

import argparse
import http.server
import json
import os
import pathlib
import queue
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from dataclasses import dataclass, field
from statistics import median

from cameras import (
    COLOUR_GAINS,
    DEFAULT_FPS,
    EXPOSURE_US,
    FPS_OPTIONS,
    FRAME_HEADER,
    GAIN,
    HEIGHT,
    PREVIEW_SIZE,
    STREAM_SIGNATURE,
    THROW_SECONDS,
    WIDTH,
    exposure_controls,
    rate_controls,
)

# Keep OpenCV workers on the CPU to avoid concurrent OpenCL cache writes on macOS.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

ROOT = pathlib.Path(__file__).resolve().parent
stop_requested = threading.Event()
frame_available = threading.Condition()
session_path = "/" + secrets.token_urlsafe(18) + "/"


@dataclass
class CameraFeed:
    """Keep the latest JPEG and its arrival history together for one camera."""

    latest_image: bytes = b""
    frame_count: int = 0
    arrivals: deque = field(default_factory=lambda: deque(maxlen=max(FPS_OPTIONS)))

    skipped: int = 0
    compared_intervals: int = 0
    settings: dict = field(default_factory=dict)

    waiting_fps: int = 0

    def change_rate(self, fps):
        """Discard old timing samples while keeping the browser stream open."""
        self.waiting_fps = fps
        self.arrivals.clear()
        self.settings = {}
        self.skipped = self.compared_intervals = 0

    def publish(self, image, settings):
        """Store a complete frame and wake browsers waiting for an update."""
        with frame_available:
            # Old frames can still be in transit after a control change.
            if self.waiting_fps and abs((settings.get("sensor_fps") or 0) - self.waiting_fps) <= 2:
                self.arrivals.clear()
                self.settings = {}
                self.waiting_fps = 0
            # Sensor time reveals gaps even if SSH delivers several frames together.
            previous_ns = self.settings.get("sensor_ns")
            current_ns = settings.get("sensor_ns")
            sensor_fps = self.settings.get("sensor_fps")
            if not self.waiting_fps and previous_ns and current_ns and current_ns > previous_ns and sensor_fps:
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
            "changing": bool(self.waiting_fps),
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

    def __init__(self, fps=DEFAULT_FPS):
        """Keep small queues for uneven delivery over SSH."""
        self.limit_us = DEFAULT_LIMIT_US
        self.change_rate(fps)

    def change_rate(self, fps):
        """Start a new timing window without changing the user's skew limit."""
        self.half_period_ns = 500_000_000 / fps
        self.pending = [deque(), deque()]
        self.reset_stats()

    def set_limit(self, limit_us):
        """Start fresh statistics at a new threshold without losing queued frames."""
        if type(limit_us) is not int or not MIN_LIMIT_US <= limit_us <= MAX_LIMIT_US:
            raise ValueError("Invalid pairing threshold")
        if self.limit_us == limit_us:
            return
        self.limit_us = limit_us
        self.reset_stats()

    def reset_stats(self):
        """Forget pairs and counters from the previous settings."""
        self.latest = None
        self.accepted = 0
        self.rejected = 0
        self.unmatched = [0, 0]
        self.recent = deque()

    def expire(self, now):
        """Bound memory during a stall and keep one second of accepted timing samples."""
        for camera_id, pending_frames in enumerate(self.pending):
            while pending_frames and (len(pending_frames) > 16 or now - pending_frames[0][2] > 0.25):
                pending_frames.popleft()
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
            elif abs(delta_ns) < self.half_period_ns:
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

    def fresh_pair(self):
        """Take a reference under the lock so OpenCV can run without blocking capture."""
        with frame_available:
            pair = self.latest
        if pair and time.monotonic() - min(frame[2] for frame in pair) <= 0.5:
            return pair
        return None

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


class Snapshots:
    """Receive full-resolution frames separately from the independent JPEG previews."""

    def __init__(self):
        """Only one Mac capture request can run at a time."""
        self.request_id = 0
        self.inbox = queue.Queue()

    def capture(self, send, limit_us):
        """Retry fresh requests on timing misses, never combining different attempts."""
        for _ in range(3):
            self.request_id += 1
            send({"capture": self.request_id})
            frames = [None, None]
            deadline = time.monotonic() + 8
            while None in frames:
                try:
                    request_id, index, pixels, settings = self.inbox.get(
                        timeout=max(0, deadline - time.monotonic())
                    )
                except queue.Empty:
                    raise ValueError("Capture timed out. Check both camera feeds.") from None
                if request_id == self.request_id:
                    frames[index] = (pixels, settings)
            left, right = (frame[1]["sensor_ns"] for frame in frames)
            if not left or not right:
                raise ValueError("Missing sensor timestamp. No pair saved.")
            if abs(left - right) <= limit_us * 1000:
                return frames
        raise ValueError(f"No full-resolution pair within {limit_us} µs. Hold still and retry.")


class ViewerHandler(http.server.BaseHTTPRequestHandler):
    """Serve the viewer page, camera feeds and controls on the Mac."""

    def log_message(self, *args):
        """Suppress routine HTTP logs so camera messages stay visible in Terminal."""

    def handle(self):
        """Process a browser connection and ignore disconnects and timeouts."""
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def send(self, content_type, data, status=200, stereo=None, *, embed=False):
        """Send a single uncached response with its content type and byte count."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if stereo:
            self.send_header("X-Stereo", json.dumps(stereo))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN" if embed else "DENY")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_command(self, command):
        """Write one complete JSON command to the Pi without interleaving requests."""
        with self.server.control_lock:
            self.server.control_pipe.write(json.dumps(command).encode() + b"\n")
            self.server.control_pipe.flush()
            if "fps" in command:
                with frame_available:
                    self.server.fps = command["fps"]
                    for feed in feeds:
                        feed.change_rate(self.server.fps)
                    if self.server.pairs is not None:
                        self.server.pairs.change_rate(self.server.fps)
            elif "auto" in command:
                self.server.settings = command

    def calibration_request(self, action, data):
        """Serialise checkerboard and ball captures so they cannot share a request."""
        server = self.server
        if server.pairs is None:
            return self.send_error(409)
        if not server.calibration_lock.acquire(blocking=False):
            return self.send("application/json", b'{"error":"Another check is running. Retry."}')
        try:
            if action in ("capture", "measure", "throw", "scan") and any(feed.waiting_fps for feed in feeds):
                raise ValueError("Wait for both cameras to reach the selected rate.")
            if action in ("measure", "throw", "scan"):
                from ball import measure_ball

                calibration = server.rectifier
                if calibration is None or calibration.session != data:
                    raise ValueError("Reopen the rectified view to load the current calibration.")
                if action in ("throw", "scan"):
                    from throw import create_scan, record, track

                    if not server.pairs.fresh_pair():
                        raise ValueError("Wait for fresh synchronised pairs.")
                    limit = server.pairs.limit_us
                    if action == "scan":
                        folder, result = create_scan(
                            calibration, lambda: server.snapshots.capture(self.send_command, limit)
                        )
                        server.room_scan = folder / "room.npz"
                        return self.send("application/json", json.dumps(result).encode())
                    folder = record(server.snapshots, self.send_command, calibration,
                                    server.fps, limit, server.room_scan)
                    # The intentional preview pause is not a run of dropped frames.
                    with frame_available:
                        for feed in feeds:
                            feed.change_rate(server.fps)
                        server.pairs.change_rate(server.fps)
                    result = track(folder)
                    if result["replay"]:
                        server.replay_folder = folder
                        result["replay"] = folder.name
                    return self.send("application/json", json.dumps(result).encode())
                frames = server.snapshots.capture(self.send_command, server.pairs.limit_us)
                result = measure_ball(frames, calibration)
                return self.send("application/json", json.dumps(result).encode())

            from calibration import CalibrationSession, annotated_preview

            if action == "new-board":
                server.board = CalibrationSession(ROOT / "calibration_data", **data)
            board = server.board
            if board is None or (action != "new-board" and data != board.folder.name):
                raise ValueError("Start a new calibration session first.")
            result = {"session": board.folder.name}
            if action == "check-board":
                pair = server.pairs.fresh_pair()
                if not pair:
                    raise ValueError("Waiting for a fresh matched preview.")
                result["views"] = [annotated_preview(frame[1], board.pattern) for frame in pair]
            if action == "capture":
                limit = server.pairs.limit_us
                frames = server.snapshots.capture(self.send_command, limit)
                result["skew"] = board.save(frames, limit)
            if action == "solve":
                from calibration import calculate_calibration, calibration_summary

                result["summary"] = calibration_summary(calculate_calibration(board.folder))
                server.rectifier = None  # Rebuild the maps on the next rectified view.
            result["count"] = board.count
        except ImportError:
            result = {"error": "Missing Mac dependencies. Install requirements.txt in the project environment."}
        except (ValueError, TypeError, KeyError) as error:
            result = {"error": str(error)}
        except OSError as error:
            result = {"error": f"Could not read or save session data. {error}"}
        finally:
            server.calibration_lock.release()
        self.send("application/json", json.dumps(result).encode())

    def do_POST(self):
        """Accept only the local viewer's stop, pairing and camera control requests."""
        action = self.headers.get("X-Viewer")
        board_actions = ("new-board", "check-board", "capture", "solve", "measure", "throw", "scan")
        if action not in ("controls", "fps", "threshold", "stop", *board_actions) or self.path != session_path + action:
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
            if action in board_actions:
                return self.calibration_request(action, settings)
            if action == "threshold":
                if self.server.pairs is None:
                    return self.send_error(409)
                with frame_available:
                    self.server.pairs.set_limit(settings)
                return self.send("text/plain", b"updated")
            if action == "fps":
                rate_controls(settings)
                settings = {"fps": settings}
            else:
                exposure_controls(**settings)
        except (TypeError, ValueError):
            return self.send_error(400)

        try:
            self.send_command(settings)
        except (OSError, ValueError):
            return self.send_error(503)
        self.send("text/plain", b"sent")

    def rectified_preview(self):
        """Serve one accepted pair from the latest solved session, on demand."""
        if self.server.pairs is None:
            return self.send("text/plain", b"Rectified view needs software sync.", 409)
        try:
            rectifier = self.server.rectifier
            if rectifier is None:
                from calibration import RectifiedPreview

                paths = sorted((ROOT / "calibration_data").glob("*/calibration.json"))
                if not paths:
                    raise ValueError("Calculate a calibration first.")
                from room import saved_scan

                rectifier = RectifiedPreview(paths[-1])
                self.server.room_scan = saved_scan(rectifier)
                self.server.rectifier = rectifier
            pair = self.server.pairs.fresh_pair()
            if not pair:
                return self.send("text/plain", b"", 204)
            image = rectifier.render(pair)
        except ImportError:
            return self.send("text/plain", b"Run .venv/bin/python main.py on the Mac.", 409)
        except (ValueError, TypeError, KeyError, OSError) as error:
            return self.send("text/plain", f"Cannot rectify. {error}".encode(), 409)
        self.send("image/jpeg", image, stereo={
            "session": rectifier.session,
            "detail": bool(self.server.room_scan and self.server.room_scan.with_name("detail.html").is_file()),
            "scan": self.server.room_scan.parent.name if self.server.room_scan else None,
            "baseline_mm": rectifier.baseline_mm,
            "skew_us": abs(pair[0][0] - pair[1][0]) / 1000,
        })

    def do_GET(self):
        """Route a request to the page, frame statistics or one camera stream."""
        if not self.path.startswith(session_path):
            return self.send_error(404)
        resource = self.path[len(session_path) :]
        if resource == "":
            settings = json.dumps(dict(self.server.settings, fps=self.server.fps)).encode()
            page = self.server.page.replace(b"__CONTROLS__", settings)
            return self.send("text/html; charset=utf-8", page)
        replay = getattr(self.server, "replay_folder", None)
        if replay and resource == f"{replay.name}/replay.html":
            return self.send("text/html; charset=utf-8", (replay / "replay.html").read_bytes(), embed=True)
        if resource == "detail.html":
            scan = getattr(self.server, "room_scan", None)
            if not scan or not scan.with_name("detail.html").is_file():
                return self.send_error(404)
            return self.send("text/html; charset=utf-8", scan.with_name("detail.html").read_bytes(), embed=True)
        if resource == "stats":
            stats = status(self.server.pairs)
            stats["fps"] = self.server.fps
            return self.send("application/json", json.dumps(stats).encode())
        if resource == "rectified.jpg":
            return self.rectified_preview()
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


def receive_frames(ssh_output, pairs=None, snapshots=None):
    """Route preview JPEGs and requested BGR snapshots to separate consumers."""
    try:
        signature = ssh_output.read(len(STREAM_SIGNATURE))
        if signature != STREAM_SIGNATURE:
            print("No video session. See the SSH or Pi message above.", flush=True)
            return
        print("Connected to benpi. Receiving both camera streams.", flush=True)
        while not stop_requested.is_set():
            # Both cameras share one SSH connection. The header identifies the
            # camera and tells us exactly how many bytes to read for this frame.
            header = ssh_output.read(FRAME_HEADER.size)
            if len(header) != FRAME_HEADER.size:
                break
            (camera_id, size, sensor_ns, duration_us, exposure, focus,
             gain, red, blue, capture_id) = FRAME_HEADER.unpack(header)
            if camera_id > 1 or not 4 <= size <= 8_000_000:
                raise ValueError("Invalid video header")
            image = ssh_output.read(size)
            if len(image) != size:
                break
            settings = {
                "sensor_fps": 1_000_000 / duration_us if duration_us else None,
                "sensor_ns": sensor_ns or None,
                "exposure_us": exposure or None,
                "focus": focus if focus >= 0 else None,
                "gain": gain if gain > 0 else None,
                "red": red if red > 0 else None,
                "blue": blue if blue > 0 else None,
            }
            if capture_id:
                if snapshots is not None:
                    snapshots.inbox.put((capture_id, camera_id, image, settings))
                continue
            if not (image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9")):
                continue
            feed = feeds[camera_id]
            with frame_available:
                feed.publish(image, settings)
                if pairs is not None and not feed.waiting_fps:
                    pairs.add(camera_id, sensor_ns, image, time.monotonic())
            if feed.frame_count == 1:
                print(f"Camera {camera_id} is live.", flush=True)
    finally:
        stop_requested.set()


def parse_options(argv=None):
    """Read the browser and SSH login options from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auto-exposure", action=argparse.BooleanOptionalAction, default=True,
        help="Automatically adjust exposure and gain at startup (enabled by default)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Open saved throws without SSH or cameras")
    mode.add_argument("--live", action="store_true", help="Connect directly to the Raspberry Pi")
    parser.add_argument("--no-sync", action="store_true", help="Preview independently without pairing")
    parser.add_argument("--fps", type=int, choices=FPS_OPTIONS, default=DEFAULT_FPS, help="Initial rate for both cameras")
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
    script += f"\nstream(auto_exposure={options.auto_exposure}, sync={not options.no_sync}, fps={options.fps})\n"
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
    server.pairs = None if options.no_sync else StereoPairs(options.fps)
    server.snapshots = Snapshots()
    server.board = None
    server.rectifier = None
    server.calibration_lock = threading.Lock()
    server.control_pipe = ssh_process.stdin
    server.control_lock = threading.Lock()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(
        target=receive_frames, args=(ssh_process.stdout, server.pairs, server.snapshots), daemon=True
    ).start()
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


def startup_mode(options):
    """Choose a mode before opening any network connections."""
    if options.offline:
        return "offline"
    if options.live or options.batch:
        return "live"
    print("1. Connect to the Raspberry Pi")
    print("2. View previous recordings")
    while True:
        try:
            choice = input("Choose 1 or 2 (q to quit) > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice in ("1", "2", "q"):
            return {"1": "live", "2": "offline", "q": None}[choice]


def main():
    """Open saved recordings or start the live viewer."""
    options = parse_options()
    mode = startup_mode(options)
    if mode is None:
        return 0
    if mode == "offline":
        from recordings import build_library

        page = build_library(ROOT)
        print("Recording library:", page)
        if not options.no_browser:
            webbrowser.open(page.as_uri())
        return 0

    geometry = f"Sensor {WIDTH} × {HEIGHT} · Preview {PREVIEW_SIZE[0]} × {PREVIEW_SIZE[1]}"
    page = (ROOT / "index.html").read_text()
    page = page.replace("__GEOMETRY__", geometry).replace("__FPS_OPTIONS__", json.dumps(FPS_OPTIONS))
    page = page.replace("__SYNC_ENABLED__", json.dumps(not options.no_sync))
    page = page.replace("__THROW_SECONDS__", str(THROW_SECONDS))

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop_requested.set())

    # Let macOS pick a free port. Only this Mac can access the viewer.
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), ViewerHandler) as server:
        server.fps = options.fps
        server.settings = {"auto": options.auto_exposure, "exposure": EXPOSURE_US, "gain": GAIN}
        mode = "Auto white balance" if COLOUR_GAINS is None else "Manual white balance"
        server.page = page.replace("__EXPOSURE_MODE__", mode).encode()
        return run_viewer(server, options)


if __name__ == "__main__":
    sys.exit(main())
