"""Capture two fixed-focus camera feeds on the Pi and send them over SSH."""

import json
import os
import select
import signal
import socket
import struct
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

# ID zero carries a preview. Positive IDs identify a still or throw request.
# Both include metadata from the very same camera request.
# Camera ID, byte count, sensor time (ns), frame duration (µs), exposure (µs),
# focus (D), analogue gain, red and blue gains, capture ID.
FRAME_HEADER = struct.Struct("!BIQIIffffI")
STREAM_SIGNATURE = b"BENCAM06"
THROW_SECONDS = 5
THROW_END = b"done"
WIDTH, HEIGHT = 1536, 864
PREVIEW_SIZE = (768, 432)
FPS_OPTIONS = tuple(range(50, 121, 10))
DEFAULT_FPS = 100

# Starting values for this rig. Tune focus separately for cameras 0 and 1.
FOCUS = (0.5, 0.5)
EXPOSURE_US = 5000
GAIN = 5.0
COLOUR_GAINS = None  # Automatic unless a fixed (red, blue) pair is supplied.

output_lock = threading.Lock()
stop_requested = threading.Event()
snapshot_request = None


def rate_controls(fps):
    """Validate the same frame rate on the Mac and Pi."""
    if type(fps) is not int or fps not in FPS_OPTIONS:
        raise ValueError("Unsupported frame rate")
    return {"FrameRate": fps}


def exposure_controls(auto, exposure, gain):
    """Translate the shared sliders to Picamera2 controls without changing colour or focus."""
    if type(auto) is not bool or type(exposure) is not int or type(gain) not in (int, float):
        raise ValueError("Invalid camera settings")
    if not 100 <= exposure <= 8000 or not 1 <= gain <= 16:
        raise ValueError("Camera settings out of range")
    if auto:
        return {"AeEnable": True}
    return {"AeEnable": False, "ExposureTime": exposure, "AnalogueGain": float(gain)}


def camera_controls(camera_id, manual_focus, auto_exposure=True, fps=DEFAULT_FPS):
    """Set white balance independently of exposure and keep focus fixed."""
    settings = {
        **rate_controls(fps),
        "AfMode": manual_focus,
        "LensPosition": FOCUS[camera_id],
        **exposure_controls(auto_exposure, EXPOSURE_US, GAIN),
        "AwbEnable": COLOUR_GAINS is None,
    }
    if COLOUR_GAINS is not None:
        settings["ColourGains"] = COLOUR_GAINS
    return settings


def configure(camera, camera_id, auto_exposure=True, sync=True, fps=DEFAULT_FPS):
    """Rotate the upside-down mounts and select the same sensor crop on both cameras."""
    from libcamera import Transform, controls

    settings = camera_controls(camera_id, controls.AfModeEnum.Manual, auto_exposure, fps)
    if sync:
        try:
            modes = controls.rpi.SyncModeEnum
        except AttributeError as error:
            raise RuntimeError("Camera software lacks sync support. Try --no-sync.") from error
        settings["SyncMode"] = modes.Server if camera_id == 0 else modes.Client

    config = camera.create_video_configuration(
        main={"size": (WIDTH, HEIGHT), "format": "RGB888"},
        lores={"size": PREVIEW_SIZE, "format": "RGB888"},
        sensor={"output_size": (WIDTH, HEIGHT), "bit_depth": 10},
        transform=Transform(hflip=1, vflip=1),
        controls=settings,
        buffer_count=8,
        queue=True,  # Pick up the latest buffered frame after JPEG encoding.
    )
    camera.configure(config)


def send_packet(data):
    """Let one camera at a time write a complete packet to the SSH connection."""
    output_fd = sys.stdout.fileno()
    with output_lock:
        remaining = memoryview(data)
        deadline = time.monotonic() + 6
        while remaining and not stop_requested.is_set():
            if time.monotonic() > deadline:
                stop_requested.set()
                raise TimeoutError("Video output stalled")
            _, writable, _ = select.select([], [output_fd], [], 0.25)
            if writable:
                try:
                    # A large JPEG may take several writes. Keep the unsent bytes.
                    bytes_written = os.write(output_fd, remaining)
                    remaining = remaining[bytes_written:]
                except BlockingIOError:
                    continue


def frame_header(camera_id, size, metadata, snapshot=0):
    """Preserve missing readbacks as unavailable instead of reporting requested values."""
    red, blue = metadata.get("ColourGains", (-1, -1))
    return FRAME_HEADER.pack(
        camera_id, size, metadata.get("SensorTimestamp", 0),
        metadata.get("FrameDuration", 0), metadata.get("ExposureTime", 0),
        metadata.get("LensPosition", -1), metadata.get("AnalogueGain", -1),
        red, blue, snapshot,
    )


class ThrowRequest:
    """Give both workers the same recording deadline, independent of SSH speed."""

    def __init__(self, capture_id):
        """Start a short burst as soon as the Mac sends the trigger."""
        self.capture_id = capture_id
        self.deadline = time.monotonic() + THROW_SECONDS

    def record(self, camera, camera_id, encode):
        """Buffer full-size JPEGs on the Pi, then transfer them in sensor order."""
        def compress(image, metadata):
            """Keep each JPEG together with its own sensor timestamp."""
            jpeg = encode(image, quality=90, colorspace="BGR")
            return frame_header(camera_id, len(jpeg), metadata, self.capture_id) + jpeg

        packets = []
        pending = deque()
        # Limit raw images to about 32 MB per camera. Drain in capture order
        # even when the second encoder finishes first.
        with ThreadPoolExecutor(max_workers=2) as encoders:
            while time.monotonic() < self.deadline and not stop_requested.is_set():
                request = camera.capture_request()
                try:
                    metadata = request.get_metadata()
                    image = request.make_array("main")
                finally:
                    request.release()
                pending.append(encoders.submit(compress, image, metadata))
                if len(pending) >= 8:
                    packets.append(pending.popleft().result())
            packets.extend(job.result() for job in pending)
        for packet in packets:
            send_packet(packet)
        send_packet(frame_header(camera_id, len(THROW_END), {}, self.capture_id) + THROW_END)


class SnapshotRequest:
    """Collect both camera buffers before a large transfer can block either worker."""

    def __init__(self, capture_id):
        """Use a separate rendezvous for every attempt, including retries."""
        self.capture_id = capture_id
        self.ready = threading.Barrier(2)

    def send(self, packet):
        """Wait for the other worker to finish copying, then share the SSH link."""
        try:
            self.ready.wait(timeout=2)
        except threading.BrokenBarrierError:
            return  # The Mac times out if one camera is unavailable.
        send_packet(packet)


def forward_frames(camera, camera_id):
    """Copy each image and its metadata before returning the buffer to Picamera2."""

    try:
        from simplejpeg import encode_jpeg

        last_capture = None
        while not stop_requested.is_set():
            request = camera.capture_request()
            try:
                metadata = request.get_metadata()
                # Read the shared trigger once. Each worker answers a request once.
                trigger = snapshot_request
                snapshot = trigger if trigger is not last_capture else None
                if not isinstance(snapshot, ThrowRequest):
                    image = request.make_array("main" if snapshot else "lores")
            finally:
                request.release()
            if isinstance(snapshot, ThrowRequest):
                last_capture = snapshot
                snapshot.record(camera, camera_id, encode_jpeg)
            elif snapshot:
                last_capture = snapshot
                pixels = image.tobytes()
                header = frame_header(camera_id, len(pixels), metadata, snapshot.capture_id)
                snapshot.send(header + pixels)
            else:
                jpeg = encode_jpeg(image, quality=65, colorspace="BGR")
                send_packet(frame_header(camera_id, len(jpeg), metadata) + jpeg)
    finally:
        stop_requested.set()


def listen_for_controls(cameras):
    """Read newline-delimited settings from SSH until the Mac disconnects."""
    global snapshot_request
    pending = b""
    while not stop_requested.is_set():
        readable, _, _ = select.select([sys.stdin], [], [], 0.25)
        if not readable:
            continue
        chunk = os.read(sys.stdin.fileno(), 4096)
        if not chunk:
            return
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            command = json.loads(line)
            if "throw" in command:
                snapshot_request = ThrowRequest(command["throw"])
                continue
            if "capture" in command:
                snapshot_request = SnapshotRequest(command["capture"])
                continue
            settings = rate_controls(**command) if "fps" in command else exposure_controls(**command)
            for camera in cameras:
                camera.set_controls(settings)


def start_cameras(cameras, sync, timeout=12):
    """Start the client first and wait for both cameras to report SyncReady."""
    if not sync:
        for camera in cameras:
            camera.start()
        return

    ready = [threading.Event(), threading.Event()]

    def check_ready(request, event):
        """Remember the first ready signal even if the preview skips that frame."""
        if request.get_metadata().get("SyncReady"):
            event.set()

    for camera, event in zip(cameras, ready):
        camera.pre_callback = lambda request, flag=event: check_ready(request, flag)

    server, client = cameras
    client.start()
    server.start()
    deadline = time.monotonic() + timeout
    try:
        for index, event in enumerate(ready):
            while not event.wait(0.1):
                if stop_requested.is_set():
                    return
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Camera {index} did not report SyncReady. "
                        "Check Pi camera software and networking or try --no-sync."
                    )
    finally:
        for camera in cameras:
            camera.pre_callback = None


def check_sync_network():
    """Test libcamera's default IPv4 multicast membership without sending traffic."""
    group = "239.255.255.250"
    membership = socket.inet_aton(group) + socket.inet_aton("0.0.0.0")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
    except OSError as error:
        raise SystemExit(
            f"Camera sync cannot join IPv4 multicast {group}: {error}. "
            f"On the Pi, check 'ip -4 route get {group}'. "
            "Use --no-sync for independent preview."
        ) from error


def stream(auto_exposure=True, sync=True, fps=DEFAULT_FPS):
    """Run one preview worker per camera and close both cameras when SSH disconnects."""
    from picamera2 import Picamera2

    if sync:
        check_sync_network()
    os.set_blocking(sys.stdout.fileno(), False)
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop_requested.set())

    with ExitStack() as cleanup:
        cameras = []
        for camera_id in (0, 1):
            camera = Picamera2(camera_id)
            cleanup.callback(camera.close)
            cameras.append(camera)
        for camera_id, camera in enumerate(cameras):
            configure(camera, camera_id, auto_exposure, sync, fps)
        start_cameras(cameras, sync)
        if stop_requested.is_set():
            return

        send_packet(STREAM_SIGNATURE)
        workers = []
        try:
            for camera_id, camera in enumerate(cameras):
                worker = threading.Thread(
                    target=forward_frames, args=(camera, camera_id), daemon=True
                )
                worker.start()
                workers.append(worker)
            listen_for_controls(cameras)
        finally:
            stop_requested.set()
            for worker in workers:
                worker.join(timeout=1)
