"""Fed to python3 on the Pi over SSH. No arguments. Writes a stream of JPEGs to stdout, each preceded by a header with the camera ID and byte count."""

import os
import select
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time

# One SSH connection carries both streams. Each JPEG starts with this header.
FRAME_HEADER = struct.Struct("!BI")  # camera number, JPEG length in bytes
STREAM_SIGNATURE = b"BENCAM01"
WIDTH, HEIGHT = 1536, 864
FPS = 120


def preview_command(executable, camera_id):
    """Build the Pi capture command for one camera with 180° rotation."""
    command = [executable, "--camera", str(camera_id), "-n", "-t", "0"]
    command += ["--hflip", "--vflip"]  # Rotate both cameras 180°.
    command += ["--width", str(WIDTH), "--height", str(HEIGHT)]
    command += ["--framerate", str(FPS), "--mode", f"{WIDTH}:{HEIGHT}:10:P"]
    command += ["--codec", "mjpeg", "--quality", "65"]
    command += ["--denoise", "off", "--buffer-count", "8"]
    return command + ["-o", "-"]


# Linux camera workers must release the sensor even on abrupt SSH loss.
# Set the parent-death signal in a fresh interpreter, outside the threaded parent.
def worker_command(argv):
    """On Linux, arrange for the camera process to exit if its parent dies."""
    if not sys.platform.startswith("linux"):
        return argv
    guard = """
import ctypes, os, signal, sys
parent = int(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'Cannot set camera process cleanup')
if os.getppid() != parent:
    sys.exit(1)
os.execv(sys.argv[2], sys.argv[2:])
"""
    return [sys.executable, "-c", guard, str(os.getpid()), *argv]


output_lock = threading.Lock()
stop_requested = threading.Event()
camera_ready = [threading.Event(), threading.Event()]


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


def jpeg_frames(pipe):
    """Yield complete JPEGs even when a read splits a frame or contains several."""
    buffer = bytearray()
    while not stop_requested.is_set():
        block = os.read(pipe.fileno(), 65536)
        if not block:
            return
        buffer.extend(block)
        while True:
            jpeg_start = buffer.find(b"\xff\xd8")
            if jpeg_start < 0:
                del buffer[:-1]  # A marker might straddle two reads.
                break
            jpeg_end = buffer.find(b"\xff\xd9", jpeg_start + 2)
            if jpeg_end < 0:
                if len(buffer) > 8_000_000:
                    raise ValueError("Oversized MJPEG frame")
                break
            yield buffer[jpeg_start : jpeg_end + 2]
            del buffer[: jpeg_end + 2]


def forward_jpegs(camera_id, camera_process):
    """Label each JPEG with its camera ID and byte count before sending it over SSH."""
    try:
        for frame in jpeg_frames(camera_process.stdout):
            camera_ready[camera_id].set()
            send_packet(FRAME_HEADER.pack(camera_id, len(frame)) + frame)
    except OSError:
        stop_requested.set()
    finally:
        if not stop_requested.is_set():
            print(
                "Camera",
                camera_id,
                "stopped. Check its ribbon, detection and whether it is in use.",
                file=sys.stderr,
            )


def start_camera(executable, camera_id):
    """Launch one camera and start a thread to forward its video. Return the process."""
    command = preview_command(executable, camera_id)
    camera_process = subprocess.Popen(
        worker_command(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    thread = threading.Thread(
        target=forward_jpegs, args=(camera_id, camera_process), daemon=True
    )
    thread.start()
    return camera_process


def stop_cameras(camera_processes):
    """Stop forwarding frames and force any unresponsive camera processes to exit."""
    stop_requested.set()
    for camera_process in camera_processes:
        if camera_process.poll() is None:
            camera_process.terminate()
    for camera_process in camera_processes:
        try:
            camera_process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            camera_process.kill()
            camera_process.wait()


def stream():
    """Start the cameras in sequence and release them when the SSH session ends."""
    executable = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
    if not executable:
        sys.exit(
            "Pi camera software missing. On the Pi run sudo apt install rpicam-apps"
        )
    camera_processes = []
    os.set_blocking(sys.stdout.fileno(), False)
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop_requested.set())
    try:
        send_packet(STREAM_SIGNATURE)
        first_camera = start_camera(executable, 0)
        camera_processes.append(first_camera)
        # Give the first pipeline up to five seconds to finish configuring.
        for _ in range(50):
            if camera_ready[0].wait(0.1) or first_camera.poll() is not None or stop_requested.is_set():
                break
        if not stop_requested.wait(0.5):
            camera_processes.append(start_camera(executable, 1))

        while not stop_requested.wait(0.25):
            if all(camera_process.poll() is not None for camera_process in camera_processes):
                break
            readable, _, _ = select.select([sys.stdin], [], [], 0)
            if readable and not os.read(sys.stdin.fileno(), 16):
                break  # The Mac closed the session.
    finally:
        stop_cameras(camera_processes)
