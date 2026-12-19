"""Run on the Mac without SSH, a Pi or captured images."""

import io
import shlex
import threading
import unittest
from unittest.mock import Mock, patch

import cameras
import main


class PreviewTest(unittest.TestCase):
    """Check camera settings and video transfer using simulated input."""

    def test_rotated_preview(self):
        """Check both camera commands and verify the script sent over SSH compiles."""
        for index in (0, 1):
            command = cameras.preview_command("rpicam-vid", index)
            self.assertIn("--hflip", command)
            self.assertIn("--vflip", command)
            self.assertEqual(command[command.index("--width") + 1], "1536")
            self.assertEqual(command[command.index("--height") + 1], "864")
            self.assertEqual(command[command.index("--framerate") + 1], "120")
        script = shlex.split(main.ssh_command(main.parse_options([]))[-1])[-1]
        compile(script, "cameras.py", "exec")

    def test_jpeg_boundaries_across_reads(self):
        """Check that split JPEG markers and multiple frames per read are handled."""
        blocks = [b"noise\xff", b"\xd8first\xff", b"\xd9\xff\xd8second\xff\xd9", b""]
        with patch.object(cameras.os, "read", side_effect=blocks):
            images = list(cameras.jpeg_frames(Mock()))
        self.assertEqual(images, [b"\xff\xd8first\xff\xd9", b"\xff\xd8second\xff\xd9"])

    def test_packet_format(self):
        """Check that frames arriving in reverse camera order reach the correct views."""
        images = [b"\xff\xd8left\xff\xd9", b"\xff\xd8right\xff\xd9"]
        data = cameras.STREAM_SIGNATURE + b"".join(
            cameras.FRAME_HEADER.pack(camera_id, len(images[camera_id])) + images[camera_id]
            for camera_id in (1, 0)
        )
        feeds = [main.CameraFeed(), main.CameraFeed()]
        with patch.object(main, "feeds", feeds), patch.object(main, "stop_requested", threading.Event()):
            main.receive_frames(io.BytesIO(data))
        self.assertEqual([feed.latest_image for feed in feeds], images)
