"""Exercise full-resolution burst transfer, pairing and offline 3D reconstruction."""

import csv
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cameras
import main

try:
    import cv2
    import numpy as np

    import throw
except ImportError:
    throw = None


@unittest.skipUnless(throw, "Install the Mac requirements")
class ThrowTest(unittest.TestCase):
    """Use a known 20 cm rig and a synthetic moving ball."""

    def test_capture_and_track(self):
        """Exercise the Pi buffer, SSH parser, disk files, CSV gaps and repeat analysis."""
        lens = {
            "matrix": [[1600, 0, 768], [0, 1600, 432], [0, 0, 1]],
            "distortion": [0] * 5,
        }
        model = Mock(
            session="test",
            report={
                "board": {"image_size": [1536, 864], "rotation_deg": 180},
                "baseline_m": 0.2,
                "cameras": [lens, lens],
                "rotation_0_to_1": np.eye(3).tolist(),
                "translation_0_to_1_m": [-0.2, 0, 0],
            },
        )
        snapshots = main.Snapshots()

        def send(command):
            """Deliver camera 1 first, including missing, dark and mistimed frames."""
            packets = [cameras.STREAM_SIGNATURE]
            for i in (1, 0):
                frames = []
                for n in range(8):
                    if n == 5 or (i == 1 and n == 2):
                        continue
                    request = Mock()
                    pixels = np.zeros((864, 1536, 3), np.uint8)
                    if n != 4:
                        cv2.circle(
                            pixels, (600 + n * 40 - i * 160, 472), 16, (0, 125, 255), -1
                        )
                    stamp = (n + 1) * 10000000 + i * (51000 if n == 3 else 50000)
                    request.get_metadata.return_value = {
                        "SensorTimestamp": stamp,
                        "FrameDuration": 10000,
                    }
                    request.make_array.return_value = pixels
                    frames.append(request)
                camera = Mock()
                camera.capture_request.side_effect = frames
                with (
                    patch.object(
                        cameras.time,
                        "monotonic",
                        side_effect=[0] + [4.9] * len(frames) + [5],
                    ),
                    patch.object(cameras, "send_packet", side_effect=packets.append),
                ):
                    burst = cameras.ThrowRequest(command["throw"])
                    burst.record(
                        camera,
                        i,
                        lambda image, **kw: cv2.imencode(
                            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, kw["quality"]]
                        )[1].tobytes(),
                    )
                for request in frames:
                    request.make_array.assert_called_once_with("main")
                    request.release.assert_called_once()
            with patch.object(main, "stop_requested", threading.Event()):
                main.receive_frames(io.BytesIO(b"".join(packets)), snapshots=snapshots)

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(throw, "ROOT", Path(root)),
        ):
            folder = throw.record(snapshots, send, model, 100, 50)
            result = throw.track(folder)
            summary = result["summary"]
            self.assertIsNone(result["plot"]["data"][0]["x"][2])
            self.assertIn("4 3D points", summary)
            self.assertIn("1.0 pairs/s", summary)
            with (folder / "track.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                [row["quality"] for row in rows],
                [
                    "ok",
                    "ok",
                    "missing_1",
                    "skew",
                    "no_unique_ball_0",
                    "time_gap",
                    "ok",
                    "ok",
                ],
            )
            for row in rows[2:6]:
                self.assertEqual(row["x_m"] + row["y_m"] + row["z_m"], "")
            self.assertAlmostEqual(float(rows[0]["z_m"]), 2, delta=0.02)
            self.assertAlmostEqual(float(rows[7]["x_m"]), 0.14, delta=0.003)
            self.assertAlmostEqual(float(rows[7]["time_s"]), 0.07)
            self.assertTrue((folder / "path.png").is_file())
            html = (folder / "path.html").read_text()
            self.assertIn('"dragmode":"orbit"', html)
            self.assertIn('"connectgaps":false', html)
            self.assertNotIn("<script src=", html)
            self.assertEqual(throw.track(folder), result)
            with patch.object(throw, "find_ball", side_effect=ValueError):
                empty = throw.track(folder)
            self.assertIsNone(empty["plot"])
            self.assertIn("No reliable 3D detections", empty["summary"])

    def test_missing_timestamp(self):
        """A frame without sensor time can never be paired."""
        session = {
            "fps": 100,
            "limit_us": 50,
            "cameras": [[{"sensor_ns": None}], [{"sensor_ns": 1000}]],
        }
        self.assertEqual(
            [row[2] for row in throw.match_frames(session)],
            ["no_timestamp_0", "missing_0"],
        )
