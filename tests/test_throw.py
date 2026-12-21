"""Exercise full-resolution burst transfer, pairing and offline 3D reconstruction."""

import csv
import io
import json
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

    import room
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

    def test_room_depth_and_slider(self):
        """A textured wall 80 pixels apart at f=800 px and baseline 0.2 m is 2 m away."""
        left = np.random.default_rng(1).integers(0, 256, (432, 768, 3), dtype=np.uint8)
        views = np.stack([left, np.roll(left, -80, axis=1)])
        calibration = Mock(
            disparity_to_3d=np.array(
                [[1, 0, 0, -384], [0, 1, 0, -216], [0, 0, 0, 800], [0, 0, 5, 0]], float
            ),
            rectification_0=np.eye(3),
        )
        with patch("room.background", return_value=views):
            xyz, rgb = throw.scan_room(None, [], calibration)
        self.assertAlmostEqual(float(np.median(xyz[:, 2])), 2, delta=0.01)
        rows = [
            ["id", 0, 0, 0.2, 2],
            ["id", 0.01, None, None, None],
            ["id", 0.02, 0.1, 0.3, 2],
        ]
        with tempfile.TemporaryDirectory() as folder:
            plot = throw.interactive_path(Path(folder), rows, (xyz[:10], rgb[:10]))
        self.assertEqual(
            [t["name"] for t in plot["data"]], ["Trajectory", "Room", "Ball"]
        )
        self.assertEqual(plot["layout"]["scene"]["aspectmode"], "data")
        steps = plot["layout"]["sliders"][0]["steps"]
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[1]["value"], "0.02")
        self.assertEqual(
            plot["layout"]["updatemenus"][-1]["buttons"][0]["label"], "▶ Play"
        )
        self.assertEqual(
            steps[-1]["args"], [{"x": [[0.1]], "y": [[2]], "z": [[-0.3]]}, [2]]
        )

    def test_compact_room_preserves_gaps_and_colours(self):
        """Cover each occupied tile once and preserve wide gaps and camera colour."""
        offsets = np.full((300, 400), 80, np.float32)
        offsets[:, 100:150] = 0
        image = np.full((300, 400, 3), [10, 50, 220], np.uint8)
        calibration = Mock(
            disparity_to_3d=np.array(
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 800], [0, 0, 5, 0]], float
            ),
            rectification_0=np.eye(3),
        )
        (xyz, rgb), stats = room.point_cloud(offsets, image, calibration)
        self.assertEqual(stats, (87.5, 0))
        self.assertEqual(len(xyz), 105000 // 4)
        self.assertFalse(np.any((xyz[:, 0] >= 0.25) & (xyz[:, 0] < 0.375)))
        self.assertTrue(np.all(rgb == [220, 50, 10]))

    def test_cleanup_replaces_islands_and_preserves_edges(self):
        """Reject isolated near and far points, filling only supported gaps."""
        depth = np.full((80, 120), 2000, np.float32)
        depth[:, 60:] = 3400
        depth[10:15, 10:15] = 900
        depth[30:34, 30:34] = 5400
        depth[:, 58:62] = 0
        depth[:, :6] = 0
        depth[:, 85:90] = 0
        cleaned, filled = room.clean_depth(depth)
        for pos in [(12, 12), (31, 31)]:
            self.assertEqual(cleaned[pos], 2000)
            self.assertTrue(filled[pos])
        self.assertTrue((cleaned[:, 85:90] == 3400).all())
        self.assertFalse(cleaned[:, 58:62].any())
        self.assertFalse(cleaned[:, :6].any())
        self.assertFalse(filled[0, 20])

    def test_unreliable_retries(self):
        """Keep stereo points when wider attempts disagree and reject conflicts in gaps."""
        fine = np.array([[90, 0, 0, 0]], np.float32)
        wide = np.array([[75, 81, 0, 83]], np.float32)
        contrast = np.array([[75, 0, 82, 94]], np.float32)
        np.testing.assert_array_equal(
            room.fill_gaps(fine, wide, contrast, 1), [[90, 81, 82, 0]]
        )

    def test_multiscale_edges(self):
        """Convert units, protect existing details and avoid crossing a depth edge."""
        fine = np.zeros((4, 10), np.float32)
        fine[:, 0] = 40
        fine[:, 4] = 80
        coarse = np.full((2, 5), 20, np.float32)
        coarse[:, -1] = 0
        result = room.fill_gaps(fine, coarse, coarse, scale=2)
        np.testing.assert_array_equal(result[0], [40, 40, 40, 0, 80, 0, 40, 40, 0, 0])

    def test_featureless_room(self):
        """A completely uniform pair must not produce a wall of invented depth."""
        blank = np.full((108, 192), 120, np.uint8)
        self.assertFalse(room.disparity(blank, blank, block=9).any())

    def test_side_view(self):
        """A floor and back wall support gap filling without changing the input cloud."""
        u, v = np.mgrid[-1:1:55j, 0:1:50j].reshape(2, -1)
        floor = np.column_stack((u, 0 * u, 1 + v))
        wall = np.column_stack((u, -v, 2 + 0 * u))
        xyz = np.vstack([floor, wall, [[0, 0, 4]]])
        rgb = np.full_like(xyz, 120, dtype=np.uint8)
        kept, fill = room.complete_room((xyz, rgb))
        self.assertIsNotNone(fill)
        self.assertLessEqual(kept[0][:, 2].max(), 2.08)
        self.assertEqual(xyz[-1, 2], 4)
        self.assertTrue(
            np.all((abs(fill[0][:, 1]) < 0.06) | (abs(fill[0][:, 2] - 2) < 0.06))
        )

    def test_recess_depth_and_colour(self):
        """Retain the 6 cm step of a coloured panel through a gap in its centre."""
        u, v = np.mgrid[-1:1:100j, 0:1:70j].reshape(2, -1)
        floor = np.column_stack((u, 0 * u, 1 + v))
        panel = (abs(u) < 0.3) & (v > 0.2) & (v < 0.8)
        hole = (abs(u) < 0.1) & (abs(v - 0.5) < 0.1)
        wall = np.column_stack((u, -v, 2 + 0.06 * panel))
        xyz = np.vstack((floor, wall[~hole]))
        rgb = np.zeros_like(xyz, dtype=np.uint8)
        rgb[len(floor) :, 0] = panel[~hole] * 220
        _, (points, colours) = room.complete_room((xyz, rgb))
        middle = (abs(points[:, 0]) < 0.08) & (abs(points[:, 1] + 0.5) < 0.08)
        self.assertGreater(middle.sum(), 20)
        np.testing.assert_allclose(points[middle, 2], 2.06, atol=0.005)
        self.assertTrue((colours[middle, 0] > 200).all())

    def test_fill_cannot_cover_deeper_observations(self):
        """A measured opening behind the estimated wall must remain visible."""
        x, y = np.mgrid[-3:4, -3:4].reshape(2, -1)
        scan = np.column_stack([x * 3 / 220, y * 3 / 220, np.full_like(x, 3)])
        keep = room.visible_fill(
            scan, np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 3.0]]), np.array([0, 0, 1])
        )
        np.testing.assert_array_equal(keep, [False, True])

    def test_cabinet_keeps_its_depth(self):
        """Require supporting side samples before extending a cabinet towards the wall."""
        u, v = np.mgrid[-0.9:-0.3:50j, -0.4:0.1:45j].reshape(2, -1)
        face = np.column_stack([u, v, 0 * u + 3.2])
        back = (np.array([0.0, 0.0, 3.65]), np.array([0.0, 0.0, 1.0]), None)
        self.assertFalse(list(room.furniture_fill(face, np.zeros_like(face), back)))
        a, z = np.mgrid[-0.4:0.1:12j, 3.25:3.56:8j].reshape(2, -1)
        xyz = np.vstack([face, np.column_stack([0 * a - 0.3, a, z])])
        rgb = np.zeros_like(xyz, dtype=np.uint8)
        rgb[xyz[:, 1] < -0.15] = [160, 90, 30]
        patch, colours, _ = next(room.furniture_fill(xyz, rgb, back))
        np.testing.assert_array_equal(
            np.unique(colours, axis=0), [[0, 0, 0], [160, 90, 30]]
        )
        self.assertTrue((colours[patch[:, 1] < -0.2, 0] == 160).all())
        self.assertTrue((colours[patch[:, 1] > -0.1, 0] == 0).all())
        self.assertAlmostEqual(patch[:, 2].min(), 3.2)
        self.assertGreater(patch[:, 2].max(), 3.5)
        self.assertLess(patch[:, 2].max(), 3.65)
        np.testing.assert_allclose(patch[:, 0], -0.3, atol=0.02)

    def test_scan_consensus(self):
        """Exclude absent or inconsistent matches even when three readings are valid."""
        offsets = np.array(
            [[80, 0, 90], [81, 0, 94], [79, 0, 98], [0, 80, 0], [120, 80, 0]], float
        )
        np.testing.assert_array_equal(room.stable_offsets(offsets), [80, 0, 0])

    def test_scan_before_throw(self):
        """Scan a textured wall, reload matching calibration and preserve the scan offline."""
        lens = {
            "matrix": [[1600, 0, 768], [0, 1600, 432], [0, 0, 1]],
            "distortion": [0] * 5,
        }
        report = {
            "board": {"image_size": [1536, 864], "rotation_deg": 180},
            "baseline_m": 0.2,
            "cameras": [lens, lens],
            "rotation_0_to_1": np.eye(3).tolist(),
            "translation_0_to_1_m": [-0.2, 0, 0],
        }
        left = np.random.default_rng(5).integers(0, 256, (864, 1536, 3), dtype=np.uint8)
        capture = Mock(
            return_value=[
                (left.tobytes(), {}),
                (np.roll(left, -160, axis=1).tobytes(), {}),
            ]
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(throw, "ROOT", Path(root)),
        ):
            path = Path(root) / "calibration.json"
            path.write_text(json.dumps(report))
            calibration = throw.RectifiedPreview(path)
            folder, result = throw.create_scan(calibration, capture)
            self.assertEqual(capture.call_count, 5)
            self.assertEqual(result["plot"]["data"][0]["name"], "Room")
            self.assertEqual(
                [trace["type"] for trace in result["plot"]["data"]], ["scatter3d"]
            )
            scan = room.saved_scan(throw.RectifiedPreview(path))
            self.assertEqual(scan, folder / "room.npz")
            xyz, _ = room.load_room(scan)
            self.assertAlmostEqual(float(np.median(xyz[:, 2])), 2, delta=0.01)
            snapshots = main.Snapshots()

            def send(command):
                """Send a matched camera pair with no need for Pi hardware."""
                for camera in (0, 1):
                    snapshots.inbox.put(
                        (command["throw"], camera, b"jpeg", {"sensor_ns": 100})
                    )
                    snapshots.inbox.put(
                        (command["throw"], camera, cameras.THROW_END, {})
                    )

            recording = throw.record(snapshots, send, calibration, 100, 50, scan)
            report["baseline_m"] = 0.21
            path.write_text(json.dumps(report))
            self.assertIsNone(room.saved_scan(throw.RectifiedPreview(path)))
            with (
                patch.object(throw, "locate", return_value=("ok", [0, 0, 2])),
                patch.object(throw, "scan_room", side_effect=AssertionError),
            ):
                replay = throw.track(recording)
            self.assertIn("Saved scan", replay["summary"])
            self.assertEqual(
                replay["plot"]["data"][1]["x"], result["plot"]["data"][0]["x"]
            )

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
