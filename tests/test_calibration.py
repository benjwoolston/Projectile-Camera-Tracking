"""Exercise checkerboard capture and offline calibration with synthetic data."""

import io
import json
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import cameras
import main

try:
    import cv2
    import numpy as np

    from ball import find_ball, measure_ball
    from calibration import (
        CalibrationSession,
        RectifiedPreview,
        annotated_preview,
        calculate_calibration,
        order_corners,
    )
except ImportError:
    cv2 = None


def checkerboard(offset=0):
    """Generate a flat eight-square board with a light border at capture resolution."""
    image = np.full((864, 1536, 3), 245, np.uint8)
    for row in range(8):
        for col in range(8):
            if (row + col) % 2 == 0:
                x, y = 510 + offset + col * 60, 190 + row * 60
                image[y : y + 60, x : x + 60] = 10
    return image


class CaptureTest(unittest.TestCase):
    """Check the still-image protocol without a Pi."""

    def test_full_resolution_request(self):
        """A capture command reads the main buffer instead of encoding a preview."""
        pair = [Mock(), Mock()]
        for i, camera in enumerate(pair):
            request = camera.capture_request.return_value
            request.get_metadata.return_value = {"SensorTimestamp": 1000 + i}
            request.make_array.return_value.tobytes.return_value = b"pixels"
        stop = threading.Event()
        with (
            patch.dict(sys.modules, {"simplejpeg": Mock()}),
            patch.object(cameras, "snapshot_request", None),
            patch.object(cameras, "stop_requested", stop),
            patch.object(
                cameras, "send_packet", side_effect=lambda packet: stop.set()
            ) as send,
        ):
            with (
                patch.object(cameras.select, "select", return_value=([1], [], [])),
                patch.object(cameras.os, "read", side_effect=[b'{"capture":5}\n', b""]),
                patch.object(cameras.sys, "stdin", Mock()),
            ):
                cameras.listen_for_controls(pair)
            threads = [
                threading.Thread(target=cameras.forward_frames, args=(cam, i))
                for i, cam in enumerate(pair)
            ]
            for worker in threads:
                worker.start()
            for worker in threads:
                worker.join(timeout=3)
                self.assertFalse(worker.is_alive())
        for i, camera in enumerate(pair):
            request = camera.capture_request.return_value
            request.make_array.assert_called_once_with("main")
            request.release.assert_called_once()
            header = cameras.frame_header(i, 6, {"SensorTimestamp": 1000 + i}, 5)
            send.assert_any_call(header + b"pixels")

    def test_retry_and_reverse_order(self):
        """An over-limit pair and delayed packet cannot contaminate a fresh attempt."""
        snapshots = main.Snapshots()

        def respond(command):
            """Return camera 1 first with an excessive skew on the first attempt."""
            attempt = command["capture"]
            if attempt == 2:
                snapshots.inbox.put((1, 0, b"late", {"sensor_ns": 100}))
            skew = 75001 if attempt == 1 else 75000
            snapshots.inbox.put((attempt, 1, b"right", {"sensor_ns": 100 + skew}))
            snapshots.inbox.put((attempt, 0, b"left", {"sensor_ns": 100}))

        pair = snapshots.capture(respond, 75)
        self.assertEqual(snapshots.request_id, 2)
        self.assertEqual([frame[0] for frame in pair], [b"left", b"right"])


@unittest.skipUnless(cv2, "Install the Mac requirements to test board detection")
class BoardTest(unittest.TestCase):
    """Verify capture, validation and storage of real pixel data."""

    def setUp(self):
        """Give each test an isolated calibration directory."""
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.board = CalibrationSession(root.name, 8, 8, 19)
        self.left = checkerboard()
        self.right = checkerboard(-90)
        self.pair = [
            (image.tobytes(), {"sensor_ns": 1000000 + i * 12000})
            for i, image in enumerate((self.left, self.right))
        ]

    def test_new_session(self):
        """New sessions preserve previous board data and reject invalid counts."""
        root = self.board.folder.parent
        new = CalibrationSession(root, 10, 7, 24.5)
        self.assertNotEqual(self.board.folder, new.folder)
        self.assertTrue((self.board.folder / "board.json").exists())
        self.assertEqual(new.pattern, (9, 6))
        with self.assertRaises(ValueError):
            CalibrationSession(root, 2, 8, 19)
        with self.assertRaises(ValueError):
            CalibrationSession(root, 8, 8, 0)

    def test_capture_pipeline(self):
        """Decode SSH frames, save clean full-size PNGs and check corresponding corners."""
        snapshots = main.Snapshots()
        stream = cameras.STREAM_SIGNATURE + b"".join(
            cameras.frame_header(
                i, len(pixels), {"SensorTimestamp": meta["sensor_ns"]}, 1
            )
            + pixels
            for i, (pixels, meta) in enumerate(self.pair)
        )
        with patch.object(main, "stop_requested", threading.Event()):
            main.receive_frames(io.BytesIO(stream), None, snapshots)
        self.assertEqual(self.board.save(snapshots.capture(Mock(), 75), 75), 12)
        folder = self.board.folder / "pair-001"
        board = json.loads((self.board.folder / "board.json").read_text())
        self.assertEqual(board["square_mm"], 19)
        self.assertEqual(board["inner_corners"], [7, 7])
        record = json.loads((folder / "pair.json").read_text())
        self.assertEqual(record["skew_us"], 12)
        for i, original in enumerate([self.left, self.right]):
            np.testing.assert_array_equal(
                cv2.imread(str(folder / f"camera-{i}.png")), original
            )
            grid = np.array(record["cameras"][i]["corners"])
            self.assertEqual(grid.shape, (7, 7, 2))
            np.testing.assert_allclose(grid[0, 0], [569.5 - 90 * i, 249.5], atol=0.5)
        with self.assertRaisesRegex(ValueError, "saved one"):
            self.board.save(self.pair, 75)
        self.assertEqual(self.board.count, 1)

    def test_preview(self):
        """The smaller JPEG still supports live detection and corner highlights."""
        jpeg = cv2.imencode(".jpg", cv2.resize(self.left, cameras.PREVIEW_SIZE))[
            1
        ].tobytes()
        self.assertTrue(annotated_preview(jpeg, self.board.pattern)["found"])

    def test_dim_board(self):
        """Recover a low-contrast board without altering the recorded exposure."""
        dim = [(image // 12).tobytes() for image in (self.left, self.right)]
        self.board.save([(data, self.pair[i][1]) for i, data in enumerate(dim)], 75)
        folder = self.board.folder / "pair-001"
        saved = cv2.imread(str(folder / "camera-0.png"))
        np.testing.assert_array_equal(saved, self.left // 12)
        record = json.loads((folder / "pair.json").read_text())
        corners = np.array(record["cameras"][0]["corners"])
        np.testing.assert_allclose(corners[0, 0], [569.5, 249.5], atol=0.5)

    def test_preview_scale_recovery(self):
        """Recover from full-size misses using the same capture at preview size."""
        detect = cv2.findChessboardCornersSB

        def preview_only(gray, pattern, flags):
            if gray.shape[1] == cameras.WIDTH:
                return False, None
            return detect(gray, pattern, flags=flags)

        with patch.object(cv2, "findChessboardCornersSB", preview_only):
            self.board.save(self.pair, 75)
        np.testing.assert_allclose(
            self.board.poses[0][:, 0, 0], [[569.5, 249.5], [479.5, 249.5]], atol=0.1
        )

    def test_both_cameras_dark(self):
        """A dark pair should not be reported as a camera 0 fault."""
        dark = [(bytes(len(data)), settings) for data, settings in self.pair]
        with self.assertRaisesRegex(ValueError, "Both cameras.*Auto exposure"):
            self.board.save(dark, 75)
        self.assertEqual(self.board.count, 0)

    def test_rejections(self):
        """Bad timing, a missing board and failed writes leave no partial pair."""
        with self.assertRaisesRegex(ValueError, "Skew"):
            self.board.save(self.pair, 10)
        with self.assertRaisesRegex(ValueError, "Camera 1"):
            self.board.save(
                [self.pair[0], (bytes(self.right.nbytes), self.pair[1][1])], 75
            )
        with (
            patch.object(cv2, "imwrite", side_effect=[True, False]),
            self.assertRaises(OSError),
        ):
            self.board.save(self.pair, 75)
        self.assertEqual(self.board.count, 0)
        self.assertEqual(
            list(self.board.folder.iterdir()), [self.board.folder / "board.json"]
        )

    def test_symmetry(self):
        """All eight possible detector orderings give corresponding top-left origins."""
        grid = np.indices((7, 7))[::-1].transpose(1, 2, 0).astype(float)
        with self.assertRaisesRegex(ValueError, "horizontal"):
            order_corners(grid @ np.array([[1, 1], [-1, 1]]))
        for turns in range(4):
            rotated = np.rot90(grid, turns)
            for view in [rotated, rotated[::-1]]:
                np.testing.assert_array_equal(order_corners(view), grid)


@unittest.skipUnless(cv2, "Install the Mac requirements to test calibration")
class OfflineTest(unittest.TestCase):
    """Check the recovered camera geometry without hardware or private photos."""

    def setUp(self):
        """Create an empty session with non-square dimensions to check grid order."""
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = CalibrationSession(root.name, 8, 6, 19).folder

    def test_stereo_fit(self):
        """Project known poses in millimetres and recover the baseline in metres."""
        lens = np.array([[1600.0, 0, 768], [0, 1600.0, 432], [0, 0, 1]])
        points = np.array([(19 * x, 19 * y, 0.0) for y in range(5) for x in range(7)])
        for i in range(10):
            rotation = np.array([0.35 * np.sin(i), 0.4 * np.cos(i), 0.04 * i])
            cameras = []
            for shift in (0, 180):
                position = np.array([25.0 * i - 75 - shift, 12 * i - 100, 850 + 70 * i])
                pixels, _ = cv2.projectPoints(points, rotation, position, lens, None)
                cameras.append({"corners": pixels.reshape(5, 7, 2).tolist()})
            path = self.folder / f"pair-{i + 1:03d}"
            path.mkdir()
            pair = {"cameras": cameras, "skew_us": -7, "limit_us": 75}
            (path / "pair.json").write_text(json.dumps(pair))

        calculate_calibration(self.folder)
        report = json.loads((self.folder / "calibration.json").read_text())
        self.assertEqual(report["pair_count"], 10)
        self.assertEqual(len(report["pair_rms_px_by_camera"]), 10)
        self.assertAlmostEqual(report["baseline_m"], 0.18, places=4)
        np.testing.assert_allclose(
            report["camera_1_position_in_0_m"], [0.18, 0, 0], atol=0.001
        )
        self.assertLess(report["stereo_rms_px"], 0.01)

    def test_invalid_session(self):
        """A missing or malformed capture must leave an existing solution intact."""
        saved = self.folder / "calibration.json"
        saved.write_text("previous calibration")
        with self.assertRaisesRegex(ValueError, "three"):
            calculate_calibration(self.folder)
        bad = self.folder / "pair-001"
        bad.mkdir()
        pair = {"cameras": [{"corners": []}, {}], "skew_us": 0, "limit_us": 75}
        (bad / "pair.json").write_text(json.dumps(pair))
        with self.assertRaisesRegex(ValueError, "pair-001"):
            calculate_calibration(self.folder)
        self.assertEqual(saved.read_text(), "previous calibration")

    def test_rectified_preview(self):
        """A 20 px difference at calibration size needs a 10 px preview correction."""
        path = self.folder / "calibration.json"
        report = {
            "board": json.loads((self.folder / "board.json").read_text()),
            "baseline_m": 0.2,
            "cameras": [
                {
                    "matrix": [[1600, 0, 768], [0, 1600, cy], [0, 0, 1]],
                    "distortion": [0] * 5,
                }
                for cy in (432, 452)
            ],
            "rotation_0_to_1": np.eye(3).tolist(),
            "translation_0_to_1_m": [-0.2, 0, 0],
        }
        path.write_text(json.dumps(report))
        pair = []
        for centre in [(430, 200), (320, 210)]:
            marker = np.zeros((432, 768), np.uint8)
            cv2.circle(marker, centre, 8, 255, -1)
            pair.append((1, cv2.imencode(".jpg", marker)[1].tobytes(), 0))

        preview = RectifiedPreview(path)
        jpeg = preview.render(pair)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(image.shape, (432, 1536))
        left, right = [
            np.argwhere(view > 128).mean(axis=0) for view in np.hsplit(image, 2)
        ]
        self.assertAlmostEqual(left[0], right[0], delta=0.5)
        self.assertGreater(left[1] - right[1], 100)

        report["board"]["rotation_deg"] = 0
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "orientation"):
            RectifiedPreview(path)


@unittest.skipUnless(cv2, "Install the Mac requirements to test ball measurements")
class BallTest(unittest.TestCase):
    """Check full-size measurements using a known 20 cm stereo rig."""

    def setUp(self):
        """Set up parallel cameras with a focal length of 1600 pixels."""
        lens = (np.array([[1600.0, 0, 768], [0, 1600.0, 432], [0, 0, 1]]), np.zeros(5))
        left = np.eye(3, 4)
        right = left.copy()
        right[0, 3] = -0.2
        self.rig = Mock(lenses=[lens, lens], projections=[left, right])
        self.rig.combine.return_value = b"preview"

    def pair(self, right=(688, 472), radius=16):
        """Draw one orange ball per full-size frame with controllable disparity."""
        frames = []
        for i, centre in enumerate([(848, 472), right]):
            image = np.zeros((864, 1536, 3), np.uint8)
            cv2.circle(image, centre, radius, (0, 125, 255), -1)
            frames.append((image.tobytes(), {"sensor_ns": 100000 + i * 25000}))
        return frames

    def test_stationary_ball(self):
        """Recover metres, axis directions and capture skew before display resizing."""
        result = measure_ball(self.pair(), self.rig)
        np.testing.assert_allclose(result["xyz"], [0.1, 0.05, 2], atol=0.001)
        self.assertEqual(result["skew_us"], 25)
        views = self.rig.combine.call_args.args[0]
        self.assertEqual([v.shape for v in views], [(432, 768, 3)] * 2)

    def test_bad_matches(self):
        """Reject unreliable depth but keep the captured images for inspection."""
        for reason, frames in [
            ("behind", self.pair(right=(980, 472))),
            ("disagree", self.pair(right=(688, 490))),
            ("size", self.pair(radius=35)),
        ]:
            with self.subTest(reason=reason):
                result = measure_ball(frames, self.rig)
                self.assertIsNone(result["xyz"])
                self.assertIn(reason, result["warning"])
                self.assertTrue(result["image"])

    def test_shadow_and_reflection(self):
        """Separate a shaded orange sphere from a warm floor and a dim reflection."""
        hsv = np.full((240, 320, 3), (15, 68, 92), dtype=np.uint8)
        cv2.ellipse(hsv, (140, 166), (32, 21), 0, 0, 360, (13, 165, 36), -1)
        cv2.circle(hsv, (140, 105), 42, (14, 215, 80), -1)
        hsv[63:148, :, 2] = np.linspace(116, 50, 85, dtype=np.uint8)[:, None]
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        noise = np.random.default_rng(8).normal(0, 5, image.shape)
        for exposure in (0.8, 1.0, 1.5):
            with self.subTest(exposure=exposure):
                sample = np.clip(image * exposure + noise, 0, 255).astype(np.uint8)
                centre, radius = find_ball(sample, 0)
                np.testing.assert_allclose(centre, [140, 105], atol=2)
                self.assertAlmostEqual(radius, 42, delta=3)

    def test_shadowed_rim(self):
        """The visible arc should locate the centre even if the bottom is dark."""
        image = np.zeros((200, 200, 3), np.uint8)
        cv2.circle(image, (100, 100), 42, (0, 120, 250), -1)
        image[125:] = 0
        centre, radius = find_ball(image, 0)
        np.testing.assert_allclose(centre, [100, 100], atol=1)
        self.assertAlmostEqual(radius, 42, delta=1)

    def test_floodlight_highlights(self):
        """Recover the orange rim around a clipped centre and reject plain yellow."""
        hsv = np.zeros((200, 200, 3), np.uint8)
        cv2.circle(hsv, (100, 100), 50, (22, 245, 190), -1)
        cv2.circle(hsv, (100, 100), 46, (30, 240, 255), -1)
        centre, radius = find_ball(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0)
        np.testing.assert_allclose(centre, [100, 100], atol=1)
        self.assertAlmostEqual(radius, 50, delta=2)
        cv2.circle(hsv, (100, 100), 50, (30, 240, 255), -1)
        with self.assertRaisesRegex(ValueError, "complete"):
            find_ball(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0)

    def test_missing_ball(self):
        """Identify the failed camera and still mark the other camera's detection."""
        frames = self.pair()
        pixels, metadata = frames[0]
        frames[0] = (bytes(len(pixels)), metadata)
        result = measure_ball(frames, self.rig)
        self.assertIsNone(result["xyz"])
        self.assertIn("Camera 0", result["warning"])
        self.assertNotIn("Camera 1", result["warning"])
        left, right = self.rig.combine.call_args.args[0]
        self.assertFalse(left.any())
        self.assertTrue(right[:, :, 0].any())

    def test_unclear_detections(self):
        """Require a single complete ball in each frame."""
        image = np.zeros((864, 1536, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "complete"):
            find_ball(image, 0)
        cv2.circle(image, (0, 320), 22, (0, 125, 255), -1)
        with self.assertRaisesRegex(ValueError, "complete"):
            find_ball(image, 0)
        for x in (220, 480):
            cv2.circle(image, (x, 320), 22, (0, 125, 255), -1)
        with self.assertRaisesRegex(ValueError, "multiple"):
            find_ball(image, 0)
