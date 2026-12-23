"""Run on the Mac without SSH, a Pi or captured images."""

import io
import json
import shlex
import sys
import threading
import unittest
from unittest.mock import Mock, call, patch

import cameras
import main


class PreviewTest(unittest.TestCase):
    """Check camera settings and video transfer using simulated input."""

    def test_rotated_preview(self):
        """Check both camera commands and verify the script sent over SSH compiles."""
        libcamera = Mock()
        with patch.dict(sys.modules, {"libcamera": libcamera}):
            for index in (0, 1):
                camera = Mock()
                cameras.configure(camera, index)
                config = camera.create_video_configuration.call_args.kwargs
                libcamera.Transform.assert_called_with(hflip=1, vflip=1)
                self.assertEqual(config["main"]["size"], (1536, 864))
                self.assertEqual(config["lores"]["size"], (768, 432))
                controls = config["controls"]
                self.assertEqual(controls["FrameRate"], 100)
                modes = libcamera.controls.rpi.SyncModeEnum
                self.assertEqual(controls["SyncMode"], (modes.Server, modes.Client)[index])
                self.assertEqual(controls["AfMode"], libcamera.controls.AfModeEnum.Manual)
                self.assertEqual(controls["LensPosition"], cameras.FOCUS[index])
                self.assertTrue(controls["AeEnable"])
                self.assertTrue(controls["AwbEnable"])
                self.assertNotIn("ColourGains", controls)
                self.assertNotIn("ExposureTime", controls)
                self.assertNotIn("AnalogueGain", controls)
        script = shlex.split(main.ssh_command(main.parse_options([]))[-1])[-1]
        compile(script, "cameras.py", "exec")

    def test_sync_startup(self):
        """The client listens first and both readiness signals are required."""
        server, client = Mock(), Mock()
        order = []
        request = Mock()
        request.get_metadata.return_value = {"SyncReady": True}
        client.start.side_effect = lambda: order.append(1)
        server.start.side_effect = lambda: order.append(0)
        with self.assertRaisesRegex(RuntimeError, "Camera 0"):
            cameras.start_cameras([server, client], True, timeout=0)
        self.assertEqual(order, [1, 0])
        server.start.side_effect = lambda: server.pre_callback(request)
        with self.assertRaisesRegex(RuntimeError, "Camera 1"):
            cameras.start_cameras([server, client], True, timeout=0)
        client.start.side_effect = lambda: client.pre_callback(request)
        cameras.start_cameras([server, client], True, timeout=0)
        self.assertIsNone(server.pre_callback)
        self.assertIsNone(client.pre_callback)

    def test_sync_network_error(self):
        """Surface the OS error before libcamera can repeatedly retry membership."""
        with patch.object(cameras.socket, "socket") as create:
            probe = create.return_value.__enter__.return_value
            probe.setsockopt.side_effect = OSError(19, "No such device")
            with self.assertRaisesRegex(SystemExit, "No such device"):
                cameras.check_sync_network()

    def test_independent_preview(self):
        """Independent preview defaults to 100 fps without software sync controls."""
        camera = Mock()
        with patch.dict(sys.modules, {"libcamera": Mock()}):
            cameras.configure(camera, 0, sync=False)
        settings = camera.create_video_configuration.call_args.kwargs["controls"]
        self.assertEqual(settings["FrameRate"], 100)
        self.assertNotIn("SyncMode", settings)
        options = main.parse_options(["--no-sync"])
        self.assertIn("sync=False", main.ssh_command(options)[-1])

    def test_fixed_white_balance(self):
        """Explicit red and blue gains work independently of automatic exposure."""
        with patch.object(cameras, "COLOUR_GAINS", (1.2, 4.2)):
            settings = cameras.camera_controls(0, "manual", auto_exposure=True)
        self.assertFalse(settings["AwbEnable"])
        self.assertEqual(settings["ColourGains"], (1.2, 4.2))

    def test_auto_exposure(self):
        """Leave shutter and gain free during the lighting check."""
        settings = cameras.camera_controls(0, "manual", auto_exposure=True)
        self.assertTrue(settings["AeEnable"])
        self.assertTrue(settings["AwbEnable"])
        self.assertNotIn("ColourGains", settings)
        self.assertNotIn("ExposureTime", settings)
        self.assertNotIn("AnalogueGain", settings)
        for args in ([], ["--auto-exposure"]):
            options = main.parse_options(args)
            self.assertIn("stream(auto_exposure=True, sync=True, fps=100)", main.ssh_command(options)[-1])

    def test_manual_exposure_startup(self):
        """Manual startup still sends the shared shutter and gain to the Pi."""
        options = main.parse_options(["--no-auto-exposure"])
        self.assertIn("stream(auto_exposure=False,", main.ssh_command(options)[-1])
        settings = cameras.camera_controls(0, "manual", auto_exposure=options.auto_exposure)
        self.assertFalse(settings["AeEnable"])
        self.assertEqual(settings["ExposureTime"], cameras.EXPOSURE_US)
        self.assertEqual(settings["AnalogueGain"], cameras.GAIN)

    def test_lighting_rates(self):
        """Both cameras and the pairing window follow the selected rate."""
        for fps in cameras.FPS_OPTIONS:
            options = main.parse_options(["--fps", str(fps)])
            self.assertIn(f"sync=True, fps={fps})", main.ssh_command(options)[-1])
            with patch.dict(sys.modules, {"libcamera": Mock()}):
                for index in (0, 1):
                    camera = Mock()
                    cameras.configure(camera, index, fps=options.fps)
                    settings = camera.create_video_configuration.call_args.kwargs["controls"]
                    self.assertEqual(settings["FrameRate"], fps)
                    self.assertIn("SyncMode", settings)
            pairs = main.StereoPairs(options.fps)
            pairs.add(0, 1, b"L", 0)
            pairs.add(1, 1 + 490_000_000 // fps, b"R", 0.01)
            self.assertEqual(pairs.rejected, 1)

    def test_live_rate(self):
        """Route a live change through SSH and start fresh timing on sensor readback."""
        pairs = main.StereoPairs()
        pairs.set_limit(50)
        pairs.add(0, 1000, b"L", 0)
        pairs.add(1, 2000, b"R", 0)
        pairs.add(0, 3000, b"pending", 0)
        feeds = [main.CameraFeed(), main.CameraFeed()]
        server = Mock(control_pipe=io.BytesIO(), control_lock=threading.Lock(),
                      pairs=pairs, settings={"auto": False, "exposure": 500, "gain": 4})
        handler = main.ViewerHandler.__new__(main.ViewerHandler)
        handler.server = server
        handler.path = main.session_path + "fps"
        handler.send = Mock()
        handler.send_error = Mock()
        with patch.object(main, "feeds", feeds):
            for body in (b"121", b"true", b"110"):
                handler.headers = {"Content-Length": str(len(body)), "X-Viewer": "fps"}
                handler.rfile = io.BytesIO(body)
                handler.do_POST()
        self.assertEqual(handler.send_error.call_args_list, [call(400), call(400)])
        self.assertEqual(server.settings["exposure"], 500)
        self.assertEqual(server.fps, 110)
        self.assertEqual(pairs.limit_us, 50)
        self.assertFalse(any(pairs.pending))
        self.assertIsNone(pairs.latest)
        self.assertEqual(pairs.accepted, 0)
        self.assertEqual(pairs.half_period_ns, 500_000_000 / 110)
        for feed in feeds:
            feed.publish(b"old", {"sensor_fps": 100, "sensor_ns": 1})
            self.assertTrue(feed.waiting_fps)
            feed.publish(b"new", {"sensor_fps": 110.1, "sensor_ns": 90000001})
            self.assertFalse(feed.waiting_fps)
            self.assertEqual(len(feed.arrivals), 1)
            self.assertEqual(feed.skipped, 0)

        cameras_on_pi = [Mock(), Mock()]
        payload = server.control_pipe.getvalue()
        with patch.object(cameras.select, "select", return_value=([1], [], [])), patch.object(
            cameras.os, "read", side_effect=[payload, b""]
        ), patch.object(cameras.sys, "stdin", Mock()):
            cameras.listen_for_controls(cameras_on_pi)
        for camera in cameras_on_pi:
            camera.set_controls.assert_called_once_with({"FrameRate": 110})

    def test_shared_controls(self):
        """Route manual and automatic browser changes to both camera handles."""
        server = Mock(control_pipe=io.BytesIO(), control_lock=threading.Lock())
        handler = main.ViewerHandler.__new__(main.ViewerHandler)
        handler.server = server
        handler.path = main.session_path + "controls"
        handler.send = Mock()
        handler.send_error = Mock()
        for exposure, auto in [(500, False), (500, True), (9000, False)]:
            body = json.dumps({"auto": auto, "exposure": exposure, "gain": 4.5}).encode()
            handler.headers = {"Content-Length": str(len(body)), "X-Viewer": "controls"}
            handler.rfile = io.BytesIO(body)
            handler.do_POST()
        handler.send_error.assert_called_once_with(400)
        payload = server.control_pipe.getvalue()
        pair = [Mock(), Mock()]
        with patch.object(cameras.select, "select", return_value=([1], [], [])), patch.object(
            cameras.os, "read", side_effect=[payload[:8], payload[8:], b""]
        ), patch.object(cameras.sys, "stdin", Mock()):
            cameras.listen_for_controls(pair)
        for camera in pair:
            self.assertEqual(camera.set_controls.call_args_list, [
                call({"AeEnable": False, "ExposureTime": 500, "AnalogueGain": 4.5}),
                call({"AeEnable": True}),
            ])

    def test_capture(self):
        """Release the image buffer before encoding and send the matching readback."""
        camera = Mock()
        request = camera.capture_request.return_value
        request.get_metadata.return_value = {"ExposureTime": 495}
        encoder = Mock()
        encoder.encode_jpeg.return_value = b"jpeg"
        stop = threading.Event()
        with patch.dict(sys.modules, {"simplejpeg": encoder}), patch.object(
            cameras, "stop_requested", stop
        ), patch.object(cameras, "send_packet", side_effect=lambda packet: stop.set()) as send:
            cameras.forward_frames(camera, 1)
        encoder.encode_jpeg.assert_called_once_with(
            request.make_array.return_value, quality=65, colorspace="BGR"
        )
        request.make_array.assert_called_once_with("lores")
        request.release.assert_called_once()
        send.assert_called_once_with(cameras.frame_header(1, 4, {"ExposureTime": 495}) + b"jpeg")

    def test_preview_metrics(self):
        """Use Mac time for throughput and sensor time for missing periods."""
        feed = main.CameraFeed()
        with patch.object(main.time, "monotonic", side_effect=[1, 1.01, 1.02]):
            for timestamp in (10000000, 20000000, 50000000):
                feed.publish(bytes(20000), {"sensor_ns": timestamp, "sensor_fps": 100})
        stats = feed.status(1.02)
        self.assertEqual(stats["skipped"], 2)
        self.assertEqual(stats["mb_per_s"], 2)
        self.assertEqual(stats["fps"], 100)
        self.assertEqual(feed.status(5)["mb_per_s"], 0)

    def test_packet_format(self):
        """Check that frames arriving in reverse camera order reach the correct views."""
        images = [b"\xff\xd8left\xff\xd9", b"\xff\xd8right\xff\xd9"]
        metadata = [
            {"LensPosition": 0.0, "ExposureTime": 498, "FrameDuration": 8333, "AnalogueGain": 2.9,
             "ColourGains": (1.7, 1.4)},
            {"LensPosition": 0.75, "SensorTimestamp": 12345678901234},
        ]
        data = cameras.STREAM_SIGNATURE + b"".join(
            cameras.frame_header(camera_id, len(images[camera_id]), metadata[camera_id]) + images[camera_id]
            for camera_id in (1, 0)
        )
        feeds = [main.CameraFeed(), main.CameraFeed()]
        with patch.object(main, "feeds", feeds), patch.object(main, "stop_requested", threading.Event()):
            main.receive_frames(io.BytesIO(data))
            left, right = main.status()["cameras"]
        self.assertAlmostEqual(left["sensor_fps"], 120, places=1)
        self.assertIsNone(right["sensor_fps"])
        self.assertEqual(left["focus"], 0)
        self.assertEqual(left["exposure_us"], 498)
        self.assertAlmostEqual(left["red"], 1.7)
        self.assertAlmostEqual(left["blue"], 1.4)
        self.assertIsNone(left["sensor_ns"])
        self.assertIsNone(left["skipped"])
        self.assertEqual(right["sensor_ns"], 12345678901234)
        self.assertEqual(right["focus"], 0.75)
        self.assertIsNone(right["exposure_us"])
        self.assertIsNone(right["gain"])
        self.assertEqual([feed.latest_image for feed in feeds], images)

    def test_pair_limit(self):
        """Match either arrival order, including 75 µs but excluding 75 µs plus 1 ns."""
        pairs = main.StereoPairs()
        for index, delta in enumerate([75000, -25000, 75001]):
            timestamp = 10000000 * (index + 1)
            pairs.add(1, timestamp + delta, b"right", 0.1)
            pairs.add(0, timestamp, b"left", 0.2)
        stats = pairs.status(0.3)
        self.assertEqual(stats["rate"], 2)
        self.assertEqual(stats["latest"], 25)
        self.assertEqual(stats["median"], 50)
        self.assertEqual(stats["maximum"], 75)
        self.assertEqual(stats["rejected"], 1)
        self.assertAlmostEqual(stats["percent"], 200 / 3)
        self.assertEqual(pairs.latest[0][0], 20000000)
        self.assertEqual(pairs.status(2)["rate"], 0)
        self.assertIsNone(pairs.status(2)["latest"])

    def test_missing_partner(self):
        """Skip a lost partner, recover the next pair and expire stalled frames."""
        pairs = main.StereoPairs()
        pairs.add(0, 10000000, b"old", 0)
        pairs.add(0, 19000000, b"new", 0.01)
        pairs.add(1, 19000100, b"right", 0.02)
        pairs.add(1, 0, b"no timestamp", 0.03)
        pairs.add(1, 28000000, b"waiting", 0.04)
        self.assertEqual(pairs.latest[0][1], b"new")
        self.assertEqual(pairs.status(0.05)["unmatched"], [1, 1])
        self.assertEqual(pairs.status(1)["unmatched"], [1, 2])
        self.assertEqual(pairs.accepted, 1)
        self.assertIsNone(main.status()["pairs"])

    def test_pair_stats_from_stream(self):
        """Check the browser payload after receiving two JPEGs in reverse order."""
        pairs = main.StereoPairs()
        jpeg = b"\xff\xd8test\xff\xd9"
        data = cameras.STREAM_SIGNATURE + b"".join(
            cameras.frame_header(i, len(jpeg), {"SensorTimestamp": 1000000 + i * 45000})
            + jpeg for i in (1, 0)
        )
        with patch.object(main, "feeds", [main.CameraFeed(), main.CameraFeed()]), patch.object(
            main, "stop_requested", threading.Event()
        ):
            main.receive_frames(io.BytesIO(data), pairs)
            stats = json.loads(json.dumps(main.status(pairs)))
        self.assertEqual(stats["pairs"]["latest"], 45)
        self.assertEqual(stats["pairs"]["percent"], 100)
        self.assertEqual([feed["frames"] for feed in stats["cameras"]], [1, 1])

    def test_fresh_pair(self):
        """Only a recent accepted pair can appear in the combined preview."""
        pairs = main.StereoPairs()
        pairs.add(0, 1000000, b"L", 1)
        pairs.add(1, 1040000, b"R", 1.02)
        with patch.object(main.time, "monotonic", return_value=1.1):
            self.assertEqual([item[1] for item in pairs.fresh_pair()], [b"L", b"R"])
        with patch.object(main.time, "monotonic", return_value=1.51):
            self.assertIsNone(pairs.fresh_pair())
        pairs.set_limit(25)
        self.assertIsNone(pairs.fresh_pair())

    def test_live_threshold(self):
        """A live change resets pairing stats and keeps the next waiting frame."""
        pairs = main.StereoPairs()
        pairs.add(0, 1000000, b"L", 0)
        pairs.add(1, 1050000, b"R", 0)
        pairs.add(0, 10000000, b"L", 0.01)
        handler = main.ViewerHandler.__new__(main.ViewerHandler)
        handler.server = Mock(pairs=pairs)
        handler.path = main.session_path + "threshold"
        handler.send = Mock()
        handler.send_error = Mock()
        for limit in [24, 201, True, 25.5, 25]:
            body = json.dumps(limit).encode()
            handler.headers = {"X-Viewer": "threshold", "Content-Length": str(len(body))}
            handler.rfile = io.BytesIO(body)
            handler.do_POST()
        self.assertEqual(handler.send_error.call_args_list, [call(400)] * 4)
        self.assertEqual(pairs.status(0.01)["limit"], 25)
        self.assertIsNone(pairs.latest)
        self.assertEqual(pairs.status(0.01)["rate"], 0)
        pairs.add(1, 10025000, b"R", 0.01)
        pairs.add(0, 20000000, b"L", 0.02)
        pairs.add(1, 20025001, b"R", 0.02)
        pairs.set_limit(25)
        self.assertEqual((pairs.accepted, pairs.rejected), (1, 1))
        pairs.set_limit(200)
        self.assertEqual((pairs.accepted, pairs.rejected), (0, 0))
        handler.server.control_pipe.write.assert_not_called()
