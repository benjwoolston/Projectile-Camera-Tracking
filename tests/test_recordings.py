"""Offline browsing must work without the Pi or a running server."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
import recordings


class OfflineTests(unittest.TestCase):
    def test_mode_selection(self):
        with patch("builtins.input", side_effect=["invalid", "1", "q"]):
            self.assertEqual(main.startup_mode(main.parse_options([])), "live")
            self.assertIsNone(main.startup_mode(main.parse_options([])))
        self.assertEqual(main.startup_mode(main.parse_options(["--offline"])), "offline")
        self.assertEqual(main.startup_mode(main.parse_options(["--live"])), "live")

    def test_offline_startup(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(main, "ROOT", Path(root)),
            patch("sys.argv", ["main.py"]),
            patch("builtins.input", return_value="2"),
            patch("main.subprocess.Popen") as ssh,
            patch("main.http.server.ThreadingHTTPServer") as server,
            patch("main.webbrowser.open") as browser,
        ):
            self.assertEqual(main.main(), 0)
            ssh.assert_not_called()
            server.assert_not_called()
            page = Path(root) / "throws/index.html"
            browser.assert_called_once_with(page.as_uri())
            self.assertIn("const recordings=[];", page.read_text())

    def test_only_current_recordings(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            current = root / "throws/20261223-150000-123456"
            older = root / "archive/batch/throws/20261221-150000-123456"
            for folder in (current, older):
                folder.mkdir(parents=True)
                frames = [[dict(file=f"cam{c}-0000.jpg", sensor_ns=1000000+c*50000)]
                          for c in range(2)]
                (folder / "frames.json").write_text(json.dumps(dict(cameras=frames, fps=100)))
            (current / "replay.html").write_text("existing")
            (current / "track.csv").write_text("time_s,x_m,y_m,z_m\n0,0,1,2\n0.01,,,\n")
            page = recordings.build_library(root).read_text()
            recent, = json.loads(page.split("const recordings=")[1].split(";")[0])
            self.assertEqual(recent["count"], 1)
            self.assertEqual(recent["replay"], current.name + "/replay.html")
            self.assertNotIn("archive", page.lower())
            self.assertNotIn(older.name, page)
            self.assertEqual(recent["cameras"][1][0], [0.05, "cam1-0000.jpg"])
            self.assertEqual(list(older.iterdir()), [older / "frames.json"])
