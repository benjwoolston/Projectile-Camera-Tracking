"""Build a local, browser-ready library without starting HTTP or SSH."""

import csv
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote


def legacy_replay(folder, cache, rows):
    """Render older tracks from their own calibration and optional compact room."""
    from detail import save_compact_view
    from room import load_room

    room = folder / "room.npz"
    calibration = folder / "calibration.json"
    sources = [folder / "track.csv", calibration, Path(__file__).with_name("detail.html")]
    if room.is_file():
        sources.append(room)
    if cache.is_file() and all(p.stat().st_mtime_ns <= cache.stat().st_mtime_ns for p in sources):
        return cache
    cache.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as tmp:
        work = Path(tmp)
        shutil.copyfile(calibration, work / calibration.name)
        cloud = load_room(room, playback=True) if room.is_file() else None
        save_compact_view(work, cloud, rows)
        (work / "replay.html").replace(cache)
    return cache


def recording(folder, library):
    """Index saved frames by sensor time and retain gaps in the measured path."""
    stamp = datetime.strptime(folder.name, "%Y%m%d-%H%M%S-%f")
    data = json.loads((folder / "frames.json").read_text())
    streams = []
    for camera, frames in enumerate(data["cameras"]):
        stream = []
        for i, frame in enumerate(frames):
            name = frame["file"]
            if not re.fullmatch(rf"cam{camera}-[0-9]+\.jpg", name):
                continue
            stream.append((frame.get("sensor_ns"), name, i))
        streams.append(stream)
    start = min((t - i * 1e9 / data["fps"] for s in streams for t, _, i in s[:1] if t), default=0)
    cameras = [
        [[round((t-start)/1e6 if t and start else i*1000/data["fps"], 3), name]
         for t, name, i in stream]
        for stream in streams
    ]
    rows = []
    track = folder / "track.csv"
    if track.is_file():
        with track.open() as file:
            for row in csv.DictReader(file):
                values = [float(row[k]) if row[k] else None for k in ("time_s", "x_m", "y_m", "z_m")]
                rows.append([folder.name, *values])
    count = sum(row[2] is not None for row in rows)
    replay = folder / "replay.html"
    if count and not replay.is_file():
        key = f"{folder.parents[1].name}-{folder.name}.html"
        try:
            replay = legacy_replay(folder, library / "offline" / key, rows)
        except (ImportError, OSError, ValueError, KeyError) as error:
            print(f"{folder.name}: camera playback only ({error})")
    return dict(
        label=stamp.strftime("%d %b %Y · %H:%M:%S"),
        path=quote(os.path.relpath(folder, library)) + "/",
        replay=quote(os.path.relpath(replay, library)) if replay.is_file() else None,
        count=count, fps=data["fps"], cameras=cameras,
    )


def build_library(root):
    """Refresh the local index, leaving recordings and archives untouched."""
    library = root / "throws"
    library.mkdir(exist_ok=True)
    entries = []
    for manifest in sorted(library.glob("*/frames.json"), reverse=True):
        if manifest.parent.is_symlink() or manifest.is_symlink():
            continue
        try:
            entries.append(recording(manifest.parent, library))
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"Skipping {manifest.parent.name}: {error}")
    template = Path(__file__).with_name("recordings.html").read_text()
    page = library / "index.html"
    page.write_text(template.replace("__RECORDINGS__", json.dumps(entries).replace("<", r"\u003c")))
    print(f"{len(entries)} recordings · {sum(bool(r['replay']) for r in entries)} 3D replays")
    return page
