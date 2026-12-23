"""Record one full-size burst and reconstruct it offline on the Mac."""

import argparse
import csv
import json
import queue
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ball import find_ball, triangulate
from calibration import RectifiedPreview
from cameras import HEIGHT, THROW_END, THROW_SECONDS, WIDTH
from detail import build_detail, rectified_pairs, reference_photos, save_compact_view, save_replay
from room import capture_room, load_room, scan_room

ROOT = Path(__file__).resolve().parent / "throws"


def freeze_detail(scan, folder):
    """Freeze the matching scan after capture, without delaying the throw trigger."""
    source = scan.with_name("detail.npz")
    if not source.is_file():
        return
    target = folder / "detail.npz"
    with np.load(source, allow_pickle=False) as data:
        if "photo" in data and "right" in data:
            shutil.copyfile(source, target)
            return
        # Earlier scans saved the five original pairs separately from the cloud.
        pairs = scan.with_name("pairs.npy")
        if not pairs.is_file():
            return
        cal = RectifiedPreview(folder / "calibration.json", size=(WIDTH, HEIGHT))
        images = rectified_pairs(np.load(pairs, mmap_mode="r"), cal)
        photo, right = reference_photos(images)
        np.savez_compressed(
            target, **data, photo=cv2.imencode(".jpg", photo)[1],
            right=cv2.imencode(".jpg", right)[1],
        )


def record(snapshots, send, calibration, fps, limit_us, scan=None):
    """Keep both streams and a copy of the exact calibration used for this throw."""
    folder = ROOT / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    (folder / "calibration.json").write_text(json.dumps(calibration.report, indent=2))
    if scan is not None:
        shutil.copyfile(scan, folder / "room.npz")
    streams = [[], []]
    finished = set()
    snapshots.request_id += 1
    send({"throw": snapshots.request_id})
    while len(finished) < 2:
        try:
            request, camera, jpeg, settings = snapshots.inbox.get(timeout=15)
        except queue.Empty:
            raise ValueError(
                "Throw transfer timed out. Check the camera connection."
            ) from None
        if request != snapshots.request_id:
            continue
        if jpeg == THROW_END:
            finished.add(camera)
            continue
        name = f"cam{camera}-{len(streams[camera]):04d}.jpg"
        (folder / name).write_bytes(jpeg)
        streams[camera].append(dict(settings, file=name))

    session = {
        "session": calibration.session,
        "fps": fps,
        "duration_s": THROW_SECONDS,
        "limit_us": limit_us,
        "cameras": streams,
        "scan": scan.parent.name if scan is not None else None,
    }
    (folder / "frames.json").write_text(json.dumps(session, indent=2))
    if scan is not None:
        freeze_detail(scan, folder)
    return folder


def match_frames(session):
    """Consume each frame once and retain rejected or missing partners as gaps."""
    left, right = [iter(stream) for stream in session["cameras"]]
    a, b = next(left, None), next(right, None)
    while a or b:
        if a and not a["sensor_ns"]:
            yield None, None, "no_timestamp_0", None
            a = next(left, None)
            continue
        if b and not b["sensor_ns"]:
            yield None, None, "no_timestamp_1", None
            b = next(right, None)
            continue
        delta = b["sensor_ns"] - a["sensor_ns"] if a and b else None
        if delta is not None and abs(delta) < 500_000_000 / session["fps"]:
            stamp = (a["sensor_ns"] + b["sensor_ns"]) // 2
            accepted = abs(delta) <= session["limit_us"] * 1000
            yield (
                stamp,
                delta / 1000,
                "ok" if accepted else "skew",
                (a, b) if accepted else None,
            )
            a, b = next(left, None), next(right, None)
        elif not b or (a and delta > 0):
            yield a["sensor_ns"], None, "missing_1", None
            a = next(left, None)
        else:
            yield b["sensor_ns"], None, "missing_0", None
            b = next(right, None)


def locate(folder, pair, calibration):
    """Require one valid detection in each original image and a consistent 3D point."""
    detections = []
    for camera, frame in enumerate(pair):
        image = cv2.imread(str(folder / frame["file"]))
        if image is None or image.shape[:2] != (HEIGHT, WIDTH):
            return f"invalid_image_{camera}", None
        try:
            detections.append(find_ball(image, camera))
        except ValueError:
            return f"no_unique_ball_{camera}", None
    try:
        return "ok", triangulate(detections, calibration)
    except ValueError:
        return "geometry", None


def create_scan(calibration, capture):
    """Publish a reusable scan only after the full reconstruction succeeds."""
    originals = capture_room(calibration, capture)
    folder = (
        calibration.path.parent
        / "scans"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f-compact")
    )
    folder.mkdir(parents=True)
    (folder / "calibration.json").write_text(json.dumps(calibration.report))
    # Keep the exact stereo inputs so depth changes can be checked offline.
    np.save(folder / "pairs.npy", originals, allow_pickle=False)
    return folder, rebuild_scan(folder)


def rebuild_scan(folder):
    """Repeat reconstruction from this scan's original five pairs and calibration."""
    originals = np.load(folder / "pairs.npy", mmap_mode="r", allow_pickle=False)
    if originals.shape != (5, 2, HEIGHT, WIDTH, 3) or originals.dtype != np.uint8:
        raise ValueError("Expected five full-resolution stereo pairs.")
    room, count, shift, filled_tiles = build_detail(folder, originals)
    temporary = folder / "pending.npz"
    np.savez_compressed(
        temporary, xyz=room[0], rgb=room[1], estimated_xyz=room[2][0],
        estimated_rgb=room[2][1], row_shift_px=shift,
    )
    temporary.replace(folder / "room.npz")
    tiles = WIDTH * HEIGHT // 16
    summary = (
        f"5 pairs · {count:,} stereo detail points · Playback tiles "
        f"{len(room[0]) / tiles:.1%} stereo, {filled_tiles / tiles:.1%} estimated"
        " · Saved for subsequent throws"
    )
    if shift:
        summary += f" · Scan-only row correction {shift:+d} px. Check calibration before tracking."
    return {"summary": summary, "detail": True}


def recording_diagnostics(session, rows):
    """Separate recording shortfalls, timing rejections and tracking failures."""
    duration = session["duration_s"]
    target = round(session["fps"] * duration)
    stats = {}
    for camera, frames in enumerate(session["cameras"]):
        exposures = [f["exposure_us"] for f in frames if f.get("exposure_us")]
        exposure = f"{np.median(exposures):.0f} µs" if exposures else "unavailable"
        stats[f"Camera {camera}"] = (
            f"{len(frames)}/{target} frames · {len(frames) / duration:.1f} fps"
            f" · Median exposure {exposure}"
        )

    flags = Counter(row[6] for row in rows)
    # Even a pair with no visible ball passed the timing check.
    skews = [abs(row[5]) for row in rows if row[5] is not None and row[6] != "skew"]
    unmatched = sum(
        count
        for flag, count in flags.items()
        if flag.startswith(("missing_", "no_timestamp_"))
    )
    stats["Pairing"] = (
        f"{len(skews) / duration:.1f} pairs/s · {flags['skew']} over {session['limit_us']} µs"
        f" · {unmatched} unmatched frames"
    )
    stats["Accepted skew"] = (
        f"Median {np.median(skews):.1f} µs · Max {max(skews):.1f} µs"
        if skews
        else "No accepted pairs"
    )
    stats["3D readings"] = (
        f"{flags['ok'] / duration:.1f}/s · {flags['ok']} of {len(skews)} pairs"
        f" · {len(skews) - flags['ok']} without a valid position"
    )
    return stats


def track(folder):
    """Rebuild the CSV and replay using only the saved files, without SSH."""
    folder = Path(folder)
    session = json.loads((folder / "frames.json").read_text())
    calibration = RectifiedPreview(folder / "calibration.json")
    rows = []
    first = previous = None
    pairs = []
    valid = 0
    period = 1e9 / session["fps"]
    for stamp, skew, flag, pair in match_frames(session):
        if stamp is not None and first is None:
            first = stamp
        if (
            stamp is not None
            and previous is not None
            and stamp - previous > 1.5 * period
        ):
            # Both sensors skipped a period. Never invent a timestamp or a position.
            rows.append([folder.name, None, None, None, None, None, "time_gap", None])
        xyz = None
        if pair:
            pairs.append(pair)
            flag, xyz = locate(folder, pair, calibration)
            valid += int(xyz is not None)
        elapsed = (stamp - first) / 1e9 if stamp is not None else None
        if stamp is not None:
            previous = stamp
        rows.append(
            [
                folder.name,
                elapsed,
                *(xyz if xyz is not None else [None] * 3),
                skew,
                flag,
                stamp,
            ]
        )
    if not rows:
        raise ValueError("No frames were recorded.")
    with (folder / "track.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "throw_id",
                "time_s",
                "x_m",
                "y_m",
                "z_m",
                "skew_us",
                "quality",
                "sensor_ns",
            ]
        )
        writer.writerows(rows)
    accepted = len(pairs)
    counts = [len(stream) for stream in session["cameras"]]
    summary = (
        f"Frames {counts[0]} / {counts[1]} · {accepted} matched "
        f"({accepted / session['duration_s']:.1f} pairs/s) · {valid} 3D points · throws/{folder.name}"
    )
    if not accepted:
        summary += " · No synchronised pairs. Check the timing and sync status."
    elif not valid:
        summary += " · No reliable 3D detections. Check lighting and ball visibility in both views."
    elif session.get("scan") and (folder / "detail.npz").is_file():
        detail_count = save_replay(folder, rows)
        summary += f" · Saved scan · {detail_count:,} full-resolution stereo points"
    else:
        if session.get("scan"):
            room = load_room(folder / "room.npz", playback=True)
            source = "Saved scan"
        else:
            source = "Estimated from throw"
            try:
                room = scan_room(folder, pairs, calibration)
            except cv2.error:
                # A failed background match should never cost us the ball replay.
                room = None
        save_compact_view(folder, room, rows)
        if room is None:
            summary += " · Trajectory only · Too little stereo detail for a room scan."
        else:
            summary += f" · {source} · {len(room[0]):,} room points"
    return {
        "replay": bool(valid),
        "summary": summary,
        "diagnostics": recording_diagnostics(session, rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, help="Saved throw folder, default latest"
    )
    folder = parser.parse_args().folder
    if folder is None:
        recordings = sorted(ROOT.glob("*/frames.json"))
        if not recordings:
            parser.error("No recordings yet. Use Record throw in the rectified view.")
        folder = recordings[-1].parent
    print(track(folder)["summary"])
