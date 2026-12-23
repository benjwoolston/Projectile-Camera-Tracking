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
from detail import build_detail, rectified_pairs, reference_photos, save_replay
from room import boundary, capture_room, complete_room, load_room, scan_room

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


def add_room(figure, room):
    """Separate the fitted wall and floor points so they can be hidden."""
    scanned, extra = complete_room(room)
    right = boundary(scanned[0], 0) if extra is not None else None
    layers = []
    for name, cloud in (("Room", scanned), ("Estimated fill", extra)):
        if cloud is None:
            continue
        if right is None:
            layers.append((name, cloud))
            continue
        centre, normal, _ = right
        xyz, rgb = cloud
        side = np.abs((xyz - centre) @ normal) <= 0.085
        layers.append((name, (xyz[~side], rgb[~side])))
        if side.any():
            label = "Right wall" if name == "Room" else "Right wall fill"
            layers.append((label, (xyz[side], rgb[side])))
    for name, cloud in layers:
        xyz, rgb = cloud
        x, y, z = np.round(xyz, 3).T
        figure.add_scatter3d(
            x=x.tolist(),
            y=z.tolist(),
            z=(-y).tolist(),
            name=name,
            legendgroup="Side" if name.startswith("Right wall") else name,
            showlegend=name != "Right wall fill",
            mode="markers",
            hovertemplate="Right X %{x:.3f} m<br>Forward Z %{y:.3f} m<br>Up −Y %{z:.3f} m<extra></extra>"
            if name in ("Room", "Right wall")
            else None,
            hoverinfo="skip" if "fill" in name.lower() else None,
            marker={
                "size": 2,
                "opacity": 1.0,
                "color": [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb],
            },
        )
    figure.update_scenes(
        aspectmode="data", camera_eye={"x": 0.55, "y": -1.55, "z": 0.53}
    )
    figure.update_layout(
        legend={"orientation": "h", "x": 0, "y": 1.02, "groupclick": "togglegroup"},
    )


def add_time_slider(figure, rows):
    """Move a single marker between measured points without filling gaps."""
    points = [row for row in rows if row[2] is not None]
    if len(points) < 2:
        return
    marker_index = len(figure.data)
    first = points[0]
    figure.add_scatter3d(
        x=[first[2]],
        y=[first[4]],
        z=[-first[3]],
        name="Ball",
        mode="markers",
        marker={"size": 8, "color": "#ff801b", "line": {"color": "white", "width": 2}},
        hoverinfo="skip",
        showlegend=False,
    )
    steps = [
        {
            "method": "restyle",
            "label": f"{time:.3f}",
            "value": str(time),
            "args": [{"x": [[x]], "y": [[z]], "z": [[-y]]}, [marker_index]],
        }
        for _, time, x, y, z, *_ in points
    ]
    figure.update_layout(
        sliders=[
            {
                "steps": steps,
                "currentvalue": {"prefix": "Measured time  ", "suffix": " s"},
                "ticklen": 0,
                "font": {"size": 10},
                "len": 0.82,
                "x": 0.16,
            }
        ]
    )

    figure.layout.updatemenus += (
        {
            "type": "buttons",
            "showactive": False,
            "bgcolor": "#233238",
            "x": 0,
            "xanchor": "left",
            "y": 0,
            "yanchor": "top",
            "pad": {"t": 20},
            "buttons": [{"label": "▶ Play", "method": "skip"}],
        },
    )


def interactive_path(folder, rows, room=None):
    """Save a self-contained, rotatable graph for the viewer and offline use."""
    import plotly.graph_objects as go

    figure = go.Figure()
    if room is not None and not rows:
        add_room(figure, room)
        title = "Room scan · Toggle layers in the legend"
    elif any(row[2] is not None for row in rows):
        # Keep blanks in the series so a missed detection breaks the line.
        figure.add_scatter3d(
            x=[row[2] for row in rows],
            y=[row[4] for row in rows],
            z=[-row[3] if row[3] is not None else None for row in rows],
            name="Trajectory",
            mode="lines+markers",
            connectgaps=False,
            line={"color": "#6ee5cf", "width": 4},
            marker={
                "color": [row[1] or 0 for row in rows],
                "size": 4,
                "colorscale": "Plasma",
                "colorbar": {"title": "Time (s)"},
            },
            hovertemplate=(
                "%{marker.color:.3f} s<br>Right X %{x:.3f} m"
                "<br>Forward Z %{y:.3f} m<br>Up −Y %{z:.3f} m<extra></extra>"
            ),
        )
        if room is not None:
            add_room(figure, room)
        add_time_slider(figure, rows)
        title = "Drag to rotate · Scroll to zoom · Hover for coordinates"
    else:
        title = "No valid 3D detections"
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
    if figure.data:
        figure.update_scenes(
            xaxis_title="Right X (m)",
            yaxis_title="Forward Z (m)",
            zaxis_title="Up −Y (m)",
            dragmode="orbit",
        )
    figure.update_layout(
        template="plotly_dark",
        showlegend=room is not None,
        paper_bgcolor="#101315",
        title={"text": title, "font": {"size": 14}},
        margin={"l": 0, "r": 0, "b": 0, "t": 110},
    )
    playback = None
    if figure.layout.sliders:
        playback = Path(__file__).with_name("playback.js").read_text()
        playback += "\nenablePlayback(document.getElementById('{plot_id}'));"
    figure.write_html(
        folder / "path.html",
        post_script=playback,
        config={"scrollZoom": True, "displaylogo": False},
    )
    # Room scans open detail.html directly. Only throws need a plot in the response.
    if rows and figure.data:
        return json.loads(figure.to_json())


def plot_path(folder, rows, room=None):
    """Plot measured XYZ in camera 0 coordinates. Broken lines indicate gaps."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5), layout="constrained")
    ax = figure.add_subplot(projection="3d", computed_zorder=False)
    ax.set_box_aspect(None, zoom=0.86)
    positions = np.array([row[2:5] for row in rows], dtype=float).reshape(-1, 3)
    x, y, z = positions.T
    if room is not None:
        (xyz, rgb), extra = complete_room(room)
        if extra is not None:
            xyz = np.vstack((xyz, extra[0]))
            rgb = np.vstack((rgb, extra[1]))
        rx, ry, rz = xyz.T
        ax.scatter(
            rx,
            rz,
            -ry,
            c=rgb / 255,
            s=3,
            alpha=0.85,
            linewidths=0,
            depthshade=False,
            zorder=1,
        )
        bounds = np.vstack([xyz, positions[np.isfinite(x)]])
        ax.set_box_aspect(np.maximum(np.ptp(bounds, axis=0)[[0, 2, 1]], 0.1), zoom=0.90)
    if np.isfinite(x).any():
        ax.plot(x, z, -y, color="#568c99", linewidth=1)
        points = ax.scatter(
            x, z, -y, c=[row[1] for row in rows], cmap="plasma", s=14, zorder=4
        )
        figure.colorbar(points, ax=ax, label="Time (s)", shrink=0.65, pad=0.09)
        ax.locator_params(nbins=4)
        ax.view_init(elev=28, azim=-60)
    elif room is None:
        ax.text2D(0.05, 0.9, "No valid 3D detections", transform=ax.transAxes)
    ax.set(
        xlabel="Right X (m)",
        ylabel="Forward Z (m)",
        zlabel="Up −Y (m)",
        title="Room scan"
        if not rows
        else "Measured ball path in the visible room"
        if room is not None
        else "Measured ball path",
    )
    ax.zaxis.labelpad = 16
    figure.savefig(folder / "path.png", dpi=130)


def create_scan(calibration, capture):
    """Publish a reusable scan only after capture and both plots succeed."""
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
    plot_path(folder, [], room)
    interactive_path(folder, [], room)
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
    """Rebuild the CSV and plot using only the saved files, without SSH."""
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
    room = None
    if valid and session.get("scan"):
        room = load_room(folder / "room.npz", playback=True)
    elif valid:
        try:
            room = scan_room(folder, pairs, calibration)
        except cv2.error:
            # A failed background match should never cost us the ball graph.
            room = None
    plot_path(folder, rows, room)
    plot = interactive_path(folder, rows, room)
    counts = [len(stream) for stream in session["cameras"]]
    summary = (
        f"Frames {counts[0]} / {counts[1]} · {accepted} matched "
        f"({accepted / session['duration_s']:.1f} pairs/s) · {valid} 3D points · throws/{folder.name}"
    )
    detail_count = 0
    if not accepted:
        summary += " · No synchronised pairs. Check the timing and sync status."
    elif not valid:
        summary += " · No reliable 3D detections. Check lighting and ball visibility in both views."
    elif session.get("scan") and (folder / "detail.npz").is_file():
        detail_count = save_replay(folder, rows)
        summary += f" · Saved scan · {detail_count:,} full-resolution stereo points"
    elif room is None:
        summary += " · Too little stereo detail for a room scan."
    else:
        source = "Saved scan" if session.get("scan") else "Estimated from throw"
        summary += (
            f" · {source} · {len(room[0]):,} room points · Toggle layers in the legend."
        )
    return {
        "replay": bool(detail_count),
        "summary": summary,
        "plot": plot,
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
