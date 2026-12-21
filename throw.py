"""Record one full-size burst and reconstruct it offline on the Mac."""

import argparse
import csv
import json
import queue
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ball import find_ball, triangulate
from calibration import RectifiedPreview
from cameras import HEIGHT, THROW_END, THROW_SECONDS, WIDTH

ROOT = Path(__file__).resolve().parent / "throws"


def record(snapshots, send, calibration, fps, limit_us):
    """Keep both streams and a copy of the exact calibration used for this throw."""
    folder = ROOT / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    (folder / "calibration.json").write_text(json.dumps(calibration.report, indent=2))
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
    }
    (folder / "frames.json").write_text(json.dumps(session, indent=2))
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


def interactive_path(folder, rows):
    """Save a self-contained, rotatable graph for the viewer and offline use."""
    import plotly.graph_objects as go

    figure = go.Figure()
    if any(row[2] is not None for row in rows):
        # Keep blanks in the series so a missed detection breaks the line.
        figure.add_scatter3d(
            x=[row[2] for row in rows],
            y=[row[4] for row in rows],
            z=[-row[3] if row[3] is not None else None for row in rows],
            mode="lines+markers",
            connectgaps=False,
            line={"color": "#66999c", "width": 3},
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
        figure.update_scenes(
            xaxis_title="Right X (m)",
            yaxis_title="Forward Z (m)",
            zaxis_title="Up −Y (m)",
            dragmode="orbit",
        )
        title = "Drag to rotate · Scroll to zoom · Hover for coordinates"
    else:
        title = "No valid 3D detections"
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101315",
        title={"text": title, "font": {"size": 14}},
        margin={"l": 0, "r": 0, "b": 0, "t": 60},
    )
    figure.write_html(
        folder / "path.html", config={"scrollZoom": True, "displaylogo": False}
    )
    # Send only the coordinates and layout to the viewer, not another copy of Plotly.
    return json.loads(figure.to_json()) if figure.data else None


def plot_path(folder, rows):
    """Plot measured XYZ in camera 0 coordinates. Broken lines indicate gaps."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5), layout="constrained")
    ax = figure.add_subplot(projection="3d")
    ax.set_box_aspect(None, zoom=0.86)
    positions = np.array([row[2:5] for row in rows], dtype=float)
    x, y, z = positions.T
    if np.isfinite(x).any():
        ax.plot(x, z, -y, color="#568c99", linewidth=1)
        points = ax.scatter(x, z, -y, c=[row[1] for row in rows], cmap="plasma", s=22)
        figure.colorbar(points, ax=ax, label="Time (s)", shrink=0.65, pad=0.09)
        ax.locator_params(nbins=4)
        ax.view_init(elev=22, azim=-65)
    else:
        ax.text2D(0.05, 0.9, "No valid 3D detections", transform=ax.transAxes)
    ax.set(
        xlabel="Right X (m)",
        ylabel="Forward Z (m)",
        zlabel="Up −Y (m)",
        title="Measured ball path",
    )
    ax.zaxis.labelpad = 16
    figure.savefig(folder / "path.png", dpi=130)


def track(folder):
    """Rebuild the CSV and plot using only the saved files, without SSH."""
    folder = Path(folder)
    session = json.loads((folder / "frames.json").read_text())
    calibration = RectifiedPreview(folder / "calibration.json")
    rows = []
    first = previous = None
    accepted = valid = 0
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
            accepted += 1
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
    plot_path(folder, rows)
    plot = interactive_path(folder, rows)
    counts = [len(stream) for stream in session["cameras"]]
    summary = (
        f"Frames {counts[0]} / {counts[1]} · {accepted} matched "
        f"({accepted / session['duration_s']:.1f} pairs/s) · {valid} 3D points · throws/{folder.name}"
    )
    if not accepted:
        summary += " · No synchronised pairs. Check the timing and sync status."
    elif not valid:
        summary += " · No reliable 3D detections. Check lighting and ball visibility in both views."
    return {"summary": summary, "plot": plot}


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
