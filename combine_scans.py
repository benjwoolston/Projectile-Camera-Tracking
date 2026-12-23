"""Compare five compact room scans from a stationary rig, without changing live scans."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from calibration import RectifiedPreview
from cameras import PREVIEW_SIZE
from room import load_room
from throw import interactive_path

WIDTH, HEIGHT = (size // 2 for size in PREVIEW_SIZE)


def tile_ids(xyz, calibration):
    """Recover each point's original 2 × 2 tile in the rectified camera 0 image."""
    rectified = xyz @ calibration.rectification_0.T
    q = calibration.disparity_to_3d
    pixels = rectified[:, :2] * q[2, 3] / rectified[:, 2:] - q[:2, 3]
    x, y = np.rint(pixels).astype(int).T // 2
    ids = y * WIDTH + x
    if (x < 0).any() or (x >= WIDTH).any() or (y < 0).any() or (y >= HEIGHT).any():
        raise ValueError("A point falls outside the calibrated image.")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Expected compact scans with one point per tile.")
    return ids


def combine_tiles(samples, calibration):
    """Average the dominant depth layer at each occupied tile, regardless of scan order."""
    occupied = np.flatnonzero(np.any(samples[:, :, 2] > 0, axis=0))
    values = samples[:, occupied]
    depth = values[:, :, :3] @ calibration.rectification_0[2]
    present = depth > 0
    count = present.sum(axis=0)
    # At longer range a pixel of disparity represents more depth uncertainty.
    q = calibration.disparity_to_3d
    ordered = np.sort(np.where(present, depth, np.inf), axis=0)
    columns = np.arange(len(count))
    lower = ordered[(count - 1) // 2, columns]
    upper = ordered[count // 2, columns]
    middle = (lower + upper) / 2
    tolerance = np.maximum(0.01, 1.5 * abs(q[3, 2] / q[2, 3]) * middle**2)

    # Prefer the majority at this tile. When scans disagree, use neighbouring
    # depths only to select a layer, never as a replacement measurement.
    grid = np.zeros(WIDTH * HEIGHT, np.float32)
    grid[occupied] = middle
    nearby = cv2.medianBlur(grid.reshape(HEIGHT, WIDTH), 5).ravel()[occupied]
    consistent = present & (abs(depth - middle) <= tolerance)
    majority = consistent.sum(axis=0) * 2 > count
    # A midpoint between two conflicting readings is not a measured surface.
    majority &= upper - lower <= tolerance
    centre = np.where(majority, middle, nearby)
    residual = abs(depth - centre)
    agrees = present & (residual <= np.where(majority, tolerance, tolerance / 2))
    # Screen single observations for isolated spikes when a neighbourhood exists.
    isolated = (count == 1) & (nearby > 0) & (abs(middle - nearby) > 3 * tolerance)
    agrees[:, isolated] = False
    # Recompute the centre after rejection so discarded points have no weight.
    keep = agrees.any(axis=0)
    agrees, depth = agrees[:, keep], depth[:, keep]
    centre = np.nanmedian(np.where(agrees, depth, np.nan), axis=0)
    weights = agrees / (1 + (2 * (depth - centre) / tolerance[keep]) ** 2)
    weights /= weights.sum(axis=0)
    fused = (values[:, keep] * weights[:, :, None]).sum(axis=0)
    return fused[:, :3], np.rint(fused[:, 3:]).astype(np.uint8)


def fill_gaps(paths, calibration):
    """Align independent scans by image tile and fuse only compatible measurements."""
    samples = np.zeros((len(paths), WIDTH * HEIGHT, 6))
    for index, path in enumerate(paths):
        if (
            json.loads(path.with_name("calibration.json").read_text())
            != calibration.report
        ):
            raise ValueError(f"Different calibration in {path.parent}")
        xyz, rgb = load_room(path)
        ids = tile_ids(xyz, calibration)
        samples[index, ids, :3] = xyz
        samples[index, ids, 3:] = rgb
        if index == 0:
            yield xyz, rgb
        else:
            yield combine_tiles(samples[: index + 1], calibration)


def compare(paths, output):
    """Save four independent checkpoints in an experiment folder."""
    if len(paths) != 5 or len({p.resolve() for p in paths}) != 5:
        raise ValueError("Choose five distinct scan folders in capture order.")
    calibration = RectifiedPreview(paths[0].with_name("calibration.json"))
    for count, cloud in enumerate(fill_gaps(paths, calibration), 1):
        if count == 4:
            continue
        folder = output / f"scan-{count}"
        folder.mkdir(parents=True)
        xyz, rgb = cloud
        np.savez_compressed(folder / "room.npz", xyz=xyz, rgb=rgb)
        (folder / "calibration.json").write_text(json.dumps(calibration.report))
        interactive_path(folder, [], cloud)
        print(
            f"{count} scan{'s' if count > 1 else ''} · {len(xyz):,} points · {len(xyz) / (WIDTH * HEIGHT):.2%} coverage"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs=5, type=Path)
    paths = [folder / "room.npz" for folder in parser.parse_args().folders]
    output = (
        paths[0].parents[2]
        / "experiments"
        / datetime.now().strftime("combined-%Y%m%d-%H%M%S")
    )
    output.mkdir(parents=True)
    (output / "sources.json").write_text(json.dumps(list(map(str, paths)), indent=2))
    compare(paths, output)
    print(output)
