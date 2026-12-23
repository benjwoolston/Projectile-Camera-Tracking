"""Inspect stereo points and optional surface estimates from a stationary room scan."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from calibration import RectifiedPreview
from cameras import HEIGHT, WIDTH
from room import (
    boundary,
    complete_room,
    connected_points,
    furniture_fill,
    local_surface,
    signed_offsets,
    stable_offsets,
    surface_patches,
    visible_fill,
)


def visible_matches(disparity, direction):
    """Discard points that cross a nearer match in the opposite camera view."""
    # Work left to right regardless of which camera is physically on the left.
    view = disparity if direction > 0 else -disparity[:, ::-1]
    other_x = np.arange(view.shape[1], dtype=np.float32) - view
    # A match further right should still be to the right in the other image.
    # Allow two pixels of jitter and look only along a short stretch of the row.
    nearest = cv2.erode(
        np.where(view > 0, other_x, np.inf), np.ones((3, 81), np.uint8), anchor=(0, 1)
    )
    visible = other_x <= nearest + 2
    return visible if direction > 0 else visible[:, ::-1]


def row_shift(views, direction):
    """Check for a common vertical error without fitting horizontal disparity."""
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.009)
    (left, a), (right, b) = [
        sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        for image in views
    ]
    if min(len(left), len(right)) < 40:
        return 0

    def distinctive(first, second):
        matches = cv2.BFMatcher().knnMatch(first, second, k=2)
        return {
            m.queryIdx: m.trainIdx for m, n in matches if m.distance < 0.76 * n.distance
        }

    reverse = distinctive(b, a)
    matches = [
        (*left[i].pt, *right[j].pt)
        for i, j in distinctive(a, b).items()
        if reverse.get(j) == i and (left[i].pt[0] - right[j].pt[0]) * direction > 0
    ]
    if len(matches) < 40:
        return 0
    x, y, _, v = np.asarray(matches).T
    delta = v - y
    shift = int(np.rint(np.median(delta)))
    agree = np.abs(delta - shift) <= 1.5
    height, width = views[0].shape[:2]
    # Reject a local pattern or inconsistent distortions across the frame.
    if agree.sum() < 40 or agree.mean() < 0.80:
        return 0
    if np.ptp(x[agree]) < width / 3 or np.ptp(y[agree]) < height / 3:
        return 0
    return shift if abs(shift) <= 10 else 0


def align_rows(image, shift):
    """Sample camera 1 at row y + shift. Never wrap the far edge around."""
    if not shift:
        return image
    result = np.zeros_like(image)
    if shift > 0:
        result[:-shift] = image[shift:]
    else:
        result[-shift:] = image[:shift]
    return result


def measured_points(rectified, calibration, shift_rows):
    """Match original pixels in both directions and require agreement across captures."""
    offsets = []
    enhanced = []
    wider = []
    for left, right in rectified:
        views = [left, align_rows(right, shift_rows)]
        offsets.append(signed_offsets(views, calibration, block=9))
        enhanced.append(signed_offsets(views, calibration, block=9, enhance=True))
        half = [
            cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            for im in views
        ]
        wider.append(
            signed_offsets(half, calibration, block=9, enhance=True, scale=0.5)
        )
    q = calibration.disparity_to_3d
    shift = float(q[3, 3] / q[3, 2])
    disparity = stable_offsets(np.stack(offsets), shift)
    contrast = stable_offsets(np.stack(enhanced), shift)
    conflict = (disparity != 0) & (contrast != 0) & (abs(disparity - contrast) > 2)
    disparity = np.where(disparity == 0, contrast, disparity)
    # Wider patches help with faint grain. Keep one observation at its own
    # pixel centre only where the entire full-resolution tile was missing.
    coarse = stable_offsets(np.stack(wider), shift / 2)
    # Repeated door panels can match a different edge at a wider scale.
    wide = (
        cv2.resize(coarse, disparity.shape[::-1], interpolation=cv2.INTER_NEAREST) * 2
    )
    conflict |= (disparity != 0) & (wide != 0) & (abs(disparity - wide) > 3)
    disparity[conflict] = 0
    occupied = (disparity != 0) | conflict
    empty = ~occupied.reshape(coarse.shape[0], 2, coarse.shape[1], 2).any(axis=(1, 3))
    coarse_fixed = np.rint(coarse * 16).astype(np.int16)
    cv2.filterSpeckles(coarse_fixed, 0, 60, 16)
    coarse[~empty | (coarse_fixed == 0)] = 0
    # Reject isolated matches without filling holes or snapping to room planes.
    fixed = np.rint(disparity * 16).astype(np.int16)
    cv2.filterSpeckles(fixed, 0, 40, 16)
    disparity[fixed == 0] = 0
    disparity[::2, ::2] += coarse * 2
    if shift_rows > 0:
        disparity[-shift_rows:] = 0
    elif shift_rows < 0:
        disparity[:-shift_rows] = 0
    disparity[~visible_matches(disparity, q[3, 2])] = 0
    y, x = np.nonzero(disparity)
    z = q[2, 3] / (disparity[y, x] * q[3, 2] + q[3, 3])
    valid = (z >= 0.4) & (z <= 6)
    x, y, z = x[valid], y[valid], z[valid]
    correction = (coarse[y // 2, x // 2] != 0) * 0.5
    rays = np.column_stack(
        (x + correction + q[0, 3], y + correction + q[1, 3], np.full(len(x), q[2, 3]))
    )
    xyz = (rays @ calibration.rectification_0) * (z / q[2, 3])[:, None]
    return xyz, np.column_stack((x, y))


def side_patches(points, colours, front, planes, calibration, size):
    """Fill gaps revealed by rotation and map each estimate back to the crop tool."""
    # Put observations last so they win when a cell also contains a front estimate.
    cloud = np.vstack((front[0], points))
    tint = np.vstack((front[1], colours))
    patches = list(surface_patches(cloud, tint, planes))
    for plane in planes:
        if plane[1][2] > 0.96:
            patches.extend(furniture_fill(points, colours, plane))
    q = calibration.disparity_to_3d
    for patch, rgb, normal in patches:
        if not len(patch):
            continue
        valid = visible_fill(points, patch, normal)
        for centre, outward, _ in planes:
            valid &= (patch - centre) @ outward <= 0.08
        rect = patch @ calibration.rectification_0.T
        valid &= (rect[:, 2] >= 0.4) & (rect[:, 2] <= 6)
        rect = rect[valid]
        uv = np.rint(rect[:, :2] * q[2, 3] / rect[:, 2:] - q[:2, 3]).astype(int)
        inside = ((uv >= 0) & (uv < size)).all(axis=1)
        yield patch[valid][inside], rgb[valid][inside], uv[inside]


def refine_edges(xyz, pixels, photo, calibration, estimates):
    """Add camera-coloured points along edges bracketed by similar depths."""
    extra, colours, locations = estimates
    height, width = photo.shape[:2]
    depth = np.full((height, width), np.inf, np.float32)
    forward = calibration.rectification_0[2]
    u, v = locations.T
    z = extra @ forward
    np.minimum.at(depth, (v, u), z)
    depth[pixels[:, 1], pixels[:, 0]] = xyz @ forward

    # Use the original pixel colour on visible patches. A hidden wall must
    # keep its own colour even when it projects onto the cabinet in front.
    nearest = cv2.erode(depth, np.ones((3, 3), np.uint8))
    visible = (abs(depth[v, u] - z) < 0.025) & (z <= nearest[v, u] + 0.045)
    colours[visible] = photo[v[visible], u[visible], ::-1]
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    contours = cv2.Canny(grey, 24, 55)
    edges = cv2.dilate(contours, np.ones((3, 3), np.uint8))
    y, x = np.nonzero((edges > 0) & ~np.isfinite(depth))
    # Search on both sides of each hole. Interpolate inverse depth on
    # sloping surfaces and leave steps between different objects alone.
    result = np.zeros(len(x), np.float32)
    padded = np.pad(depth, 3, constant_values=np.inf)

    def neighbour(dx, dy):
        """Find the closest original sample up to three pixels away."""
        samples = np.stack([padded[y + 3 + i * dy, x + 3 + i * dx] for i in (1, 2, 3)])
        index = np.isfinite(samples).argmax(axis=0)
        return samples[index, np.arange(len(x))], index + 1

    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        left, a = neighbour(-dx, -dy)
        right, b = neighbour(dx, dy)
        good = (result == 0) & np.isfinite(left) & np.isfinite(right)
        good &= np.maximum(left, right) <= np.minimum(left, right) + 0.045
        result[good] = (a[good] + b[good]) / (
            b[good] / left[good] + a[good] / right[good]
        )

    # Give the contour itself priority over its neighbours on busy scenes.
    keep = np.flatnonzero(result)
    if len(keep) > 60000:
        on_edge = contours[y[keep], x[keep]] > 0
        primary, secondary = keep[on_edge], keep[~on_edge]
        if len(primary) >= 60000:
            secondary, primary = primary, primary[:0]
        pick = np.linspace(0, len(secondary) - 1, 60000 - len(primary), dtype=int)
        keep = np.concatenate((primary, secondary[pick]))
    x, y = x[keep], y[keep]
    q = calibration.disparity_to_3d
    rays = np.column_stack((x + q[0, 3], y + q[1, 3], np.full(len(x), q[2, 3])))
    points = (rays @ calibration.rectification_0) * (result[keep] / q[2, 3])[:, None]
    return (
        np.vstack((extra, points)),
        np.vstack((colours, photo[y, x, ::-1])),
        np.vstack((locations, np.column_stack((x, y)))),
    )


def room_planes(points):
    """Fit walls first so false matches along the skirting cannot tilt the floor."""
    # Equal votes per 25 mm cube stop a textured object dominating a bare wall.
    _, cells = np.unique(np.floor(points / 0.025), axis=0, return_index=True)
    back = boundary(points[cells], 2) or boundary(points, 2)
    floor = None
    if back is not None:
        centre, normal, _ = back
        lower = points[(points[:, 1] > 0.1) & ((points - centre) @ normal < -0.1)]
        if len(lower) >= 300:
            floor = boundary(lower, 1, perpendicular=normal)
    if floor is None:
        floor = boundary(points, 1, perpendicular=back[1] if back else None)
    # A narrow strip of furniture can look like a side wall. Check that
    # the fitted wall extends in depth and meets the floor approximately squarely.
    planes = [p for p in (back, floor) if p is not None]
    for direction in (1, -1):
        wall = boundary(points, 0, direction)
        if wall is None:
            continue
        centre, normal, _ = wall
        support = points[abs((points - centre) @ normal) < 0.04]
        span = np.ptp(np.percentile(support[:, 2], [5, 95]))
        if span > 0.55 and all(
            abs(normal @ p[1]) < 0.12 for p in (back, floor) if p is not None
        ):
            planes.append(wall)
    return planes


def floor_from_edge(points, pixels, photo, calibration, back, side):
    """Estimate a textureless floor from a long edge near the foot of two perpendicular walls."""
    centre, normal, _ = back
    down = np.cross(normal, side[1])
    down /= np.linalg.norm(down)
    down *= np.sign(down[1])
    support = pixels[abs((points - centre) @ normal) < 0.04]
    # Look for a continuous horizontal change near the bottom of the observed wall.
    bottom = int(np.percentile(support[:, 1], 90))
    height, width = photo.shape[:2]
    if bottom <= height // 2:
        return None
    start = max(0, bottom - height // 20)
    strip = photo[start : bottom + height // 20]
    edges = cv2.Canny(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), 30, 75)
    votes = np.count_nonzero(cv2.dilate(edges, np.ones((7, 1), np.uint8)), axis=1)
    if votes.max() < width // 6:
        return None
    row = int(votes.argmax())
    yy, xx = np.nonzero(edges)
    near = abs(yy - row) <= 3
    q = calibration.disparity_to_3d
    rays = (
        np.column_stack(
            (
                xx[near] + q[0, 3],
                yy[near] + start + q[1, 3],
                np.full(near.sum(), q[2, 3]),
            )
        )
        @ calibration.rectification_0
    )
    heights = (centre @ normal) * (rays @ down) / (rays @ normal)
    level = np.median(heights)
    if level <= 0 or np.median(abs(heights - level)) > 0.025:
        return None
    return level * down, down, np.stack((normal, np.cross(normal, down)))


def automatic_detail(xyz, rgb, pixels, photo, calibration, right):
    """Reject unsupported geometry before estimating the missing surfaces."""
    grid = sample_grid(pixels, photo.shape[:2])
    samples = grid[grid >= 0]
    planes = room_planes(xyz[samples])
    if len(planes) >= 2:
        keep = np.ones(len(xyz), bool)
        for centre, normal, _ in planes:
            margin = 0.035 if normal[1] > 0.96 else 0.08
            keep &= (xyz - centre) @ normal <= margin
        if keep.sum() >= 1000:
            # Keep isolated features on supported surfaces, but reject
            # detached clusters floating well in front of the room.
            attached = connected_points(xyz[keep])
            for centre, normal, _ in planes:
                attached |= abs((xyz[keep] - centre) @ normal) < 0.04
            keep[keep] = attached
        # A floor inferred from the image must never discard measurements.
        back = next((p for p in planes if p[1][2] > 0.96), None)
        side = next((p for p in planes if abs(p[1][0]) > 0.96), None)
        if back and side and not any(p[1][1] > 0.96 for p in planes):
            floor = floor_from_edge(
                xyz[samples], pixels[samples], photo, calibration, back, side
            )
            if floor is not None:
                planes.append(floor)
        if keep.sum() >= 1000:
            xyz, rgb, pixels = xyz[keep], rgb[keep], pixels[keep]
    estimates = estimate_surfaces(xyz, pixels, photo, calibration, planes)
    extra, colours, locations = estimates
    valid = np.ones(len(extra), bool)
    for centre, normal, _ in planes:
        valid &= (extra - centre) @ normal < 0.08
    # Check projected colours only on estimated points. Large mismatches
    # often come from painting a nearby object onto the wall behind it.
    q = calibration.disparity_to_3d
    z = extra @ calibration.rectification_0[2]
    disparity = (q[2, 3] / z - q[3, 3]) / q[3, 2]
    u, v = locations.T
    other = np.rint(u - disparity).astype(int)
    valid &= (other >= 0) & (other < right.shape[1])
    other = other.clip(0, right.shape[1] - 1)
    reference = cv2.blur(right, (5, 5))[v, other, ::-1]
    valid &= abs(reference.astype(int) - colours).mean(axis=1) <= 40
    # Do not extend the wall across an occluding piece of furniture just
    # because the same dark colour happens to occur in the other camera.
    for centre, normal, _ in planes:
        if normal[2] <= 0.96:
            continue
        wall = abs((xyz - centre) @ normal) < 0.04
        if not wall.any():
            continue
        low, high = row_bounds(pixels[wall], photo.shape[:2])
        near_wall = abs((extra - centre) @ normal) < 0.08
        valid &= ~near_wall | ((u >= low[v]) & (u <= high[v]))
    return xyz, rgb, pixels, (extra[valid], colours[valid], locations[valid])


def row_bounds(pixels, shape):
    """Bound horizontal extrapolation by the wall seen in nearby image rows."""
    height, width = shape
    low = np.full(height, width, np.float32)
    high = np.full(height, -1, np.float32)
    u, v = pixels.T
    np.minimum.at(low, v, u)
    np.maximum.at(high, v, u)
    window = np.ones((51, 1), np.uint8)
    return cv2.erode(low, window).ravel() - 8, cv2.dilate(high, window).ravel() + 8


def sample_grid(pixels, shape):
    """Let each occupied 3 × 3 tile vote once regardless of texture density."""
    height, width = shape
    grid = np.full(((height + 2) // 3, (width + 2) // 3), -1, np.int32)
    u, v = pixels.T // 3
    grid[v, u] = np.arange(len(pixels))
    return grid


def foreground_panels(points, samples, shape, planes):
    """Find broad, connected faces in front of the walls, including angled doors."""
    if not any(n[2] > 0.96 for _, n, _ in planes):
        return
    foreground = np.ones(len(points), bool)
    for centre, normal, _ in planes:
        foreground &= (points - centre) @ normal < -0.10
    mask = np.zeros(shape, np.uint8)
    mask.flat[samples[foreground]] = 1
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels = cv2.connectedComponents(joined)
    groups = labels.flat[samples]
    for group, count in enumerate(np.bincount(groups[foreground])):
        if not group or count < 500:
            continue
        indices = np.flatnonzero((groups == group) & foreground)
        patch = points[indices]
        # Robustly fit Z = aX + bY + c and reject points on other objects.
        xy = np.column_stack((patch[:, :2], np.ones(len(patch))))
        inliers = np.ones(len(patch), bool)
        for tolerance in (0.14, 0.07, 0.04):
            fit = np.linalg.lstsq(xy[inliers], patch[inliers, 2], rcond=None)[0]
            inliers = abs(xy @ fit - patch[:, 2]) < tolerance
        if inliers.sum() < count * 0.55 or np.linalg.norm(fit[:2]) > 0.8:
            continue
        y, x = np.unravel_index(samples[indices[inliers]], shape)
        hull = cv2.convexHull(np.int32(np.column_stack((x, y))))
        if cv2.contourArea(hull) > 4 * inliers.sum():
            continue
        region = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1)
        yield region.astype(bool), np.array([-fit[0], -fit[1], 1]), fit[2]


def estimate_surfaces(xyz, pixels, photo, calibration, planes):
    """Intersect empty camera rays with measured room planes for display only."""
    # One vote per image tile prevents textured furniture dominating the fit.
    step = 3
    height, width = photo.shape[:2]
    y, x = np.mgrid[:height:step, :width:step]
    y = np.minimum(y + 1, height - 1)
    x = np.minimum(x + 1, width - 1)
    grid = sample_grid(pixels, (height, width))
    occupied = grid >= 0
    samples = grid[occupied]
    points = xyz[samples]
    q = calibration.disparity_to_3d
    rays = np.stack(
        (x + q[0, 3], y + q[1, 3], np.full_like(x, q[2, 3], dtype=float)), axis=-1
    )
    rays = (rays / q[2, 3]) @ calibration.rectification_0
    depth = np.full(x.shape, np.inf)
    surface = np.full(x.shape, -1, np.int8)
    for index, plane in enumerate(planes):
        centre, normal, _ = plane
        support = np.abs((points - centre) @ normal) < 0.04
        if not support.any():
            continue
        # Limit extrapolation to the observed extent plus a small border.
        low, high = np.percentile(pixels[samples[support]], [1, 99], axis=0)
        inside = (x >= low[0] - 48) & (x <= high[0] + 48)
        if normal[2] < 0.96:
            inside &= y >= low[1] - 48
        if normal[1] < 0.96:
            inside &= y <= high[1] + 48
        slope = rays @ normal
        z = np.divide(centre @ normal, slope, out=np.zeros_like(slope), where=slope > 0)
        # At corners, the first surface hit by the ray hides the others.
        valid = inside & (z > 0.4) & (z <= 6)
        closer = valid & (z < depth)
        surface[closer] = index
        depth[closer] = z[closer]

    for region, normal, offset in foreground_panels(
        points, np.flatnonzero(occupied), x.shape, planes
    ):
        z = offset / np.maximum(rays @ normal, 0.001)
        closer = region & (z < depth)
        depth[closer] = z[closer]
        surface[closer] = -1

    # Keep nearby furniture in front of a wall. Extend only a short way
    # from a real match and stop at colour boundaries.
    distance, labels = cv2.distanceTransformWithLabels(
        (~occupied).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(len(samples) + 1, np.int32)
    lookup[labels[occupied]] = samples
    nearest = lookup[labels]
    local = (xyz @ calibration.rectification_0[2])[nearest]
    a, b = pixels[nearest].transpose(2, 0, 1)
    similar = cv2.absdiff(photo[y, x], photo[b, a]).max(axis=2) <= 35
    # Do not spread isolated depth errors across otherwise continuous planes.
    nearby = cv2.boxFilter(occupied.astype(np.float32), -1, (9, 9), normalize=False)
    supported = similar & (nearby[b // step, a // step] >= 6)
    extend = supported & (distance * step <= 54) & (local < depth - 0.09)
    # A true foreground surface needs some neighbours at its own depth.
    measured = np.zeros(x.shape, np.float32)
    measured[occupied] = local[occupied]
    median = cv2.medianBlur(measured, 5)
    extend &= abs(median[b // step, a // step] - local) < 0.1
    # Follow shallow door panels on either side of a wall. Transfer the
    # offset perpendicular to the wall, even when viewed at a grazing angle.
    for index, (centre, normal, _) in enumerate(planes):
        offset = (xyz[nearest] - centre) @ normal
        # Along a floor or side wall, neighbouring rays can differ greatly in
        # Z while hitting the same plane. Copying Z would create a false step.
        extend &= abs(offset) > 0.05
        if abs(normal[1]) > 0.96:
            continue
        # A few pixels can span a whole door moulding at a grazing angle.
        # Fade relief towards the plane instead of copying a sharp step.
        reach = 9 if abs(normal[0]) > 0.96 else 18
        close = (surface == index) & supported & (distance * step <= reach)
        relief = close & (abs(offset) <= 0.08)
        weight = 1 - distance[relief] * step / (reach + step)
        depth[relief] += weight * offset[relief] / (rays[relief] @ normal)
        extend[relief] = False
    depth[extend] = local[extend]
    fill = ~occupied & (depth >= 0.4) & (depth <= 6)
    front = (
        rays[fill] * depth[fill, None],
        photo[y[fill], x[fill], ::-1],
        np.column_stack((x[fill], y[fill])),
    )

    if len(planes) < 2:
        return refine_edges(xyz, pixels, photo, calibration, front)
    colours = photo[pixels[samples, 1], pixels[samples, 0], ::-1]
    sides = side_patches(points, colours, front, planes, calibration, (width, height))
    estimates = tuple(np.vstack(parts) for parts in zip(front, *sides))
    return refine_edges(xyz, pixels, photo, calibration, estimates)


def floor_gaps(mask, cell):
    """Bridge floor strips up to half a metre wide, bounded on opposite sides."""
    radius = round(0.25 / cell)
    # Require neighbouring floor samples so an isolated match cannot anchor a strip.
    supported = mask & (cv2.boxFilter(mask, -1, (5, 5), normalize=False,
                                     borderType=cv2.BORDER_CONSTANT) >= 4)
    padded = np.pad(supported, radius)
    closed = np.zeros_like(padded)
    for size in ((1, 2 * radius + 1), (2 * radius + 1, 1)):
        closed |= cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones(size, np.uint8))
    return closed[radius:-radius, radius:-radius] > 0


def bridge_surfaces(xyz, rgb, estimates, planes, photo, calibration):
    """Close small holes in physical space, including panels seen nearly edge-on."""
    points = np.vstack((estimates[0], xyz))
    colours = np.vstack((estimates[1], rgb))
    q = calibration.disparity_to_3d
    for centre, normal, basis in planes:
        side = abs(normal[0]) > 0.96
        floor = normal[1] > 0.96
        if floor:
            # Align the grid with camera width and depth, independent of which
            # part of the floor has enough texture to dominate the plane fit.
            across = np.cross(normal, [0, 0, 1])
            across /= np.linalg.norm(across)
            basis = np.stack((across, np.cross(across, normal)))
        cell = 0.005 if side else 0.008
        offsets = (points - centre) @ normal
        near = abs(offsets) < (0.016 if floor else 0.045)
        if near.sum() < 300:
            continue
        coords = np.rint((points[near] - centre) @ basis.T / cell).astype(int)
        origin = coords.min(axis=0)
        coords -= origin
        u, v = coords.T
        mask = np.zeros((v.max() + 1, u.max() + 1), np.uint8)
        mask[v, u] = 1
        # Work only between existing samples. Zero padding prevents the
        # closing operation from extending the scan at its outer edges.
        radius = round(0.075 / cell)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        padded = np.pad(mask, radius)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
        closed = closed[radius:-radius, radius:-radius]
        distance, relief = local_surface(mask.shape, u, v, offsets[near], colours[near])
        gaps = (closed > 0) & (distance > 0) & (distance * cell <= 0.075)
        if floor:
            gaps |= floor_gaps(mask, cell) & (mask == 0)
        y, x = np.nonzero(gaps)
        patch = centre + ((np.column_stack((x, y)) + origin) * cell) @ basis
        height = relief[y, x, :1]
        if side or floor:
            # Fade local relief into the fitted surface across wider gaps.
            height = height * np.maximum(0, 1 - distance[y, x, None] * cell / 0.04)
        patch += height * normal
        rect = patch @ calibration.rectification_0.T
        uv = np.rint(rect[:, :2] * q[2, 3] / rect[:, 2:] - q[:2, 3]).astype(int)
        keep = ((uv >= 0) & (uv < photo.shape[1::-1])).all(axis=1)
        keep &= visible_fill(xyz, patch, normal)
        for anchor, outward, _ in planes:
            keep &= (patch - anchor) @ outward <= 0.045
        patch, uv = patch[keep], uv[keep]
        # Keep the grooves and handle in camera colour. At silhouettes the
        # projected pixel can belong to a different object, so use the rim.
        tint = np.rint(relief[y, x, 1:][keep]).astype(np.uint8)
        observed = photo[uv[:, 1], uv[:, 0], ::-1]
        difference = abs(observed.astype(int) - tint).mean(axis=1)
        similar = difference < 35
        if floor:
            # Preserve floorboard grain across shadows, but avoid painting a
            # foreground object onto the floor underneath it.
            front = points[offsets < -0.03] @ calibration.rectification_0.T
            front = front[front[:, 2] > 0]
            image = np.rint(front[:, :2] * q[2, 3] / front[:, 2:] - q[:2, 3]).astype(int)
            image = image[((image >= 0) & (image < photo.shape[1::-1])).all(axis=1)]
            blocked = np.zeros(photo.shape[:2], np.uint8)
            blocked[image[:, 1], image[:, 0]] = 1
            blocked = cv2.dilate(blocked, np.ones((9, 9), np.uint8))
            similar = (difference < 75) & (blocked[uv[:, 1], uv[:, 0]] == 0)
        tint[similar] = observed[similar]
        yield patch, tint, uv


def furniture_shells(xyz, rgb, pixels, shape, calibration, planes):
    """Infer closed furniture only from a broad front and a measured side return."""
    back = next((p for p in planes if p[1][2] > 0.96), None)
    floor = next((p for p in planes if p[1][1] > 0.96), None)
    if not back or not floor:
        return
    grid = sample_grid(pixels, shape)
    samples = grid[grid >= 0]
    down = floor[1]
    wall_gap = (back[0] - xyz) @ back[1]
    q = calibration.disparity_to_3d
    for region, normal, offset in foreground_panels(
        xyz[samples], np.flatnonzero(grid >= 0), grid.shape, planes
    ):
        if abs(normal @ down) > 0.12:
            continue
        across = np.cross(down, normal)
        across /= np.linalg.norm(across)
        axes = np.stack([across, down, np.cross(across, down)])
        x, y, z = (xyz @ axes.T).T
        face = region[pixels[:, 1] // 3, pixels[:, 0] // 3]
        face &= abs(xyz @ normal - offset) < 0.04
        if face.sum() < 500:
            continue
        # Use horizontal bands with support across the face. Thin legs or
        # objects standing on the top must not set its vertical limits.
        left, right = np.percentile(x[face], [0.5, 99.5])
        if right - left < 0.20:
            continue
        bands = np.arange(y[face].min(), y[face].max() + 0.01, 0.01)
        counts, *_ = np.histogram2d(
            y[face], x[face], bins=(bands, np.linspace(left, right, 13))
        )
        full = np.flatnonzero((counts > 0).sum(axis=1) >= 8)
        if len(full) < 18 or len(full) < 0.8 * (full[-1] - full[0]):
            continue
        top, bottom = bands[full[0]], bands[full[-1] + 1]
        front = np.median(z[face])
        # A wall behind the object or the floor beneath it cannot supply
        # evidence of the cabinet depth. Require a tall return at one edge.
        ends = []
        edge_offsets = np.zeros(2)
        for i, edge in enumerate((left, right)):
            side = (abs(x - edge) < 0.055) & (y > top) & (y < bottom)
            side &= (z > front + 0.12) & (wall_gap > 0.05)
            if side.sum() < 30:
                continue
            end = np.percentile(z[side], 90)
            support = side & (abs(z - end) < 0.04)
            if support.sum() < 20 or np.ptp(y[support]) < (bottom - top) * 0.45:
                continue
            ends.append(end)
            edge_offsets[i] = np.median(x[support]) - edge
        if not ends or np.ptp(ends) > 0.06:
            continue
        rear = np.median(ends)
        # Reuse the rim colour for hidden surfaces. Never texture the top
        # with the camera's view of the front or the wall behind it.
        low, high = [left, top, front], [right, bottom, rear]
        for axis, edge in ((1, top), (1, bottom), (0, left), (0, right), (2, rear)):
            steps = [
                [edge] if k == axis else np.linspace(a, b, int(np.ceil((b-a)/0.008))+1)
                for k, (a, b) in enumerate(zip(low, high))
            ]
            local = np.stack(np.meshgrid(*steps), axis=-1).reshape(-1, 3)
            # Let the far corners meet the observed side rather than forcing
            # the rear edge to have exactly the width of the visible front.
            change = np.interp(local[:, 0], [left, right], edge_offsets)
            local[:, 0] += change * (local[:, 2] - front) / (rear - front)
            patch = local @ axes
            inside = (patch - back[0]) @ back[1] < 0
            inside &= (patch - floor[0]) @ down < 0
            inside &= visible_fill(xyz[samples], patch, axes[axis])
            patch = patch[inside]
            rect = patch @ calibration.rectification_0.T
            uv = np.rint(rect[:, :2] * q[2, 3] / rect[:, 2:] - q[:2, 3]).astype(int)
            in_view = ((uv >= 0) & (uv < shape[::-1])).all(axis=1)
            rim = face & (abs((x, y, z)[axis] - edge) < 0.025)
            colour = np.median(rgb[rim if rim.any() else face], axis=0).astype(np.uint8)
            yield patch[in_view], np.tile(colour, (in_view.sum(), 1)), uv[in_view]


def save_detail(
    folder, xyz, rgb, pixels, photo, label, calibration, *,
    estimates, right, shift, inferred, trajectory=None,
):
    """Embed calibrated coordinates, image locations and colours in an offline viewer."""
    size = (WIDTH, HEIGHT)
    template = Path(__file__).with_name("detail.html").read_text()
    template = template.replace("__TRAJECTORY__", json.dumps(trajectory, allow_nan=False))
    template = template.replace("__MEASURED__", str(len(xyz)))
    extra, colours, locations = estimates
    xyz = np.vstack((xyz, extra))
    rgb = np.vstack((rgb, colours))
    pixels = np.vstack((pixels, locations)) if pixels is not None else np.empty((0, 2))
    q = calibration.disparity_to_3d
    projection = dict(
        hasPhotos=photo is not None,
        rotation=calibration.rectification_0.ravel().tolist(),
        focal=float(q[2, 3]), cx=float(-q[0, 3]), cy=float(-q[1, 3]),
        baseline=float(1 / q[3, 2]), shift=shift,
        inferred=inferred,
    )
    template = template.replace("__PROJECTION__", json.dumps(projection))
    for token, array in [
        ("PHOTO", photo if photo is not None else b""),
        ("RIGHT", right if right is not None else b""),
        ("XYZ", xyz.astype("<f4")),
        ("RGB", rgb.astype("u1")),
        ("UV", pixels.astype("<u2")),
    ]:
        raw = np.ascontiguousarray(array).tobytes()
        template = template.replace(f"__{token}__", base64.b64encode(raw).decode())
    template = template.replace("__SIZE__", str(list(size))).replace("__LABEL__", label)
    name = "detail.html" if trajectory is None else "replay.html"
    (folder / name).write_text(template)


def save_compact_view(folder, room, rows=None):
    """Reuse the room viewer for compact clouds and throws without reference photos."""
    empty = np.empty((0, 3)), np.empty((0, 3), np.uint8)
    (xyz, rgb), extra = complete_room(room) if room is not None else (empty, None)
    label = f"{len(xyz):,} compact room points" if len(xyz) else "Trajectory only"
    save_detail(
        folder, xyz, rgb, None, None, label,
        RectifiedPreview(folder / "calibration.json", size=(WIDTH, HEIGHT)),
        estimates=(*(extra or empty), None), right=None, shift=0, inferred=0,
        trajectory=None if rows is None else [row[1:5] for row in rows],
    )


def reference_photos(rectified):
    """Use the same median reference images for scans and recorded throws."""
    return [np.median(images, axis=0).astype(np.uint8) for images in zip(*rectified)]


def rectified_pairs(pairs, cal):
    """Rectify all five original stereo pairs at sensor resolution."""
    return [
        [cv2.remap(image, *maps, cv2.INTER_LINEAR) for image, maps in zip(pair, cal.maps)]
        for pair in pairs
    ]


def save_replay(folder, rows):
    """Keep missing measurements as breaks and use the original camera 0 axes."""
    track = [row[1:5] for row in rows]
    cal = RectifiedPreview(folder / "calibration.json", size=(WIDTH, HEIGHT))
    with np.load(folder / "detail.npz", allow_pickle=False) as data:
        xyz = data["xyz"]
        save_detail(
            folder, xyz, data["rgb"], data["uv"], data["photo"],
            f"{len(xyz):,} stereo points · Measured throw", cal,
            estimates=(data["estimated_xyz"], data["estimated_rgb"], data["estimated_uv"]),
            right=data["right"], shift=int(data["row_shift_px"]),
            inferred=int(data["inferred_count"]), trajectory=track,
        )
    return len(xyz)


def playback_sample(xyz, rgb, pixels, estimates):
    """Take one point per four-pixel square, keeping the two layers separate."""
    extra, colours, locations = estimates
    u, v = np.vstack((pixels, locations)).T // 4
    _, first = np.unique(v * (WIDTH // 4) + u, return_index=True)
    direct = first[first < len(xyz)]
    fill = first[first >= len(xyz)] - len(xyz)
    return xyz[direct], rgb[direct], (extra[fill], colours[fill])


def build_detail(folder, pairs):
    """Fit the scan once and use the same coordinates throughout playback."""
    cal = RectifiedPreview(folder / "calibration.json", size=(WIDTH, HEIGHT))
    rectified = rectified_pairs(pairs, cal)
    photo, right = reference_photos(rectified)
    shift = row_shift((photo, right), cal.disparity_to_3d[3, 2])
    xyz, pixels = measured_points(rectified, cal, shift)
    rgb = photo[pixels[:, 1], pixels[:, 0], ::-1]
    if len(xyz) < WIDTH * HEIGHT * 0.01:
        raise ValueError("Too few stable matches. Check lighting, focus and alignment.")
    xyz, rgb, pixels, estimates = automatic_detail(
        xyz, rgb, pixels, photo, cal, align_rows(right, shift)
    )
    if shift:
        rows = estimates[2][:, 1] + shift
        estimates = tuple(a[(rows >= 0) & (rows < HEIGHT)] for a in estimates)
    grid = sample_grid(pixels, photo.shape[:2])
    planes = room_planes(xyz[grid[grid >= 0]])
    bridges = bridge_surfaces(xyz, rgb, estimates, planes, photo, cal)
    estimates = tuple(np.vstack(parts) for parts in zip(estimates, *bridges))
    room = playback_sample(xyz, rgb, pixels, estimates)
    filled_tiles = len(room[2][0])
    shells = list(furniture_shells(xyz, rgb, pixels, photo.shape[:2], cal, planes))
    inferred = sum(len(points) for points, _, _ in shells)
    if inferred:
        estimates = tuple(np.vstack(parts) for parts in zip(estimates, *shells))
        # Hidden faces share camera pixels with their fronts. Sample them
        # in 3D, otherwise every one would lose the playback tile vote.
        hidden = estimates[0][-inferred:]
        _, pick = np.unique(np.floor(hidden / 0.016), axis=0, return_index=True)
        fill = tuple(
            np.vstack((a, b[-inferred:][pick])) for a, b in zip(room[2], estimates)
        )
        room = (*room[:2], fill)
    label = "1536 × 864 stereo · five pairs"
    if shift:
        label += f" · Camera 1 row offset {shift:+d} px applied to scan only. Check calibration."
    if inferred:
        label += " Hidden furniture faces are inferred."
    photo, right = [cv2.imencode(".jpg", im)[1] for im in (photo, right)]
    save_detail(
        folder, xyz, rgb, pixels, photo, label, cal,
        estimates=estimates, right=right, shift=shift, inferred=inferred,
    )
    np.savez_compressed(
        folder / "detail.npz", xyz=xyz, rgb=rgb, uv=pixels,
        estimated_xyz=estimates[0], estimated_rgb=estimates[1],
        estimated_uv=estimates[2], row_shift_px=shift, inferred_count=inferred,
        photo=photo, right=right,
    )
    return room, len(xyz), shift, filled_tiles
