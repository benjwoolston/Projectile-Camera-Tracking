"""Reconstruct visible surfaces from a fixed stereo camera pair on the Mac."""

import json

import cv2
import numpy as np

from cameras import HEIGHT, PREVIEW_SIZE, WIDTH


def background(folder, pairs, calibration):
    """Combine up to seven stereo pairs so the moving ball usually disappears."""
    samples = []
    for i in np.linspace(0, len(pairs) - 1, min(7, len(pairs)), dtype=int):
        views = []
        for frame, maps in zip(pairs[i], calibration.maps):
            image = cv2.imread(str(folder / frame["file"]), cv2.IMREAD_REDUCED_COLOR_2)
            if image is None or image.shape[1::-1] != PREVIEW_SIZE:
                break
            views.append(cv2.remap(image, *maps, cv2.INTER_LINEAR))
        if len(views) == 2:
            samples.append(views)
    if not samples:
        return None
    return np.median(samples, axis=0).astype(np.uint8)


def disparity(left, right, block=7):
    """Find horizontal offsets, keeping only matches confirmed in both directions."""
    # Padding lets OpenCV search near the image edge. Reject matches in the padding.
    span = left.shape[1] // 3  # 256, 128 or 64 at the scan scales
    matcher = cv2.StereoSGBM_create(
        numDisparities=span,
        blockSize=block,
        P1=8 * block**2,
        P2=32 * block**2,
        uniquenessRatio=12,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    def offsets(a, b):
        """Return subpixel disparity in the original pixel grid."""
        a, b = [
            cv2.copyMakeBorder(im, 0, 0, span, 0, cv2.BORDER_REPLICATE) for im in (a, b)
        ]
        return matcher.compute(a, b)[:, span:].astype(np.float32) / 16

    forward = offsets(left, right)
    reverse = offsets(right[:, ::-1], left[:, ::-1])[:, ::-1]
    y, x = np.indices(left.shape)
    other = x - np.rint(forward).astype(int)
    valid = (other >= 0) & (forward > 0)
    valid &= np.abs(reverse[y, other.clip(0, left.shape[1] - 1)] - forward) <= 1
    # Reject featureless regions.
    texture = cv2.morphologyEx(left, cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
    detailed = texture >= (3 if block == 9 else 5)
    valid &= detailed
    forward[~valid] = 0
    return forward


def scan_room(folder, pairs, calibration):
    """Return measured coloured points in camera 0 metres, or None for weak scans."""
    views = background(folder, pairs, calibration)
    if views is None:
        return None
    offsets = signed_offsets(views, calibration)
    return point_cloud(offsets, views[0], calibration)[0]


def signed_offsets(views, calibration, block=7, enhance=False):
    """Respect the calibrated direction of the stereo baseline."""
    left, right = [cv2.cvtColor(view, cv2.COLOR_BGR2GRAY) for view in views]
    if enhance:
        # Reveal faint grain only during matching. Keep the original colour image.
        left, right = [
            cv2.addWeighted(im, 3, cv2.blur(im, (31, 31)), -3, 128)
            for im in (left, right)
        ]
    # If camera 1 is on the left, the expected horizontal offset is negative.
    sign = np.sign(calibration.disparity_to_3d[3, 2])
    if sign < 0:
        return -disparity(left[:, ::-1], right[:, ::-1], block)[:, ::-1]
    return disparity(left, right, block)


def clean_depth(depth):
    """Reject small depth islands and fill short gaps between similar depths in mm."""
    # Avoid letting a few extremely distant matches stretch the whole graph.
    depth = np.where((depth >= 400) & (depth <= 6000), depth, 0).astype(np.int16)
    if not depth.any():
        return depth, depth > 0
    far = np.percentile(depth[depth > 0], 99) + 200
    depth[depth > far] = 0
    # Discard islands of up to 220 pixels separated by depth jumps over 70 mm.
    cv2.filterSpeckles(depth, 0, 220, 70)
    result = depth.copy()
    # Always use the original neighbours. Filled pixels cannot extend another gap.
    for source, target in ((depth, result), (depth.T, result.T)):
        x = np.arange(source.shape[1])
        left = np.maximum.accumulate(np.where(source > 0, x, -1), axis=1)
        right = np.minimum.accumulate(np.where(source > 0, x, len(x))[:, ::-1], axis=1)[
            :, ::-1
        ]
        y, col = np.nonzero(
            (target == 0) & (left >= 0) & (right < len(x)) & (right - left <= 25)
        )
        lo, hi = left[y, col], right[y, col]
        a, b = source[y, lo], source[y, hi]
        close = np.abs(a - b) <= 100
        estimate = a + (b - a) * (col - lo) / (hi - lo)
        target[y[close], col[close]] = np.rint(estimate[close])
    return result, (depth == 0) & (result > 0)


def compact_cloud(depth, colour, calibration):
    """Keep one supported camera ray per 2 × 2 tile, preferring original matches."""
    cleaned, filled = clean_depth(depth)
    supported = cleaned > 0
    coverage = 100 * supported.mean()
    interpolated = 100 * filled.mean()
    if supported.sum() < 300:
        return None, (coverage, interpolated)
    height, width = depth.shape
    # Rank direct matches above interpolated samples and empty pixels.
    rank = supported.astype(np.uint8) * 2 - filled.astype(np.uint8)
    tiles = (
        rank.reshape(height // 2, 2, width // 2, 2)
        .transpose(0, 2, 1, 3)
        .reshape(height // 2, width // 2, 4)
    )
    y, x = np.nonzero(tiles.max(axis=2))
    pick = tiles[y, x].argmax(axis=1)
    y, x = y * 2 + pick // 2, x * 2 + pick % 2
    # Unproject the rectified ray at its cleaned depth, then undo the rectification.
    q = calibration.disparity_to_3d
    z = cleaned[y, x] / 1000
    xyz = np.column_stack(((x + q[0, 3]) * z / q[2, 3], (y + q[1, 3]) * z / q[2, 3], z))
    room = (xyz @ calibration.rectification_0, colour[y, x, ::-1])
    return room, (coverage, interpolated)


def point_cloud(offsets, colour, calibration):
    """Convert horizontal stereo offsets to rectified depth in millimetres."""
    q = calibration.disparity_to_3d
    depth = np.zeros_like(offsets)
    np.divide(
        1000 * q[2, 3], offsets * q[3, 2] + q[3, 3], where=offsets != 0, out=depth
    )
    return compact_cloud(np.rint(depth), colour, calibration)


def stable_offsets(samples):
    """Keep pixels where at least three of five offsets agree within one pixel."""
    centre = np.median(samples, axis=0)
    agrees = (samples != 0) & (np.abs(samples - centre) <= 1)
    centre[agrees.sum(axis=0) < 3] = 0
    return centre


def measure_offsets(pairs, calibration, block, enhance=False):
    """Require each match to agree across captures at its own resolution."""
    samples = [signed_offsets(pair, calibration, block, enhance) for pair in pairs]
    return stable_offsets(np.stack(samples))


def fill_gaps(fine, normal, enhanced, scale):
    """Use coarser stereo matches only where they agree with nearby finer depths."""
    conflict = (normal != 0) & (enhanced != 0) & (np.abs(normal - enhanced) > 1)
    extra = np.where(conflict, 0, np.where(normal != 0, normal, enhanced))
    if scale > 1:
        # A shift of one reduced pixel is a shift of 'scale' full-size pixels.
        # Each colour pixel keeps its camera ray and shares the patch's depth.
        extra = cv2.resize(
            extra * scale, fine.shape[::-1], interpolation=cv2.INTER_NEAREST
        )
        # Avoid extending a foreground object across its depth boundary.
        disagree = (fine != 0) & (np.abs(fine - extra) > 1.5 * scale)
        kernel = np.ones((scale + 1, scale + 1), np.uint8)
        extra[cv2.dilate(disagree.astype(np.uint8), kernel) != 0] = 0
    return np.where(fine == 0, extra, fine)


def dense_offsets(pairs, calibration):
    """Start at full detail, then cover progressively wider areas of the room."""
    fine = np.zeros(PREVIEW_SIZE[::-1], np.float32)
    for scale in (1, 2, 4):
        size = (PREVIEW_SIZE[0] // scale, PREVIEW_SIZE[1] // scale)
        views = (
            pairs
            if scale == 1
            else [
                [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in pair]
                for pair in pairs
            ]
        )
        normal = measure_offsets(views, calibration, 9)
        enhanced = measure_offsets(views, calibration, 9, enhance=True)
        fine = fill_gaps(fine, normal, enhanced, scale)
    return fine


def capture_room(calibration, capture):
    """Scan a static room using five synchronised uncompressed stereo pairs."""
    if json.loads(calibration.path.read_text()) != calibration.report:
        raise ValueError("Calibration changed. Restart the viewer before scanning.")
    pairs = []
    for _ in range(5):
        views = []
        for (pixels, _settings), maps in zip(capture(), calibration.maps):
            image = np.frombuffer(pixels, np.uint8).reshape(HEIGHT, WIDTH, 3)
            reduced = cv2.resize(image, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
            views.append(cv2.remap(reduced, *maps, cv2.INTER_LINEAR))
        pairs.append(views)
    stable = dense_offsets(pairs, calibration)
    colour = np.median([pair[0] for pair in pairs], axis=0).astype(np.uint8)
    room, (coverage, filled) = point_cloud(stable, colour, calibration)
    if room is None or coverage - filled < 1:
        raise ValueError(
            "Too few stable matches. Keep the scene still and check lighting and focus."
        )
    return room, (coverage, filled)


def saved_scan(calibration):
    """Find the latest completed scan made with these exact calibration parameters."""
    scans = calibration.path.parent / "scans"
    for path in sorted(scans.glob("*/room.npz"), reverse=True):
        if (
            json.loads((path.parent / "calibration.json").read_text())
            == calibration.report
        ):
            return path
    return None


def load_room(path):
    """Read the frozen scan that travelled with a throw."""
    with np.load(path, allow_pickle=False) as data:
        return data["xyz"], data["rgb"]


def boundary(points, axis, direction=1):
    """Find a broad, nearly axis-aligned outer plane using robust consensus."""
    rng = np.random.default_rng(7)
    coordinates = direction * points[:, axis]
    outer = points[coordinates >= np.percentile(coordinates, 70)]
    sample = outer[rng.integers(len(outer), size=1500)]
    a, b, c = sample[rng.integers(len(sample), size=(3, 150))]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    distance = sample @ normals.T - (a * normals).sum(axis=1)
    scores = (np.abs(distance) < 0.04).sum(axis=0)
    scores[np.abs(normals[:, axis]) < 0.96] = 0
    best = scores.argmax()
    if scores[best] < 450:
        return None
    support = points[np.abs((points - a[best]) @ normals[best]) < 0.04]
    centre = support.mean(axis=0)
    _, _, axes = np.linalg.svd(support - centre, full_matrices=False)
    normal = direction * axes[-1] * np.sign(axes[-1, axis])
    # Narrow objects such as table legs cannot establish a room boundary.
    spans = np.ptp(
        np.percentile((support - centre) @ axes[:2].T, [5, 95], axis=0), axis=0
    )
    if spans.min() < 0.45 or abs(normal[axis]) < 0.96:
        return None
    return centre, normal, axes[:2]


def connected_points(xyz):
    """Remove small detached clusters on a 5 cm grid without dropping larger objects."""
    cells, inverse, counts = np.unique(
        np.floor(xyz / 0.05).astype(int),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    remaining = {tuple(cell): i for i, cell in enumerate(cells.tolist())}
    keep = np.zeros(len(cells), bool)
    while remaining:
        cell, index = remaining.popitem()
        queue = [cell]
        group = [index]
        for x, y, z in queue:
            for other in (
                (x - 1, y, z),
                (x + 1, y, z),
                (x, y - 1, z),
                (x, y + 1, z),
                (x, y, z - 1),
                (x, y, z + 1),
            ):
                neighbour = remaining.pop(other, None)
                if neighbour is not None:
                    queue.append(other)
                    group.append(neighbour)
        if counts[group].sum() >= 300:
            keep[group] = True
    return keep[inverse.reshape(-1)]


def visible_fill(scan, candidates, normal):
    """Reject estimates that would cover a deeper feature in camera 0's view."""

    # Quantise viewing directions, not world coordinates, to compare the same rays.
    def rays(points):
        """Bin each ray by its horizontal and vertical slopes."""
        return np.rint(220 * points[:, :2] / points[:, 2:]).astype(np.int32)

    original = rays(scan)
    proposed = rays(candidates)
    origin = original.min(axis=0)
    width, height = original.max(axis=0) - origin + 1
    depth = np.zeros((height, width), np.float32)
    x, y = (original - origin).T
    np.maximum.at(depth, (y, x), scan[:, 2])
    depth = cv2.medianBlur(depth, 3)
    u, v = (proposed - origin).T
    observed = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    keep = np.ones(len(candidates), bool)
    # At grazing angles a small surface offset spans a long distance along a ray.
    rays_to_fill = candidates[observed] / candidates[observed, 2:3]
    separation = depth[v[observed], u[observed]] - candidates[observed, 2]
    keep[observed] = separation * np.abs(rays_to_fill @ normal) <= 0.045
    return keep


def local_surface(shape, x, y, offsets, colours):
    """Carry local depth relief and colour into holes without blurring across steps."""
    empty = np.ones(shape, np.uint8)
    empty[y, x] = 0
    distance, labels = cv2.distanceTransformWithLabels(
        empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    # Store the signed distance from the fitted plane along with each sample's RGB.
    values = np.zeros((labels.max() + 1, 4), np.float32)
    values[labels[y, x], 0] = offsets
    values[labels[y, x], 1:] = colours
    nearest = values[labels]
    total = np.zeros_like(nearest)
    weights = np.zeros(labels.shape, np.float32)
    # Smooth the nearest samples only when they belong to the same depth layer.
    padded = cv2.copyMakeBorder(nearest, 3, 3, 3, 3, cv2.BORDER_REPLICATE)
    h, w = labels.shape
    for dy in (0, 3, 6):
        for dx in (0, 3, 6):
            neighbour = padded[dy : dy + h, dx : dx + w]
            # Keep separate depth layers and high-contrast colour edges sharp.
            tolerance = (0.025, 35, 35, 35)
            similar = (
                cv2.inRange(cv2.absdiff(neighbour, nearest), (0, 0, 0, 0), tolerance)
                > 0
            )
            total += neighbour * similar[:, :, None]
            weights += similar
    return distance, total / weights[:, :, None]


def furniture_fill(xyz, rgb, back):
    """Find broad foreground faces and extend only edges with measured side returns."""
    centre, normal, _ = back
    gap = (centre - xyz) @ normal
    # Search for depth clusters in front of the back wall, in 4 cm bins.
    if centre[2] <= 0.2:
        return
    counts, edges = np.histogram(gap, bins=np.arange(0.16, centre[2], 0.04))
    for index in counts.argsort()[::-1][:4]:
        if counts[index] < 400:
            break
        face = np.abs(gap - (edges[index] + 0.02)) < 0.035
        points = xyz[face]
        cells = np.floor((points[:, :2] - points[:, :2].min(axis=0)) / 0.03).astype(int)
        mask = np.zeros(tuple(cells.max(axis=0) + 1), np.uint8)
        mask[tuple(cells.T)] = 1
        _, labels = cv2.connectedComponents(mask)
        groups = labels[tuple(cells.T)]
        points = points[groups == np.bincount(groups).argmax()]
        if len(points) < 400:
            continue
        low, high = np.percentile(points, [2, 98], axis=0)
        if min(high[:2] - low[:2]) < 0.20:
            continue
        # A face needs support across its width and height, not just along a line.
        density, *_ = np.histogram2d(
            *points[:, :2].T, bins=8, range=list(zip(low[:2], high[:2]))
        )
        if np.count_nonzero(density) < 40:
            continue
        front = np.median(points[:, 2])
        for axis in (0, 1):
            along = 1 - axis
            for edge in (low[axis], high[axis]):
                side = (
                    (np.abs(xyz[:, axis] - edge) < 0.055)
                    & (xyz[:, along] >= low[along])
                    & (xyz[:, along] <= high[along])
                )
                side &= (xyz[:, 2] > front + 0.045) & (gap > 0.075)
                samples = xyz[side]
                if len(samples) < 30:
                    continue
                end = np.percentile(samples[:, 2], 95)
                if end - front < 0.13 or np.ptp(samples[:, along]) < 0.15:
                    continue
                # Interpolate between supported edges in the object's own depth range.
                lo, hi = np.percentile(samples[:, along], [2, 98])
                cell = 0.012
                u, z = np.mgrid[lo:hi:cell, front:end:cell]
                x = np.rint((samples[:, 2] - front) / cell).astype(int)
                y = np.rint((samples[:, along] - lo) / cell).astype(int)
                valid = (x < z.shape[1]) & (y >= 0) & (y < z.shape[0])
                if not valid.any():
                    continue
                distance, surface = local_surface(
                    z.shape,
                    x[valid],
                    y[valid],
                    samples[valid, axis] - edge,
                    rgb[side][valid],
                )
                # Anchor the front seam and fade in measured relief over 6 cm.
                fill = (distance > 0) & (distance * cell <= 0.12)
                patch = np.empty((fill.sum(), 3))
                patch[:, along], patch[:, 2] = u[fill], z[fill]
                patch[:, axis] = edge + surface[fill, 0] * np.minimum(
                    (z[fill] - front) / 0.06, 1
                )
                colours = np.rint(surface[fill, 1:]).astype(np.uint8)
                yield patch, colours, np.eye(3)[axis]


def complete_room(room):
    """Trim stray points outside strong boundaries and estimate holes in plane space."""
    xyz, rgb = room
    if len(xyz) < 1000:
        return room, None
    planes = [boundary(xyz, axis) for axis in (1, 2, 0)]
    planes.append(boundary(xyz, 0, -1))
    planes = [p for p in planes if p is not None]
    if len(planes) < 2 or not any(abs(n[0]) < 0.5 for _, n, _ in planes):
        return room, None

    def inside(points):
        """Keep points within an eight centimetre margin of supported boundaries."""
        return np.logical_and.reduce(
            [(points - centre) @ n <= 0.08 for centre, n, _ in planes]
        )

    # A coherent recess may lie beyond the dominant wall. Preserve it when
    # it connects to the room and is close to the fitted envelope.
    keep = inside(xyz)
    nearby = np.logical_and.reduce(
        [(xyz - c) @ n <= (0.30 if n[2] > 0.96 else 0.08) for c, n, _ in planes]
    )
    keep |= nearby & connected_points(xyz)
    xyz, rgb = xyz[keep], rgb[keep]
    connected = connected_points(xyz)
    if connected.sum() >= 0.8 * len(xyz):
        xyz, rgb = xyz[connected], rgb[connected]
    additions, colours = [], []
    for centre, normal, basis in planes:
        offsets = (xyz - centre) @ normal
        near = np.abs(offsets) < 0.08
        if near.sum() < 300:
            continue
        # Work in metres on the surface so steep viewing angles don't leave stripes.
        cell = 0.012
        uv = np.rint((xyz[near] - centre) @ basis.T / cell).astype(np.int32)
        origin = uv.min(axis=0)
        uv -= origin
        mask = np.zeros(tuple(uv.max(axis=0)[::-1] + 1), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(uv), 1)
        x, y = uv.T
        distance, surface = local_surface(mask.shape, x, y, offsets[near], rgb[near])
        v, u = np.nonzero((mask > 0) & (distance > 0) & (distance * cell <= 0.45))
        patches = centre + ((np.column_stack([u, v]) + origin) * cell) @ basis
        patches += surface[v, u, :1] * normal
        valid = inside(patches) & visible_fill(xyz, patches, normal)
        additions.append(patches[valid])
        colours.append(np.rint(surface[v[valid], u[valid], 1:]).astype(np.uint8))
    for plane in planes:
        if plane[1][2] > 0.96:
            for patch, colour, side_normal in furniture_fill(xyz, rgb, plane):
                valid = inside(patch) & visible_fill(xyz, patch, side_normal)
                additions.append(patch[valid])
                colours.append(colour[valid])
    if not additions or not any(map(len, additions)):
        return (xyz, rgb), None
    return (xyz, rgb), (np.vstack(additions), np.vstack(colours))
