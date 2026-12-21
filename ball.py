"""Measure one stationary orange ping-pong ball from a full-resolution stereo pair."""

import base64
import math

import cv2
import numpy as np

from cameras import HEIGHT, PREVIEW_SIZE, WIDTH


def find_ball(image, camera):
    """Return the centre and radius in pixels of one complete, round orange region."""
    # Smooth sensor noise before deciding the hue of dark pixels. The shaded
    # side stays strongly saturated, while the floor is a much weaker orange.
    smooth = cv2.GaussianBlur(image, (5, 5), 1.2)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 140, 30), (24, 255, 255))
    # A dim reflection can join the ball to the table. Follow changes in
    # exposure, ignoring isolated bright pixels and limiting the cutoff.
    brightness = hsv[:, :, 2]
    orange = brightness[mask != 0]
    if orange.size:
        cutoff = min(65, 0.42 * np.percentile(orange, 99))
        mask[brightness < cutoff] = 0
    mask = cv2.medianBlur(mask, 5)
    height, width = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        if area < 0.75 * math.pi * radius**2:
            continue
        # Keep the shaded rim, but require a distinct orange core. This
        # excludes small round patches of wood and dark camera noise.
        core = hsv[y + h // 4 : y + 3 * h // 4, x + w // 4 : x + 3 * w // 4]
        _, saturation, value = np.median(core, axis=(0, 1))
        if saturation < 175 or value < 42:
            continue
        moments = cv2.moments(contour)
        centre = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        candidates.append((centre, radius))
    if not candidates:
        raise ValueError(
            f"Camera {camera} cannot see a complete orange ball. Check lighting and framing."
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Camera {camera} sees multiple orange circles. Isolate the ball."
        )
    return candidates[0]


def triangulate(detections, calibration):
    """Intersect undistorted rays and check the fit in both cameras before reporting XYZ."""
    rays = [
        cv2.undistortPoints(centre.reshape(1, 1, 2), *lens).reshape(2, 1)
        for (centre, _), lens in zip(detections, calibration.lenses)
    ]
    point = cv2.triangulatePoints(*calibration.projections, *rays).ravel()
    if not np.isfinite(point).all() or abs(point[3]) < 1e-9:
        raise ValueError(
            "No measurable stereo depth. Check camera order and calibration."
        )
    xyz = point[:3] / point[3]
    for (centre, radius), (matrix, distortion), projection in zip(
        detections, calibration.lenses, calibration.projections
    ):
        local = projection @ np.append(xyz, 1)
        if local[2] <= 0:
            raise ValueError("The ball would be behind a camera. Check camera order.")
        pixel, _ = cv2.projectPoints(
            local, np.zeros(3), np.zeros(3), matrix, distortion
        )
        error = np.linalg.norm(pixel.ravel() - centre)
        if error > 2:
            raise ValueError(
                f"Both centres found, but they disagree by {error:.1f} px on reprojection "
                "(limit 2 px). Hold still and check camera alignment."
            )
        # A loose size check rejects unrelated objects without setting the measured depth.
        diameter_m = 2 * radius * local[2] / matrix[0, 0]
        if not 0.026 <= diameter_m <= 0.054:
            raise ValueError("The detected size is inconsistent with a 40 mm ball.")
    return xyz


def measure_ball(frames, calibration):
    """Show the captured pair even if only one centre or no reliable depth is found."""
    images, detections, warnings = [], [], []
    for camera, (pixels, _) in enumerate(frames):
        image = np.frombuffer(pixels, np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
        try:
            centre, radius = find_ball(image, camera)
            detections.append((centre, radius))
            marker = tuple(np.rint(centre).astype(int))
            cv2.circle(image, marker, round(radius) + 5, (100, 255, 150), 3)
            cv2.drawMarker(image, marker, (0, 0, 0), cv2.MARKER_CROSS, 21, 5)
            cv2.drawMarker(image, marker, (255, 255, 255), cv2.MARKER_CROSS, 21, 2)
        except ValueError as error:
            warnings.append(str(error))
        images.append(cv2.resize(image, PREVIEW_SIZE, interpolation=cv2.INTER_AREA))
    xyz = None
    if not warnings:
        try:
            xyz = triangulate(detections, calibration).tolist()
        except ValueError as error:
            warnings.append(str(error))
    skew_ns = frames[1][1]["sensor_ns"] - frames[0][1]["sensor_ns"]
    return {
        "xyz": xyz,
        "warning": " ".join(warnings),
        "skew_us": abs(skew_ns) / 1000,
        "image": base64.b64encode(calibration.combine(images)).decode("ascii"),
    }
