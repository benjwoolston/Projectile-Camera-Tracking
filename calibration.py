"""Capture checkerboards, calibrate the cameras and rectify previews on the Mac."""

import argparse
import base64
import json
import math
import secrets
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from cameras import HEIGHT, PREVIEW_SIZE, WIDTH


def find_corners(image, pattern):
    """Find every inner corner, including on a tilted board, in pixel coordinates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ACCURACY if image.shape[1] == WIDTH else 0
    try:
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
        if not found:
            # Retry dim or low-contrast boards without changing the saved pixels.
            flags |= cv2.CALIB_CB_NORMALIZE_IMAGE
            if image.shape[1] == WIDTH:
                flags |= cv2.CALIB_CB_EXHAUSTIVE
            found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
        if not found and image.shape[1] == WIDTH:
            # A board can be easier to identify at preview scale. Refine on
            # the original capture so the saved points retain full precision.
            small = cv2.resize(gray, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
            found, corners = cv2.findChessboardCornersSB(small, pattern, flags=0)
            if found:
                scale = np.array([gray.shape[1], gray.shape[0]], np.float32)
                scale /= PREVIEW_SIZE
                seed = (corners + 0.5) * scale - 0.5
                corners = cv2.cornerSubPix(
                    gray, seed.copy(), (5, 5), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                )
                if np.any(np.linalg.norm(corners - seed, axis=-1) > 2):
                    return None
    except cv2.error as error:
        raise ValueError(
            "Could not detect corners. Check the board dimensions."
        ) from error
    if not found:
        return None
    columns, rows = pattern
    return corners.reshape(rows, columns, 2)


def order_corners(grid):
    """Order inner corners left to right and top to bottom for an upright board."""
    horizontal = grid[:, -1].mean(axis=0) - grid[:, 0].mean(axis=0)
    vertical = grid[-1].mean(axis=0) - grid[0].mean(axis=0)
    # A square board can be detected with its rows and columns exchanged.
    if len(grid) == len(grid[0]) and abs(vertical[0]) > abs(horizontal[0]):
        grid = grid.transpose(1, 0, 2)
        horizontal, vertical = vertical, horizontal
    if abs(horizontal[0]) <= 1.15 * abs(horizontal[1]) or abs(
        vertical[1]
    ) <= 1.15 * abs(vertical[0]):
        raise ValueError(
            "Keep the top edge closer to horizontal. Tilt the board towards a camera instead."
        )
    if horizontal[0] < 0:
        grid = grid[:, ::-1]
    if vertical[1] < 0:
        grid = grid[::-1]
    return np.ascontiguousarray(grid)


def annotated_preview(jpeg, pattern):
    """Highlight detected corners on the exact preview used for detection."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Preview unavailable. Waiting for another frame.")
    grid = find_corners(image, pattern)
    if grid is not None:
        cv2.drawChessboardCorners(image, pattern, grid.reshape(-1, 1, 2), True)
        jpeg = cv2.imencode(".jpg", image)[1]
    return {"found": grid is not None, "image": base64.b64encode(jpeg).decode("ascii")}


class CalibrationSession:
    """A separate set of full-resolution stereo views for each camera setup."""

    def __init__(self, root, columns, rows, square_mm):
        """Validate square counts and save the measured scale before collecting poses."""
        if any(type(n) is not int or not 4 <= n <= 30 for n in (columns, rows)):
            raise ValueError(
                "Enter 4–30 squares in each direction, counting the outer squares."
            )
        if (
            type(square_mm) not in (int, float)
            or not math.isfinite(square_mm)
            or square_mm <= 0
        ):
            raise ValueError(
                "Square width must be positive and measured in millimetres."
            )
        self.pattern = (columns - 1, rows - 1)
        self.poses = []
        self.folder = Path(root) / (
            datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        )
        self.folder.mkdir(parents=True, exist_ok=False)
        board = {
            "squares": [columns, rows],
            "inner_corners": self.pattern,
            "square_mm": square_mm,
            "image_size": [WIDTH, HEIGHT],
            "rotation_deg": 180,
        }
        (self.folder / "board.json").write_text(json.dumps(board, indent=2) + "\n")

    @property
    def count(self):
        """Count only pairs that were saved successfully."""
        return len(self.poses)

    def save(self, frames, limit_us):
        """Check timing, pattern and pose, then publish both PNGs and metadata together."""
        skew_ns = frames[1][1]["sensor_ns"] - frames[0][1]["sensor_ns"]
        if abs(skew_ns) > limit_us * 1000:
            raise ValueError(
                f"Skew {abs(skew_ns) / 1000:.1f} µs exceeds {limit_us} µs. Try again."
            )
        images, grids = [], []
        for pixels, _ in frames:
            if len(pixels) != WIDTH * HEIGHT * 3:
                raise ValueError("Incomplete full-resolution image. Try again.")
            image = np.frombuffer(pixels, np.uint8).reshape(HEIGHT, WIDTH, 3)
            images.append(image)
            grids.append(find_corners(image, self.pattern))
        missed = [i for i, grid in enumerate(grids) if grid is None]
        if missed:
            who = "Both cameras" if len(missed) == 2 else f"Camera {missed[0]}"
            dim = any(np.percentile(images[i][::8, ::8], 99) < 60 for i in missed)
            advice = (
                "The image is dark. Try Auto exposure or brighter lighting."
                if dim else "Keep the whole board and white border visible in both views."
            )
            cols, rows = self.pattern
            raise ValueError(
                f"{who} missed the {cols + 1} × {rows + 1} board. {advice} Hold still."
            )
        grids = [order_corners(grid) for grid in grids]

        # A 90° ordering mismatch can survive the per-image check on a tilted board.
        # This rig has two nearly parallel cameras with the same roll.
        axes = [np.array([g[0, -1] - g[0, 0], g[-1, 0] - g[0, 0]]) for g in grids]
        directions = [
            axis / np.linalg.norm(axis, axis=1, keepdims=True) for axis in axes
        ]
        if np.any(np.sum(directions[0] * directions[1], axis=1) < 0.8):
            raise ValueError(
                "Corner directions disagree. Reduce the board tilt and try again."
            )

        # Avoid counting a stationary board repeatedly towards the pose goal.
        pose = np.stack(grids)
        if any(np.linalg.norm(pose - old, axis=-1).mean() < 8 for old in self.poses):
            raise ValueError(
                "This pose looks like a saved one. Move or tilt the board."
            )
        record = {
            "skew_us": skew_ns / 1000,
            "limit_us": limit_us,
            "cameras": [
                dict(settings, corners=grid.tolist())
                for (_, settings), grid in zip(frames, grids)
            ],
        }
        destination = self.folder / f"pair-{self.count + 1:03d}"
        with TemporaryDirectory(dir=self.folder) as temp:
            for camera_id, image in enumerate(images):
                if not cv2.imwrite(str(Path(temp) / f"camera-{camera_id}.png"), image):
                    raise OSError("Could not write calibration PNG.")
            (Path(temp) / "pair.json").write_text(json.dumps(record, indent=2) + "\n")
            Path(temp).rename(destination)
        self.poses.append(pose)
        return abs(skew_ns) / 1000


def load_session(folder):
    """Read the full-resolution corners in camera order from one capture session."""
    board = json.loads((folder / "board.json").read_text())
    columns, rows = board["inner_corners"]
    square_mm = board["square_mm"]
    if not math.isfinite(square_mm) or square_mm <= 0 or min(columns, rows) < 3:
        raise ValueError("Invalid checkerboard measurements.")

    names = []
    views = [[], []]
    for path in sorted(folder.glob("pair-*")):
        pair = json.loads((path / "pair.json").read_text())
        if len(pair["cameras"]) != 2 or not abs(pair["skew_us"]) <= pair["limit_us"]:
            raise ValueError(f"{path.name} is not a matched stereo pair.")
        for camera, points in zip(pair["cameras"], views):
            grid = np.asarray(camera["corners"], dtype=np.float32)
            if grid.shape != (rows, columns, 2) or not np.isfinite(grid).all():
                raise ValueError(f"Invalid corner grid in {path.name}.")
            points.append(grid.reshape(-1, 2))
        names.append(path.name)
    if len(names) < 3:
        raise ValueError("Capture at least three different poses. Aim for 20.")
    return board, names, views


def fit_stereo(board, views):
    """Jointly estimate both lenses and the transform from camera 0 to camera 1."""
    columns, rows = board["inner_corners"]
    # Match the saved row-major grid. The board lies on z = 0, in metres.
    grid = np.zeros((rows * columns, 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * (
        board["square_mm"] / 1000
    )
    width, height = board["image_size"]
    # Start with centred lenses and a focal length of one image width.
    # OpenCV refines each camera separately while fitting the same physical board.
    initial = np.array(
        [
            [width, 0, (width - 1) / 2],
            [0, width, (height - 1) / 2],
            [0, 0, 1],
        ],
        dtype=float,
    )
    # Assume square pixels and fit one radial distortion term per lens.
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_USE_LU
    )
    try:
        fit = cv2.stereoCalibrateExtended(
            [grid] * len(views[0]),
            *views,
            initial,
            None,
            initial.copy(),
            None,
            (width, height),
            None,
            None,
            flags=flags,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 1000, 1e-8),
        )
    except cv2.error as error:
        raise ValueError(
            "Stereo fit failed. Check the board and vary the poses."
        ) from error
    rms, k0, d0, k1, d1, rotation, translation = fit[:7]
    if (
        not all(np.isfinite(value).all() for value in fit[:7])
        or np.linalg.norm(translation) == 0
    ):
        raise ValueError("Invalid stereo fit. Check the board and vary the poses.")
    return {
        "cameras": [
            {"matrix": k.tolist(), "distortion": d.ravel().tolist()}
            for k, d in [(k0, d0), (k1, d1)]
        ],
        "rotation_0_to_1": rotation.tolist(),
        "translation_0_to_1_m": translation.ravel().tolist(),
        "camera_1_position_in_0_m": (-rotation.T @ translation).ravel().tolist(),
        "baseline_m": float(np.linalg.norm(translation)),
        "stereo_rms_px": rms,
    }, fit[-1]


def calculate_calibration(folder):
    """Fit all saved pairs and replace only the session's derived calibration file."""
    board, names, views = load_session(folder)
    model, errors = fit_stereo(board, views)
    # OpenCV reports one RMS reprojection error per camera for each pose.
    pair_errors = dict(zip(names, errors.tolist()))
    report = {
        "board": board,
        "pair_count": len(names),
        **model,
        "pair_rms_px_by_camera": pair_errors,
    }
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "calibration.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        path.replace(folder / path.name)
    return report


def calibration_summary(report):
    """Use the same fit summary in the terminal and the viewer."""
    return (
        f"{report['pair_count']} pairs · Lens spacing {report['baseline_m'] * 1000:.1f} mm"
        f" · Stereo RMS reprojection error {report['stereo_rms_px']:.2f} px"
        " · Check depth at a known distance before tracking."
    )


class RectifiedPreview:
    """Build the pixel maps once and reuse them for every matched preview."""

    def __init__(self, path, size=PREVIEW_SIZE):
        """Build maps at preview size or full resolution for a room scan."""
        self.path = path
        report = json.loads(path.read_text())
        self.report = report
        board = report["board"]
        if board["image_size"] != [WIDTH, HEIGHT] or board["rotation_deg"] != 180:
            raise ValueError(
                "Calibration size or orientation differs from this camera setup."
            )
        self.session = path.parent.name
        self.baseline_mm = float(report["baseline_m"]) * 1000
        scale = size[0] / WIDTH
        # Resizing also shifts the pixel centres by half a pixel at each scale.
        offset = (scale - 1) / 2
        resize = np.array([[scale, 0, offset], [0, scale, offset], [0, 0, 1]])
        self.lenses = []
        for camera in report["cameras"]:
            matrix = np.asarray(camera["matrix"], float)
            distortion = np.asarray(camera["distortion"], float)
            if matrix.shape != (3, 3) or distortion.shape != (5,):
                raise ValueError("Invalid lens parameters in calibration.json.")
            self.lenses.append((matrix, distortion))
        left, right = [(resize @ k, d) for k, d in self.lenses]
        rotation = np.asarray(report["rotation_0_to_1"], float)
        translation = np.asarray(report["translation_0_to_1_m"], float)
        if (
            rotation.shape != (3, 3)
            or translation.shape != (3,)
            or abs(translation[0]) <= abs(translation[1])
        ):
            raise ValueError("This view requires horizontally spaced cameras.")
        # Full-resolution measurements use the original camera 0 coordinate system.
        self.projections = (np.eye(3, 4), np.column_stack((rotation, translation)))
        try:
            # Crop to valid pixels so the two views have no empty borders.
            r0, r1, p0, p1, self.disparity_to_3d, *_ = cv2.stereoRectify(
                *left, *right, size, rotation, translation, alpha=0
            )
            self.rectification_0 = r0
            self.maps = [
                cv2.initUndistortRectifyMap(*lens, r, p, size, cv2.CV_16SC2)
                for lens, r, p in [(left, r0, p0), (right, r1, p1)]
            ]
        except cv2.error as error:
            raise ValueError(
                "Invalid stereo calibration. Recalculate the session."
            ) from error

    def render(self, pair):
        """Rectify both JPEGs and return one image so the halves change together."""
        images = []
        for _, jpeg, _ in pair:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[1::-1] != PREVIEW_SIZE:
                raise ValueError("Invalid preview image or size.")
            images.append(image)
        return self.combine(images)

    def combine(self, images):
        """Apply the same display maps to live previews and marked measurement images."""
        views = [
            cv2.remap(image, *maps, cv2.INTER_LINEAR)
            for image, maps in zip(images, self.maps)
        ]
        combined = np.hstack(views)
        _, jpeg = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return jpeg.tobytes()


def main():
    """Calculate a saved session offline without starting the viewer or SSH."""
    parser = argparse.ArgumentParser(
        description="Calculate stereo calibration on the Mac."
    )
    parser.add_argument(
        "folder", nargs="?", type=Path, help="Session folder containing board.json"
    )
    folder = parser.parse_args().folder
    if folder is None:
        root = Path(__file__).resolve().parent / "calibration_data"
        sessions = sorted(root.glob("*/board.json"))
        if len(sessions) != 1:
            parser.error("Specify one session folder from calibration_data/.")
        folder = sessions[0].parent
    try:
        report = calculate_calibration(folder)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(f"Cannot calibrate {folder}. {error}")
    print(calibration_summary(report))
    print("Saved", folder / "calibration.json")


if __name__ == "__main__":
    main()
