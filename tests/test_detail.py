"""Check the scale and rejection rules of the room detail view."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from detail import (
    align_rows,
    automatic_detail,
    bridge_surfaces,
    estimate_surfaces,
    floor_from_edge,
    foreground_panels,
    furniture_shells,
    measured_points,
    playback_sample,
    refine_edges,
    room_planes,
    row_bounds,
    row_shift,
    side_patches,
    visible_matches,
)


class DetailTests(unittest.TestCase):
    """Use a 40 cm baseline with controlled offsets and no camera hardware."""

    def test_row_alignment(self):
        """Recover both signs of vertical drift and leave horizontal disparity alone."""
        left = np.random.default_rng(5).integers(0, 256, (240, 480, 3), np.uint8)
        for dx, dy in ((-45, 6), (45, -4)):
            right = np.roll(left, (dy, dx), (0, 1))
            shift = row_shift([left, right], -np.sign(dx))
            self.assertEqual(shift, dy)
            aligned = align_rows(right, shift)
            np.testing.assert_array_equal(aligned[6:-6], np.roll(left, dx, 1)[6:-6])
            self.assertFalse(aligned[-1 if dy > 0 else 0].any())
        blank = np.zeros_like(left)
        self.assertEqual(row_shift([blank, blank], 1), 0)
        right = np.roll(left, (15, -45), (0, 1))
        self.assertEqual(row_shift([left, right], 1), 0)

    def test_playback_uses_detail_coordinates(self):
        """A stereo point takes priority in its tile, and estimates stay separate."""
        xyz = np.array([[0, 0, 2], [0, 0, 3]])
        rgb = np.array([[1, 2, 3], [4, 5, 6]], np.uint8)
        pixels = np.array([[1, 2], [3, 3]])
        estimates = xyz + 1, rgb + 1, np.array([[2, 1], [4, 3]])
        direct, tint, fill = playback_sample(xyz, rgb, pixels, estimates)
        np.testing.assert_array_equal(direct, xyz[:1])
        np.testing.assert_array_equal(tint, rgb[:1])
        np.testing.assert_array_equal(fill[0], estimates[0][1:])
        np.testing.assert_array_equal(fill[1], estimates[1][1:])

    def test_wall_extent_is_local(self):
        """A wall visible under furniture cannot justify filling its entire face."""
        pixels = np.array([[75, 20], [110, 20], [5, 95], [110, 95]])
        low, high = row_bounds(pixels, (100, 120))
        self.assertGreater(low[20], 60)
        self.assertLess(low[94], 6)
        self.assertGreater(high[20], 110)

    def test_plane_holes_have_bounded_support(self):
        """Close small gaps on a wall without spanning a doorway or moving stereo."""
        x, y = np.mgrid[-0.6:0.6:0.008, -0.4:0.4:0.008].reshape(2, -1)
        gap = (np.hypot(x + 0.3, y) < 0.04) | (abs(x - 0.2) < 0.16)
        xyz = np.column_stack((x, y, np.full_like(x, 3)))[~gap]
        original = xyz.copy()
        rgb = np.full(xyz.shape, 120, np.uint8)
        empty = (xyz[:0], rgb[:0], np.empty((0, 2), int))
        back = (np.array([0, 0, 3]), np.eye(3)[2], np.eye(3)[:2])
        cal = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -90], [0, 1, 0, -60], [0, 0, 0, 300], [0, 0, 2.5, 0]]
            ),
        )
        photo = np.full((120, 180, 3), 120, np.uint8)
        points, _, _ = next(bridge_surfaces(xyz, rgb, empty, [back], photo, cal))
        self.assertTrue((np.hypot(points[:, 0] + 0.3, points[:, 1]) < 0.01).any())
        self.assertFalse((abs(points[:, 0] - 0.2) < 0.10).any())
        np.testing.assert_allclose(points[:, 2], 3)
        np.testing.assert_array_equal(xyz, original)

    def test_floor_strip(self):
        """Fill a 30 cm strip on a sloping floor but leave a wide break open."""
        x, z = np.mgrid[-1:1:0.008, 2:3:0.008].reshape(2, -1)
        keep = (abs(x + 0.5) > 0.15) & (abs(x - 0.4) > 0.32)
        xyz = np.column_stack((x, 0.4 + 0.03 * z, z))[keep]
        rgb = np.full(xyz.shape, 120, np.uint8)
        normal = np.array([0., 1., -0.03])
        normal /= np.linalg.norm(normal)
        floor = (np.array([0., 0.4, 0.]), normal, None)
        cal = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -90], [0, 1, 0, -60], [0, 0, 0, 150], [0, 0, 2.5, 0]]
            ),
        )
        photo = np.full((120, 180, 3), 165, np.uint8)
        empty = (xyz[:0], rgb[:0], np.empty((0, 2), int))
        points, colours, _ = next(bridge_surfaces(xyz, rgb, empty, [floor], photo, cal))
        self.assertTrue((abs(points[:, 0] + 0.5) < 0.01).any())
        self.assertFalse((abs(points[:, 0] - 0.4) < 0.2).any())
        np.testing.assert_allclose(points[:, 1], 0.4 + 0.03 * points[:, 2])
        self.assertTrue((colours == 165).all())

    def test_angled_panel(self):
        """A moving door gets its own sloped surface in front of the wall."""
        y, x = np.indices((32, 40))
        samples = np.flatnonzero((x != 20) & (y != 12))
        x, y = x.flatten()[samples] / 50, y.flatten()[samples] / 50
        points = np.column_stack((x, y, 2.5 + 0.25 * x))
        back = (np.array([0, 0, 4]), np.eye(3)[2], np.eye(3)[:2])
        mask, normal, offset = next(
            foreground_panels(points, samples, (32, 40), [back])
        )
        self.assertTrue(mask[12, 20])
        np.testing.assert_allclose(points @ normal, offset, atol=1e-6)

    def test_inferred_furniture_needs_a_side(self):
        """A broad front alone cannot set a depth for the top or underside."""
        back = (np.array([0., 0., 4.]), np.eye(3)[2], None)
        floor = (np.array([0., 1., 0.]), np.eye(3)[1], None)
        cal = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -120], [0, 1, 0, -100], [0, 0, 0, 600], [0, 0, 2.5, 0]]
            ),
        )

        def shells(points):
            uv = np.rint(points[:, :2] * 600 / points[:, 2:] + [120, 100]).astype(int)
            rgb = np.full(points.shape, 90, np.uint8)
            return list(furniture_shells(points, rgb, uv, (200, 240), cal, [back, floor]))

        x, y = np.mgrid[-0.30:0.30:121j, -0.24:0.24:97j].reshape(2, -1)
        face = np.column_stack([x, y, x * 0 + 3])
        self.assertFalse(shells(face))
        y = np.linspace(-0.24, 0.24, 100)
        edge = np.column_stack([y * 0 + 0.3, y, y * 0 + 3.36])
        panels = shells(np.vstack((face, edge)))
        self.assertEqual(len(panels), 5)
        top, bottom = (a[0] for a in panels[:2])
        np.testing.assert_allclose(top[:, 1], -0.24, atol=0.011)
        np.testing.assert_allclose(bottom[:, 1], 0.24, atol=0.011)
        self.assertAlmostEqual(top[:, 2].max(), 3.36, places=3)
        self.assertFalse(shells(np.vstack((face, edge + [0, 0, 0.64]))))

    def test_floor_needs_visible_edge(self):
        """Perpendicular walls alone do not determine floor height."""
        photo = np.zeros((120, 180, 3), np.uint8)
        pixels = np.column_stack((np.arange(180), np.full(180, 91)))
        points = np.tile([0, 0, 3], (180, 1))
        back = (points[0], np.eye(3)[2], None)
        side = (np.array([1, 0, 0]), np.eye(3)[0], None)
        cal = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -90], [0, 1, 0, -60], [0, 0, 0, 150], [0, 0, 2.5, 0]]
            ),
        )
        self.assertIsNone(floor_from_edge(points, pixels, photo, cal, back, side))
        photo[91:] = 230
        centre, normal, _ = floor_from_edge(points, pixels, photo, cal, back, side)
        self.assertAlmostEqual(centre @ normal, 0.6, delta=0.025)

    def test_second_camera_checks_estimates_only(self):
        """Suppress wrong colours and points outside stereo overlap."""
        photo = np.full((32, 64, 3), 100, np.uint8)
        cal = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -32], [0, 1, 0, -16], [0, 0, 0, 100], [0, 0, 2.5, 0]]
            ),
        )
        xyz = np.array([[0, 0, 2], [0, 0, 2], [0, 0, 2]])
        uv = np.array([[35, 6], [36, 9], [3, 10]])
        rgb = np.array([[100, 100, 100], [0, 0, 0], [100, 100, 100]])
        with (
            patch("detail.room_planes", return_value=[]),
            patch("detail.estimate_surfaces", return_value=(xyz, rgb, uv)),
        ):
            kept, _, _, extra = automatic_detail(xyz, rgb, uv, photo, cal, photo)
        np.testing.assert_array_equal(kept, xyz)
        np.testing.assert_array_equal(extra[2], uv[:1])

    def test_estimated_wall(self):
        """Fill a gap on a 3 m wall while keeping a closer patch at 2 m."""
        photo = np.full((120, 180, 3), [1, 2, 3], np.uint8)
        y, x = np.mgrid[1:120:3, 1:180:3]
        keep = (x < 40) | (x > 120)
        pixels = np.column_stack((x[keep], y[keep]))
        z = np.where((x[keep] < 40) & (abs(y[keep] - 60) < 12), 2, 3)
        xyz = np.column_stack(((x[keep] - 90) * z / 100, (y[keep] - 60) * z / 100, z))
        calibration = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -90], [0, 1, 0, -60], [0, 0, 0, 100], [0, 0, 2.5, 0]]
            ),
        )
        extra, colours, uv = estimate_surfaces(xyz, pixels, photo, calibration, room_planes(xyz))
        self.assertFalse(keep[uv[:, 1] // 3, uv[:, 0] // 3].any())
        np.testing.assert_array_equal(colours[0], [3, 2, 1])
        depths = dict(zip(map(tuple, uv), extra[:, 2]))
        self.assertAlmostEqual(depths[100, 61], 3)
        self.assertAlmostEqual(depths[43, 61], 2)

    def test_edge_detail(self):
        """Keep a colour edge sharp without joining separate depth layers."""
        photo = np.zeros((11, 11, 3), np.uint8)
        photo[:, 5:] = [70, 100, 230]
        cal = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -5], [0, 1, 0, -5], [0, 0, 0, 100], [0, 0, 2.5, 0]]
            ),
        )
        pixels = np.array([[4, 5], [6, 5]])
        xyz = np.array([[-0.02, 0, 2], [0.02, 0, 2]])
        hidden = np.array([[-0.03, 0, 3]])
        estimates = (hidden, np.array([[10, 20, 30]], np.uint8), pixels[:1])
        points, colours, uv = refine_edges(xyz, pixels, photo, cal, estimates)
        np.testing.assert_array_equal(uv, [[4, 5], [5, 5]])
        np.testing.assert_allclose(points[1], [0, 0, 2])
        np.testing.assert_array_equal(colours, [[10, 20, 30], [230, 100, 70]])
        xyz[1, 2] = 3
        points, _, _ = refine_edges(xyz, pixels, photo, cal, estimates)
        np.testing.assert_array_equal(points, hidden)

    def test_crossing_matches(self):
        """Reject an occluded background sample with either camera order."""
        offsets = np.zeros((3, 100), np.float32)
        offsets[:, 60] = 10
        offsets[:, 70] = 30
        visible = visible_matches(offsets, 1)
        self.assertFalse(visible[1, 60])
        self.assertTrue(visible[1, 70])
        np.testing.assert_array_equal(
            visible, visible_matches(-offsets[:, ::-1], -1)[:, ::-1]
        )

    def test_side_patch_preserves_door_offset(self):
        """Bridge an oblique door panel at its measured distance from the side wall."""
        y, z = np.mgrid[-0.5:0.5:50j, 2:3:50j].reshape(2, -1)
        gap = (abs(y) < 0.1) & (abs(z - 2.5) < 0.1)
        panel = (abs(y) < 0.3) & (abs(z - 2.5) < 0.3)
        points = np.column_stack((0.9 - 0.05 * panel, y, z))[~gap]
        original = points.copy()
        colours = np.full(points.shape, 150, np.uint8)
        wall = (np.array([0.9, 0, 2.5]), np.eye(3)[0], np.eye(3)[1:])
        cal = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -100], [0, 1, 0, -50], [0, 0, 0, 100], [0, 0, 2.5, 0]]
            ),
        )
        extra, _, pixels = next(
            side_patches(
                points, colours, (points[:0], colours[:0]), [wall], cal, (200, 100)
            )
        )
        middle = (abs(extra[:, 1]) < 0.08) & (abs(extra[:, 2] - 2.5) < 0.08)
        self.assertGreater(middle.sum(), 50)
        np.testing.assert_allclose(extra[middle, 0], 0.85, atol=0.001)
        np.testing.assert_array_equal(points, original)
        self.assertTrue(((pixels >= 0) & (pixels < [200, 100])).all())

    def test_depth_and_gaps(self):
        """Preserve a closer surface, skip disagreements and keep wider pixel centres."""
        calibration = SimpleNamespace(
            rectification_0=np.eye(3),
            disparity_to_3d=np.array(
                [[1, 0, 0, -64], [0, 1, 0, -32], [0, 0, 0, 100], [0, 0, 2.5, 0]]
            ),
        )
        image = np.zeros((64, 128, 3), np.uint8)
        fine = np.full((64, 128), 20, np.float32)
        fine[:, :32] = 40
        fine[:, 64:] = 0
        wide = np.full((32, 64), 10, np.float32)
        wide[:, :16] = 20
        wide[:, 20:24] = 15
        wide[:, 48:] = 0
        with patch("detail.signed_offsets", side_effect=[fine, fine, wide] * 5):
            xyz, pixels = measured_points([[image, image]] * 5, calibration, 0)
        u = pixels[:, 0]
        self.assertEqual(len(u), 64 * (64 - 8) + 32 * 16)
        self.assertFalse(((u >= 40) & (u < 48)).any())
        self.assertFalse((u >= 96).any())
        np.testing.assert_allclose(xyz[:, 2], np.where(u < 32, 1, 2))
        np.testing.assert_allclose(xyz[u == 64, 0], 0.01)
