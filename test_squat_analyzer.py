"""Проверки постобработки без камеры и загрузки нейросетей."""

import math
import unittest

import numpy as np

from analysis.angles import calculate_angle
from analysis.repetitions import RepetitionCounter
from analysis.squat_analyzer import SquatAnalyzer
from config import CONFIDENCE_THRESHOLD, JOINT_TRIPLET, SMOOTH_WINDOW


def make_pose(angle, confidence=1.0, x_offset=0.0):
    """Искусственные тестовые точки: бедро, колено, лодыжка."""
    points = np.zeros((17, 3), dtype=float)
    a, b, c = JOINT_TRIPLET
    radians = math.radians(angle)
    points[a] = [100 + x_offset, 0, confidence]
    points[b] = [x_offset, 0, confidence]
    points[c] = [
        100 * math.cos(radians) + x_offset,
        100 * math.sin(radians),
        confidence,
    ]
    return points


class AngleTests(unittest.TestCase):
    def test_right_and_straight_angles(self):
        for expected in (90, 180, 0):
            pts = make_pose(expected)
            self.assertAlmostEqual(
                calculate_angle(*(pts[i] for i in JOINT_TRIPLET)),
                expected,
            )

    def test_coincident_points(self):
        self.assertTrue(math.isnan(calculate_angle([0, 0], [0, 0], [1, 0])))

    def test_non_finite_coordinates(self):
        self.assertTrue(math.isnan(calculate_angle([np.inf, 0], [0, 0], [1, 0])))


class CounterTests(unittest.TestCase):
    def test_thresholds_and_confirmation(self):
        counter = RepetitionCounter()
        for angle in [90] * 2:
            counter.update(angle)
        self.assertEqual(counter.stage, "UP")
        counter.update(90)
        self.assertEqual(counter.stage, "DOWN")
        for angle in [160] * 3:
            counter.update(angle)
        self.assertEqual(counter.count, 0)
        for angle in [161] * 3:
            counter.update(angle)
        self.assertEqual(counter.count, 1)
        self.assertEqual(counter.stage, "UP")

    def test_invalid_frame_interrupts_confirmation(self):
        counter = RepetitionCounter()
        for angle in [85, 85, float("nan"), 85, 85]:
            counter.update(angle)
        self.assertEqual(counter.stage, "UP")
        counter.update(85)
        self.assertEqual(counter.stage, "DOWN")

    def test_invalid_frame_preserves_confirmed_state_count(self):
        counter = RepetitionCounter()
        for angle in [85] * 3 + [175] * 3 + [85] * 3:
            counter.update(angle)
        counter.update(None)
        self.assertEqual(counter.stage, "DOWN")
        self.assertEqual(counter.count, 1)
        self.assertEqual(counter.frames_in_phase, 0)


class SquatAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = SquatAnalyzer()

    def test_first_frame_not_artificially_deep(self):
        result = self.analyzer.process(make_pose(175))
        self.assertAlmostEqual(result.angle, 175)
        self.assertEqual(result.repetitions, 0)
        self.assertEqual(self.analyzer.counter.stage, "UP")

    def test_smoothing_last_five_frames(self):
        a = JOINT_TRIPLET[0]
        for offset in range(7):
            result = self.analyzer.process(make_pose(175, x_offset=offset))
        self.assertAlmostEqual(result.keypoints[a, 0], 104)
        self.assertEqual(len(self.analyzer.smooth_buffer[a]), SMOOTH_WINDOW)

    def test_missing_point_clears_buffer_and_angle(self):
        a = JOINT_TRIPLET[0]
        self.analyzer.process(make_pose(175))
        points = make_pose(85, x_offset=20)
        points[a, 2] = CONFIDENCE_THRESHOLD / 2
        result = self.analyzer.process(points)
        self.assertTrue(math.isnan(result.angle))
        self.assertEqual(result.feedback, "Суставы не определены")
        self.assertNotIn(a, self.analyzer.smooth_buffer)
        np.testing.assert_array_equal(result.keypoints[a], [0, 0, 0])
        result = self.analyzer.process(make_pose(85, x_offset=30))
        self.assertAlmostEqual(result.keypoints[a, 0], 130)

    def test_non_finite_point_not_drawn(self):
        a = JOINT_TRIPLET[0]
        points = make_pose(85)
        points[a, 0] = np.inf
        result = self.analyzer.process(points)
        self.assertTrue(math.isnan(result.angle))
        np.testing.assert_array_equal(result.keypoints[a], [0, 0, 0])

    def test_full_detection_loss_clears_all_buffers_and_confirmation(self):
        for _ in range(2):
            self.analyzer.process(make_pose(85))
        result = self.analyzer.process(None)
        self.assertIsNone(result.keypoints)
        self.assertTrue(math.isnan(result.angle))
        self.assertEqual(self.analyzer.smooth_buffer, {})
        for _ in range(2):
            self.analyzer.process(make_pose(85))
        self.assertEqual(self.analyzer.counter.stage, "UP")

    def test_full_repetition_with_smoothing(self):
        for angle in [175] * 7 + [85] * 7 + [175] * 7:
            result = self.analyzer.process(make_pose(angle))
        self.assertEqual(result.repetitions, 1)
        self.assertEqual(self.analyzer.counter.stage, "UP")
        result = self.analyzer.process(None)
        self.assertEqual(result.repetitions, 1)

    def test_reset(self):
        for angle in [85] * 7 + [175] * 7:
            self.analyzer.process(make_pose(angle))
        self.analyzer.reset()
        self.assertEqual(self.analyzer.smooth_buffer, {})
        self.assertEqual(self.analyzer.counter.count, 0)
        self.assertEqual(self.analyzer.counter.stage, "UP")
        result = self.analyzer.process(make_pose(175))
        self.assertAlmostEqual(result.angle, 175)

    def test_two_independent_analyzers_produce_same_results(self):
        second = SquatAnalyzer()
        for angle in [175, 175, 85, 85, None] + [85] * 7 + [175] * 7:
            points = None if angle is None else make_pose(angle)
            first_result = self.analyzer.process(points)
            second_result = second.process(points)
            self.assertEqual(first_result.repetitions, second_result.repetitions)
            self.assertEqual(first_result.feedback, second_result.feedback)
            if math.isnan(first_result.angle):
                self.assertTrue(math.isnan(second_result.angle))
            else:
                self.assertAlmostEqual(first_result.angle, second_result.angle)


if __name__ == "__main__":
    unittest.main()
