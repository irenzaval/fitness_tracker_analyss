import unittest

from ui.angle_display import AngleDisplay


class AngleDisplayTests(unittest.TestCase):
    def test_missing_before_first_detection(self):
        display = AngleDisplay()
        self.assertEqual(display.update(float("nan")), ("Угол колена", "—"))

    def test_short_loss_shows_explicitly_last_valid_value(self):
        display = AngleDisplay()
        self.assertEqual(display.update(163.9), ("Угол колена", "163°"))
        for invalid in [None, float("nan"), float("inf")]:
            self.assertEqual(display.update(invalid), ("Последний угол колена", "163°"))
        self.assertEqual(display.update(None), ("Угол колена", "—"))

    def test_new_valid_measurement_resets_gap(self):
        display = AngleDisplay()
        display.update(170)
        for _ in range(4):
            display.update(None)
        self.assertEqual(display.update(88), ("Угол колена", "88°"))
        self.assertEqual(display.update(None), ("Последний угол колена", "88°"))

    def test_new_video_has_no_previous_measurement(self):
        old_display = AngleDisplay()
        old_display.update(95)
        self.assertEqual(AngleDisplay().update(None), ("Угол колена", "—"))


if __name__ == "__main__":
    unittest.main()
