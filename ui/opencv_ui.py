import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class OpenCVUI:
    def __init__(self, frame_width, frame_height):
        self.w = frame_width
        self.h = frame_height

        try:
            self.font_large = ImageFont.truetype(
                "C:/Windows/Fonts/arialbd.ttf", 48
            )
            self.font_medium = ImageFont.truetype(
                "C:/Windows/Fonts/arialbd.ttf", 28
            )
            self.font_small = ImageFont.truetype(
                "C:/Windows/Fonts/arial.ttf", 20
            )
        except IOError:
            print("Шрифт не найден, используется стандартный.")
            self.font_large = ImageFont.load_default()
            self.font_medium = ImageFont.load_default()
            self.font_small = ImageFont.load_default()

    def draw_interface(self, frame, reps, angle, fps, feedback):
        img_pil = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        draw = ImageDraw.Draw(img_pil, 'RGBA')

        self.h, self.w = frame.shape[:2]

        panel_width = 300

        draw.rectangle(
            [(0, 0), (panel_width, self.h)],
            fill=(20, 20, 20, 180)
        )

        draw.text(
            (20, 20), "FITNESS AI",
            font=self.font_large,
            fill=(0, 255, 128, 255)
        )

        draw.text(
            (20, 100), "ПОВТОРЫ:",
            font=self.font_small,
            fill=(200, 200, 200, 255)
        )

        draw.text(
            (20, 130), str(reps),
            font=self.font_large,
            fill=(255, 255, 255, 255)
        )

        draw.text(
            (20, 210), "УГОЛ КОЛЕНА:",
            font=self.font_small,
            fill=(200, 200, 200, 255)
        )

        angle_text = f"{int(angle)}°" if np.isfinite(angle) else "—"

        draw.text(
            (20, 240), angle_text,
            font=self.font_medium,
            fill=(0, 255, 255, 255)
        )

        draw.text(
            (20, self.h - 40), f"FPS: {int(fps)}",
            font=self.font_small,
            fill=(150, 150, 150, 255)
        )

        if feedback:
            if feedback == "Слишком глубоко!":
                bg_color = (220, 53, 69, 220)

            elif feedback == "Повторение выполнено!":
                bg_color = (40, 167, 69, 220)

            elif feedback == "Суставы не определены":
                bg_color = (108, 117, 125, 220)

            else:
                bg_color = (40, 120, 181, 220)

            bbox = draw.textbbox(
                (0, 0), feedback,
                font=self.font_medium
            )
            text_w = bbox[2] - bbox[0]

            x_pos = (self.w - text_w) // 2
            y_pos = self.h - 100

            draw.rounded_rectangle(
                [
                    (x_pos - 20, y_pos - 10),
                    (x_pos + text_w + 20, y_pos + 40)
                ],
                radius=10,
                fill=bg_color
            )

            draw.text(
                (x_pos, y_pos), feedback,
                font=self.font_medium,
                fill=(255, 255, 255, 255)
            )

        return cv2.cvtColor(
            np.array(img_pil),
            cv2.COLOR_RGB2BGR
        )
