"""Draw the picture a vision judge sees in one round.

Three squares side by side on a neutral grey background, labelled A, B and ?.
The judge must say whether the square marked ? is the same color as A or as B.
Neutral grey is what color-matching booths use, so the background does not
push the perception of the squares toward any hue.
"""

from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

BACKGROUND = "#808080"
LABEL_COLOR = "#ffffff"
SQUARE = 160
GAP = 40
MARGIN = 40
LABEL_HEIGHT = 70
LABELS = ("A", "B", "?")


def square_boxes() -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) of the three squares, in drawing order."""
    return [
        (MARGIN + i * (SQUARE + GAP), MARGIN, MARGIN + i * (SQUARE + GAP) + SQUARE, MARGIN + SQUARE)
        for i in range(3)
    ]


def render_round(color_a: str, color_b: str, sample: str) -> bytes:
    """Return a PNG with the squares A, B and ? (the sample)."""
    width = 2 * MARGIN + 3 * SQUARE + 2 * GAP
    height = 2 * MARGIN + SQUARE + LABEL_HEIGHT
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=48)

    for box, color, label in zip(square_boxes(), (color_a, color_b, sample), LABELS, strict=True):
        draw.rectangle(box, fill=color)
        center_x = (box[0] + box[2]) // 2
        draw.text((center_x, box[3] + 12), label, fill=LABEL_COLOR, font=font, anchor="mt")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
