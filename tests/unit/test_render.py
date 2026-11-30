import io

from PIL import Image

from byzantine_color_consensus.tasks.colors.render import BACKGROUND, render_round, square_boxes

RED, GREEN = "#d62828", "#2a9d3f"


def open_png(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def hex_of(pixel) -> str:
    return "#{:02x}{:02x}{:02x}".format(*pixel)


def center(box):
    return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


def test_output_is_a_png():
    assert render_round(RED, GREEN, RED)[:8] == b"\x89PNG\r\n\x1a\n"


def test_squares_have_the_exact_colors():
    image = open_png(render_round(RED, GREEN, GREEN))
    colors = [hex_of(image.getpixel(center(box))) for box in square_boxes()]
    assert colors == [RED, GREEN, GREEN]


def test_background_is_neutral_grey():
    image = open_png(render_round(RED, GREEN, RED))
    assert hex_of(image.getpixel((5, 5))) == BACKGROUND


def test_labels_are_drawn_under_the_squares():
    image = open_png(render_round(RED, GREEN, RED))
    for box in square_boxes():
        below = [
            image.getpixel((x, y))
            for x in range(box[0], box[2])
            for y in range(box[3] + 10, box[3] + 60)
        ]
        assert any(hex_of(p) != BACKGROUND for p in below)


def test_nearly_identical_colors_stay_distinct_in_the_file():
    # The hardest pair differs by one or two steps per channel: PNG must keep that.
    image = open_png(render_round("#d62828", "#d72a2b", "#d72a2b"))
    a, b, _ = (hex_of(image.getpixel(center(box))) for box in square_boxes())
    assert (a, b) == ("#d62828", "#d72a2b")
