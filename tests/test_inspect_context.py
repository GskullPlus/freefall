"""Keep the planner's zooms and accessibility hints tied to the same region."""

import asyncio
from io import BytesIO

import pytest
from PIL import Image

from freefall.providers.base import ProviderError
from freefall.providers.fake import FakeProvider
from freefall.commands import NORM1000
from freefall.brain.loop import zoom_note
from freefall.types import DisplayGeometry, Frame

from test_guide import guide_brain
from test_server import frame
from brain_host import as_brain_host


@pytest.fixture(autouse=True)
def _mac_brain(monkeypatch):
    # The gates here (guide_brain) name macOS: the brain reads key names like a Mac
    # on every runner (tests/conftest.py).
    as_brain_host(monkeypatch, "macos")


@pytest.mark.parametrize("screens", [1, 2, 3])
def test_inspect_numbers_crops_after_the_actual_screen_frames(screens):
    brain, _ = guide_brain(["inspect 96 64 80 70\ninspect 4 5 10 8\n", 'say "OK"\n'])
    brain.cfg.frames_per_turn = 3
    frame = brain.ring.newest()
    for i in range(1, screens):
        brain.ring.push(Frame(frame.jpeg, frame.width, frame.height, 0.1 + i))
    asyncio.run(brain.run("Explain the fields"))

    call = brain.provider.calls[1]
    context = call["messages"][1].content
    assert call["images"] == screens + 2
    assert f"image {screens} for screen coordinates" in context
    assert f"Image {screens + 1} shows inspect (96, 64, 128, 96)" in context
    assert f"Image {screens + 2} shows inspect (4, 5, 14, 13)" in context


@pytest.mark.parametrize(
    ("region", "center"),
    [
        ("96 64 80 70", (112, 80)),  # clipped right and bottom
        ("-8 -4 20 14", (6, 5)),  # clipped left and top
        ("4 5 1 1", (4.5, 5.5)),  # one pixel
    ],
)
def test_inspect_queries_the_center_of_the_visible_pixels(region, center):
    brain, _ = guide_brain([f"inspect {region}\n", 'say "OK"\n'])
    brain.ring.newest().display = DisplayGeometry(1, -300, -50, 256, 192)
    seen = []
    brain.ax_chain = lambda x, y: seen.append((x, y)) or []
    asyncio.run(brain.run("Explain the field"))
    assert seen == [(-300 + 2 * center[0], -50 + 2 * center[1])]
    assert brain.provider.calls[1]["images"] == 2


def test_outside_inspect_does_not_report_an_unrelated_edge_control():
    brain, _ = guide_brain(["inspect 180 120 20 10\n", 'say "OK"\n'])
    brain.ring.newest().display = DisplayGeometry(1, 0, 0, 128, 96)
    seen = []
    brain.ax_chain = lambda x, y: seen.append((x, y)) or []
    asyncio.run(brain.run("Explain the field"))
    assert not seen
    call = brain.provider.calls[1]
    assert call["images"] == 1
    assert "outside the screenshot" in call["messages"][1].content


@pytest.mark.parametrize("change_on_call", [None, 1, 2], ids=["same-frame", "during-inspect", "during-error"])
def test_unreadable_reply_retries_with_zooms_only_on_the_same_frame(change_on_call):
    brain, _ = guide_brain([])
    brain.cfg.frames_per_turn = 2
    first = brain.ring.newest()
    brain.ring.push(Frame(first.jpeg, first.width, first.height, first.t + 1))
    requests = []

    async def stream(messages, *, images, **kwargs):
        requests.append((list(images), messages[-1].content))
        if len(requests) == change_on_call:
            # A fresh frame can have the same timestamp as the one it replaces.
            old = brain.ring.newest()
            brain.ring.push(Frame(frame(color="black")[13:], old.width, old.height, old.t))
        if len(requests) == 1:
            yield "inspect 96 64 80 70\ninspect 4 5 10 8\n"
        elif len(requests) == 2:
            raise ProviderError("ollama error: tool call parsing failed")
        else:
            yield 'say "OK"\n'

    brain.provider.stream = stream
    result = asyncio.run(brain.run("Explain the fields"))
    assert result.status == "done" and result.turns == 2
    assert len(requests) == 3
    original, _ = requests[1]
    retried, context = requests[2]
    assert len(original) == 4
    assert "could not be read by the model server" in context
    if change_on_call is not None:
        assert retried == brain.ring.latest(2)
        assert "shows inspect" not in context
    else:
        assert retried == original
        assert context.count("Image 3 shows inspect (96, 64, 128, 96)") == 1
        assert context.count("Image 4 shows inspect (4, 5, 14, 13)") == 1


class _ZoomRecorder(FakeProvider):
    """A provider that keeps the frames the brain sent, so a test can look
    at the zoom itself."""

    def __init__(self, script):
        super().__init__(script=script)
        self.sent: list[list[Frame]] = []

    async def stream(self, messages, *, images=(), **kwargs):
        self.sent.append(list(images))
        async for chunk in super().stream(messages, images=images, **kwargs):
            yield chunk


def _screen(width: int, height: int) -> Frame:
    """A screenshot big enough for the crops these tests ask for."""
    buf = BytesIO()
    Image.new("RGB", (width, height), "white").save(buf, "JPEG")
    return Frame(buf.getvalue(), width, height, 0.1)


def _zoom_of(region: str, screen: tuple[int, int] = (1280, 831)) -> tuple[int, int]:
    """Run one `inspect` on a fresh brain and return the zoom's size."""
    script = [f"inspect {region}\n", 'say "OK"\n']
    brain, _ = guide_brain(script)
    brain.provider = _ZoomRecorder(script)
    brain.ring.push(_screen(*screen), seq=18)
    asyncio.run(brain.run("Explain the fields"))
    # Turn 1 sent the screen; turn 2 sent the screen and the zoom.
    assert len(brain.provider.sent) == 2
    assert len(brain.provider.sent[1]) == 2
    zoom = brain.provider.sent[1][-1]
    return zoom.width, zoom.height


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        # The macOS Dock is a long, thin strip: 1280x51 in a 1280 wide frame.
        # The short edge (51) says the icons are too small to read, so the crop
        # is magnified to a short edge of 100 px (scale 100/51 = 1.96).
        ("0 0 200 51", (392, 100)),
        # Same short edge, a taller crop: the short edge still decides, so
        # scale is 100/90 = 1.11 and the crop grows to 222x100.
        ("0 0 200 90", (222, 100)),
        # A crop whose short edge is 51 px and whose long edge is 100 px:
        # scale is 100/51 = 1.96 (under the 4x cap) and the long edge stays
        # far below the frame width, so the crop becomes 196x100. The old
        # long-edge rule gave 4.0 here and a 400x204 crop.
        ("0 0 100 51", (196, 100)),
        # A square crop of exactly 100 px: scale is min(4.0, 100/100) = 1.0
        # and the long-edge cap (1280/100) does not bite, so it is unchanged.
        ("0 0 100 100", (100, 100)),
        # The whole Dock: the short edge wants scale 1.96, but the long edge
        # would then be 2509 px, so the frame width caps the scale at
        # 1280/1280 = 1.0 and the crop keeps its own size. The old long-edge
        # rule shrank it to 640x25, which made the icons smaller still.
        ("0 0 1280 51", (1280, 51)),
        # A crop whose short edge is already 100 px or more is readable, so
        # it keeps its own size. Without this floor the scale would be
        # 100/300 = 0.33 and a 300x300 square would shrink to 100x100, where
        # the icon it shows is too small to recognise: measured against a
        # real macOS screen, the planner hit the target 2/14 times in that
        # 100x100 zoom against 13/14 in main's 640x640 one.
        ("0 0 300 300", (300, 300)),
        # A crop just under the floor: the short edge (51) is too small to
        # read, so it is magnified to a 100 px short edge (scale 100/51).
        ("0 0 51 51", (100, 100)),
    ],
)
def test_inspect_zoom_is_scaled_by_the_short_edge(region, expected):
    assert _zoom_of(region) == expected


def test_inspect_zoom_of_a_thin_crop_is_bigger_than_the_old_long_edge_rule():
    # The old rule scaled by the long edge and only ever grew the crop, so a
    # 200x51 crop became 640x163 (scale 640/200 = 3.2). The short-edge rule
    # magnifies to a 100 px short edge instead: 392x100.
    assert _zoom_of("0 0 200 51") == (392, 100)
    assert (392, 100) != (640, 163)


def test_the_zoom_feedback_does_not_write_the_division_formula():
    """The division form measured harmful: the planner divides the *screen*
    coordinate a second time and lands far from the target."""
    brain, _ = guide_brain(["inspect 96 64 80 70\n", 'say "OK"\n'])
    asyncio.run(brain.run("Explain the fields"))
    context = brain.provider.calls[1]["messages"][1].content
    assert "zx/" not in context
    assert "zy/" not in context


def test_the_zoom_feedback_does_not_use_the_old_pixel_bounds_wording():
    """The old wording only named the bounds; it never said how to convert.
    This test fails if the old sentence comes back."""
    brain, _ = guide_brain(["inspect 96 64 80 70\n", 'say "OK"\n'])
    asyncio.run(brain.run("Explain the fields"))
    context = brain.provider.calls[1]["messages"][1].content
    assert "Zooms from the previous turn use pixel bounds" not in context


def test_the_zoom_feedback_says_which_image_is_the_screen():
    brain, _ = guide_brain(["inspect 96 64 80 70\n", 'say "OK"\n'])
    brain.cfg.frames_per_turn = 2
    frame = brain.ring.newest()
    brain.ring.push(Frame(frame.jpeg, frame.width, frame.height, 0.2))
    asyncio.run(brain.run("Explain the fields"))
    context = brain.provider.calls[1]["messages"][1].content
    assert "Use image 2 for screen coordinates." in context
    # The zoom is the image after the two screen frames.
    assert "Image 3 shows inspect (96, 64, 128, 96)" in context
    assert "Its top-left pixel is screen pixel (96, 64)" in context


def test_the_zoom_feedback_on_the_grid_says_how_to_convert_to_the_grid():
    """A planner on the 0-1000 grid needs the grid mapping as well, or it
    reads the pixel numbers as grid numbers."""
    brain, _ = guide_brain(["inspect 96 64 80 70\n", 'say "OK"\n'])
    brain.cfg.coordinate_space = NORM1000
    brain.space = NORM1000  # the space is read once, when the brain is built
    asyncio.run(brain.run("Explain the fields"))
    context = brain.provider.calls[1]["messages"][1].content
    assert "On the 0-1000 grid you write" in context
    # On the grid the inspect region is read as grid numbers, so it lands at
    # (12, 6, 22, 13) in the frame's pixels.
    assert "(12*1000/128, 6*1000/96)" in context
    assert "to (164, 125)" in context


def test_the_grid_anchor_does_not_change_with_the_next_frame_size():
    """The zoom's pixels are in the frame that asked for it, so its grid
    anchor must not move when the next turn's frame has another size
    (reported by jiangjiangshishi123)."""
    zoom = Frame(
        b"",
        80,
        60,
        0.1,
        label="inspect (625, 250, 750, 400)",
        meta={"zoom": (625, 250, 750, 400), "frame_size": (128, 96)},
    )
    anchors = {
        zoom_note(2, zoom, NORM1000, w, h).split("On the 0-1000 grid you write,")[-1].strip()
        for w, h in ((128, 96), (64, 48), (256, 192))
    }
    assert len(anchors) == 1
    assert "(625*1000/128, 250*1000/96)" in anchors.pop()
