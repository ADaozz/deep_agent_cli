"""Portrait frames, terminal input coexistence and render lifecycle regressions."""

import asyncio
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageSequence
from prompt_toolkit.input.vt100_parser import Vt100Parser
from prompt_toolkit.keys import Keys
import pytest

from agent.companion.pixel_icon import render_pixel_icon
from agent.companion.avatar import Avatar, CLIPS, work_loop
from agent.companion.image_protocol import ESC, FRAMES, GraphicsReplies, QUERY_ID, ST


def test_work_loop_uses_partial_reversals_without_repeating_the_turning_frame():
    assert list(islice(work_loop(1, 3), 13)) == list(map(int, "1232321212321"))


def test_unsupported_terminal_and_static_fallback():
    avatar = Avatar()
    assert avatar.rows("lain", "observing", "") == render_pixel_icon("lain")
    assert avatar.request == ("lain", True)
    avatar.protocol = "kitty"
    assert avatar.rows("aoi", "curious", "") == render_pixel_icon("aoi")
    assert avatar.request == ("aoi", False)
    avatar.cell = (8, 16)
    avatar.static = True
    avatar.advance("lain", True, 0)
    assert avatar.frame == 0 and avatar.deadline == 0


@pytest.mark.parametrize("name", ["lain", "aoi"])
def test_idle_blink_repeats_and_work_interrupts_it(name):
    avatar = Avatar()
    avatar.advance(name, False, 10)
    assert (avatar.frame, avatar.deadline) == (0, 14)
    for _ in range(2):
        avatar.advance(name, False, avatar.deadline - 0.01)
        assert avatar.frame == 0
        for frame, duration in ((2, 0.085), (3, 0.085), (2, 0.085), (0, 4)):
            now = avatar.deadline
            avatar.advance(name, False, now)
            assert avatar.frame == frame
            assert avatar.deadline == pytest.approx(now + duration)
    avatar.advance(name, False, avatar.deadline)
    assert avatar.frame == 2
    now = avatar.deadline - 0.01
    avatar.advance(name, True, now)
    assert avatar.frame == 0
    assert avatar.deadline == pytest.approx(now + CLIPS[name][2])


@pytest.mark.parametrize(("name", "filename"), [("lain", "玲音键盘动作"), ("aoi", "向日葵手机动作")])
def test_decoded_frames_and_playback(name, filename):
    width, height, delay, first = CLIPS[name]
    with Image.open(Path(__file__).parents[1] / "assets" / f"{filename}.gif") as gif:
        assert gif.size == (width, height) and gif.n_frames == 16
        for index, original in enumerate(ImageSequence.Iterator(gif)):
            with Image.open(FRAMES / f"{name}-{index}.png") as packaged:
                assert packaged.convert("RGBA").tobytes() == original.convert("RGBA").tobytes()
            assert original.info["duration"] == round(delay * 1000)
    avatar = Avatar()
    frames = []
    for i in range(60):
        avatar.advance(name, True, i * delay + i * .00001)
        frames.append(avatar.frame)
    assert frames[:13] == list(range(13))
    assert set(frames[13:]) == set(range(first, 13))
    assert all(abs(a - b) == 1 for a, b in zip(frames, frames[1:]))
    for i, frame in enumerate((13, 14, 15, 0, 0)):
        avatar.advance(name, False, 20 + i * (delay + .00001))
        assert avatar.frame == frame
    assert avatar.deadline == pytest.approx(24 + 3 * (delay + .00001))
    avatar.advance(name, False, avatar.deadline)
    assert avatar.frame == 2


def test_split_terminal_replies_preserve_paste_and_editor_keys():
    replies, keys = [], []
    parser = GraphicsReplies(Vt100Parser(keys.append), lambda *args: replies.append(args))
    da = ESC + "[?62;4;22c"
    stream = f"a{ESC}[D{ESC}_Gi={QUERY_ID};OK{ST}{da}{ESC}[6;20;10t{ESC}[200~{da}{ESC}[201~b"
    for char in stream:
        parser.feed(char)
    parser.flush()
    assert replies == [
        ("OK", None, None, None), (None, "62;4;22", None, None),
        (None, None, "20", "10"),
    ]
    assert [item.key for item in keys] == ["a", Keys.Left, Keys.BracketedPaste, "b"]
    assert keys[2].data == da


@pytest.mark.parametrize("protocol", ["sixel", "kitty"])
def test_repaint_move_hide_switch_and_exit(protocol, monkeypatch):
    now = 10.0
    monkeypatch.setattr("agent.companion.avatar.monotonic", lambda: now)

    async def run():
        nonlocal now
        avatar = Avatar()
        avatar.protocol, avatar.cell = protocol, (8, 16)
        output = []
        pos = SimpleNamespace(xpos=80, ypos=4)
        screen = SimpleNamespace(visible_windows_to_write_positions={avatar.window: pos})
        app = SimpleNamespace(
            is_done=False, loop=asyncio.get_running_loop(), create_background_task=asyncio.create_task,
            renderer=SimpleNamespace(last_rendered_screen=screen), invalidate=lambda: None,
            output=SimpleNamespace(write_raw=output.append, flush=lambda: None, get_size=lambda: (180, 50)),
        )
        avatar.probed_size = app.output.get_size()

        async def draw(name):
            for _ in range(3):
                app.renderer.last_rendered_screen = screen
                avatar.rows(name, "idle", "")
                avatar.after_render(app)
                if avatar.pending:
                    await avatar.pending
                if avatar.shown:
                    break
            assert avatar.shown[4:] == (name, 0)
            assert avatar.timer is not None

        await draw("lain")
        image_count = len(output)
        avatar.after_render(app)
        assert len(output) == image_count
        pos.xpos += 2
        await draw("lain")
        await draw("aoi")
        assert avatar.shown[1] >= pos.xpos
        if protocol == "kitty":
            assert sum("a=t," in data for data in output) == 2
            assert any("a=d,d=I," in data for data in output)
        else:
            assert any(f"{ESC}P0;1q" in data for data in output)
        now = avatar.deadline
        avatar.after_render(app)
        if avatar.pending:
            await avatar.pending
            avatar.after_render(app)
        assert avatar.shown[4:] == ("aoi", 2)
        assert avatar.timer is not None
        avatar.request = None
        avatar.after_render(app)
        assert avatar.timer is None and avatar.shown is None and not avatar.uploaded
        if protocol == "sixel":
            assert app.renderer._last_screen is None
        await draw("aoi")
        avatar.close(app)
        assert avatar.timer is None and not avatar.uploaded

    asyncio.run(run())
