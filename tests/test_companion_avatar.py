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
        pos = SimpleNamespace(xpos=80, ypos=4, width=46, height=12)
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


@pytest.mark.parametrize("program, term, mux, expected", [
    ("iTerm.app", "xterm-256color", "", "iterm2"),
    ("iTerm.app", "screen-256color", "", None),
    ("iTerm.app", "xterm-256color", "TMUX", None),
    ("iTerm.app", "xterm-256color", "STY", None),
    ("vscode", "xterm-256color", "", "probe"),
    ("", "dumb", "", None),
])
def test_graphics_probe_uses_direct_tty_only(monkeypatch, program, term, mux, expected):
    from io import StringIO
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.output.vt100 import Vt100_Output
    from agent.companion.image_protocol import QUERY

    for name in ("TMUX", "STY", "ZELLIJ"):
        monkeypatch.delenv(name, raising=False)
    if mux:
        monkeypatch.setenv(mux, "on")
    monkeypatch.setenv("TERM", term)
    monkeypatch.setenv("TERM_PROGRAM", program)
    monkeypatch.setattr("os.isatty", lambda fd: True)
    stream = StringIO()
    output = Vt100_Output(stream, lambda: Size(48, 180), term=term)
    monkeypatch.setattr(output, "fileno", lambda: -1)
    parser = Vt100Parser(lambda key: None)
    app = SimpleNamespace(output=output, input=SimpleNamespace(fileno=lambda: -1, vt100_parser=parser),
                          invalidate=lambda: None)
    avatar = Avatar()
    avatar._probe(app)
    assert stream.getvalue() == (QUERY if expected == "probe" else "")
    if expected == "probe":
        app.input.vt100_parser.feed(f"{ESC}[?62;4c{ESC}[6;9999;9999t")
        assert avatar.protocol == "sixel" and avatar.cell is None
        app.input.vt100_parser.feed(f"{ESC}[6;20;10t{ESC}_Gi={QUERY_ID};OK{ST}{ESC}[?62;4c")
        assert avatar.protocol == "kitty" and avatar.cell == (10, 20)
        app.is_done = False
        app.renderer = SimpleNamespace(last_rendered_screen=None)
        avatar.after_render(app)
        assert avatar.cell is None
        avatar._probe(app)
        assert stream.getvalue() == QUERY + ESC + "[16t"
        assert app.input.vt100_parser.parser is parser
    else:
        assert avatar.protocol == expected
    avatar.close(app)
    assert app.input.vt100_parser is parser


def test_iterm_static_portrait_is_bounded_and_not_resent_on_every_redraw():
    from base64 import b64decode

    avatar = Avatar()
    avatar.protocol = "iterm2"
    output = []
    pos = SimpleNamespace(xpos=70, ypos=5, width=46, height=12)
    screen = SimpleNamespace(visible_windows_to_write_positions={avatar.window: pos})
    app = SimpleNamespace(
        is_done=False, renderer=SimpleNamespace(last_rendered_screen=screen), invalidate=lambda: None,
        output=SimpleNamespace(write_raw=output.append, flush=lambda: None, get_size=lambda: (180, 48)),
    )
    avatar.probed_size = app.output.get_size()
    avatar.rows("lain", "focused", "")
    avatar.after_render(app)
    avatar.after_render(app)
    assert len(output) == 1 and avatar.timer is None
    assert output[0].startswith(f"{ESC}7{ESC}[6;71H{ESC}]1337;File=inline=1;width=24;height=12;preserveAspectRatio=1:")
    assert output[0].endswith(f"\a{ESC}8")
    assert b64decode(output[0].split(":", 1)[1].split("\a")[0], validate=True) == (FRAMES / "lain-0.png").read_bytes()
    pos.height = 8
    avatar.after_render(app)
    assert avatar.shown is None and app.renderer._last_screen is None
    assert len(output) == 1


@pytest.mark.parametrize("name", ["lain", "aoi"])
def test_monochrome_fallback_has_solid_detail_without_color(name):
    from prompt_toolkit.output.color_depth import ColorDepth
    from prompt_toolkit.utils import get_cwidth

    avatar = Avatar()
    avatar.before_render(SimpleNamespace(is_done=False, color_depth=ColorDepth.DEPTH_1_BIT))
    rows = avatar.rows(name, "idle", "")
    assert len(rows) == 12
    art = ["".join(t for _, t in line) for line in rows]
    assert all(get_cwidth(row) == 24 for row in art)
    assert "█" in "".join(art) and "░" in "".join(art)
    assert all(not style for row in rows for style, _ in row)


def test_sixel_cancel_on_hide_and_encoding_failure(monkeypatch):
    async def run():
        avatar = Avatar()
        avatar.protocol, avatar.cell = "sixel", (8, 16)
        screen = SimpleNamespace(visible_windows_to_write_positions={avatar.window: SimpleNamespace(xpos=0, ypos=0, width=46, height=12)})
        app = SimpleNamespace(
            is_done=False, loop=asyncio.get_running_loop(), create_background_task=asyncio.create_task,
            renderer=SimpleNamespace(last_rendered_screen=screen), invalidate=lambda: None,
            output=SimpleNamespace(get_size=lambda: (180, 50)),
        )
        avatar.probed_size = app.output.get_size()
        avatar.rows("lain", "idle", "")
        avatar.after_render(app)
        task = avatar.pending
        avatar.request = None
        avatar.after_render(app)
        assert avatar.pending is None
        with pytest.raises(asyncio.CancelledError):
            await task

        def fail(*args):
            raise OSError("missing frame")

        monkeypatch.setattr("agent.companion.avatar.sixel_frame", fail)
        avatar.rows("aoi", "idle", "")
        avatar.after_render(app)
        await avatar.pending
        assert avatar.rows("aoi", "idle", "") == render_pixel_icon("aoi")
        assert avatar.timer is None and avatar.pending is None

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["kitty", "sixel"])
@pytest.mark.parametrize("cell", [(7, 14), (9, 20), (14, 16), (20, 42)])
def test_native_placement_stays_within_avatar_cells(protocol, cell):
    avatar = Avatar()
    avatar.protocol, avatar.cell = protocol, cell
    pos = SimpleNamespace(xpos=53, ypos=4)
    cw, ch = cell
    for name in CLIPS:
        key, width, height = avatar._placement(pos, name)
        if protocol == "sixel":
            width, height = (width + cw - 1) // cw, (height + ch - 1) // ch
        left, top = key.x - pos.xpos, key.y - pos.ypos
        right, bottom = 24 - left - width, 12 - top - height
        assert min(left, top, right, bottom) >= 0
        assert abs(left - right) <= 1 and abs(top - bottom) <= 1


def test_kitty_upload_roundtrip_and_chunk_boundaries():
    from base64 import b64decode
    from agent.companion.image_protocol import kitty_upload

    chunks = kitty_upload("aoi", 0, 17).removesuffix(ST).split(ST)
    encoded = []
    for index, chunk in enumerate(chunks):
        command, payload = chunk.split(";", 1)
        if not index:
            assert command.startswith(f"{ESC}_Ga=t,t=d,f=100,i=17,")
        assert command.endswith(f"m={int(index < len(chunks)-1)},q=2")
        assert 0 < len(payload) <= 4096
        encoded.append(payload)
    assert b64decode("".join(encoded), validate=True) == (FRAMES / "aoi-0.png").read_bytes()


@pytest.mark.parametrize("protocol", ["sixel", "kitty"])
@pytest.mark.parametrize("show_cursor", [True, False])
def test_avatar_frame_pins_renderer_cursor_and_autowrap_for_real_renderer(protocol, show_cursor, monkeypatch):
    from prompt_toolkit.data_structures import Point, Size

    monkeypatch.setattr("agent.companion.avatar.sixel_frame", lambda *args: f"{ESC}P0;1q{ST}")
    avatar = Avatar()
    avatar.protocol, avatar.cell = protocol, (8, 16)
    output = []
    pos = SimpleNamespace(xpos=80, ypos=4, width=46, height=12)
    screen = SimpleNamespace(visible_windows_to_write_positions={avatar.window: pos}, show_cursor=show_cursor)
    renderer = SimpleNamespace(
        last_rendered_screen=screen,
        _cursor_pos=Point(x=2, y=38),
        _last_size=Size(rows=44, columns=170),
        full_screen=True,
    )
    app = SimpleNamespace(
        is_done=False, loop=SimpleNamespace(call_later=lambda *_args: None), create_background_task=None,
        renderer=renderer, invalidate=lambda: None,
        output=SimpleNamespace(write_raw=output.append, flush=lambda: None, get_size=lambda: Size(rows=44, columns=170)),
    )
    avatar.probed_size = app.output.get_size()
    if protocol == "sixel":
        avatar.sixel_size = avatar.cell
        avatar.sixels[("lain", 0)] = f"{ESC}P0;1q{ST}"
    avatar.rows("lain", "idle", "")
    avatar.after_render(app)

    assert len(output) == 1
    seq = output[0]
    assert seq.startswith(f"{ESC}[?25l{ESC}7")
    assert f"{ESC}8{ESC}[?7l{ESC}[0m{ESC}[39;3H" in seq
    if show_cursor:
        assert seq.endswith(f"{ESC}[39;3H{ESC}[?25h")
    else:
        assert seq.endswith(f"{ESC}[39;3H")
        assert f"{ESC}[?25h" not in seq


def test_probe_swallows_oserror_and_repaint_anchors_fullscreen_cursor():
    from prompt_toolkit.data_structures import Point, Size

    avatar = Avatar()
    avatar.replies = SimpleNamespace(parser=None)
    size = Size(rows=40, columns=120)

    def fail_write(_data):
        raise OSError("broken pipe")

    broken_app = SimpleNamespace(
        output=SimpleNamespace(
            get_size=lambda: size,
            fileno=lambda: (_ for _ in ()).throw(OSError("no fd")),
            write_raw=fail_write,
            flush=lambda: (_ for _ in ()).throw(OSError("broken pipe")),
        ),
        invalidate=lambda: None,
    )
    avatar._probe(broken_app)  # Must not raise on closed PTY.

    calls = []
    renderer = SimpleNamespace(
        full_screen=True,
        _cursor_pos=Point(x=12, y=28),
        _last_style="stale",
        _last_screen="screen",
    )
    full_app = SimpleNamespace(
        renderer=renderer,
        output=SimpleNamespace(cursor_goto=lambda row, col: calls.append(("goto", row, col))),
        invalidate=lambda: calls.append(("invalidate",)),
    )
    avatar._repaint(full_app)
    assert calls == [("goto", 0, 0), ("invalidate",)]
    assert renderer._cursor_pos == Point(x=0, y=0)
    assert renderer._last_style is None
    assert renderer._last_screen is None

    minimal_calls = []
    minimal_renderer = SimpleNamespace(_last_screen="screen")
    minimal_app = SimpleNamespace(
        renderer=minimal_renderer,
        output=SimpleNamespace(),
        invalidate=lambda: minimal_calls.append("invalidate"),
    )
    avatar._repaint(minimal_app)
    assert minimal_renderer._last_screen is None
    assert minimal_calls == ["invalidate"]
