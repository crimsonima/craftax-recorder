"""
Render a processed Craftax session to an MP4 video, for showing gameplay to
other people (for example on YouTube).

Views:
    agent   The 110x130 observations from observations.npy, scaled up
            (default 8x). Fast; needs only the processed session.
    human   Re-rendered from the stored recording with the recorder's
            704x832 renderer: exactly what the player saw. Needs JAX/craftax,
            the source copy in the session folder, and episode_io.py for
            .pkls.* recordings. Slower (one JAX render per step).

The action of each step is written in a caption row added under the inventory
HUD, so it never covers the game. (The HUD's black areas are slots for items
collected later, so they are not free space.)

Caption options:
    --color_effect   ineffective actions in red, others in white
                     (uses the session's validation.jsonl)
    --show_key       add the key that was pressed, e.g. "DO  [SPACE]"
    --show_step      show the transition index at the left

Timing:
    --steps_per_second   game steps shown per second (default 4)
    --auto_noop_speedup  show the recorder's automatic sleep/rest NOOPs this
                         many times faster (default 1 = no speed-up)

The file is H.264 / yuv420p at a standard frame rate (24 fps when the step
rate divides it), which YouTube and ordinary players handle well.

Usage:
    python render_session_video.py SESSION_DIR [-o OUTPUT.mp4] [options]

Requires numpy, pillow and imageio-ffmpeg (pip install imageio-ffmpeg).
"""

import argparse
import bz2
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OBSERVATIONS_FILENAME = "observations.npy"
TRANSITIONS_FILENAME = "transitions.npz"
SESSION_SUMMARY_FILENAME = "session.json"
VALIDATION_FILENAME = "validation.jsonl"

VIEWS = ("agent", "human")
DEFAULT_VIEW = "agent"
DEFAULT_SCALE = {"agent": 8, "human": 1}
DEFAULT_STEPS_PER_SECOND = 4.0
DEFAULT_END_HOLD_SECONDS = 1.0
DEFAULT_CRF = 18  # lower = better quality, larger file; 18 is visually lossless
DEFAULT_PRESET = "veryfast"  # x264 speed/size trade-off
STANDARD_VIDEO_FPS = (24, 30, 25, 60)

HUD_COLUMNS = 11  # observation width in HUD cells

TEXT_COLOR = (255, 255, 255)
INEFFECTIVE_COLOR = (235, 50, 50)
STEP_COLOR = (160, 160, 160)
CAPTION_BACKGROUND = (0, 0, 0)

DEFAULT_INPUT_SOURCE_CODES = {"KEYPRESS": 0, "NOOP": 1, "NOOP_SLEEP": 2, "NOOP_REST": 3}
AUTO_NOOP_CAPTIONS = {"NOOP_SLEEP": "NOOP (sleeping)", "NOOP_REST": "NOOP (resting)"}

FONT_CANDIDATES = [
    "DejaVuSans-Bold.ttf",  # Linux, and bundled with some Python installs
    "arialbd.ttf",  # Windows
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",  # macOS
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


# =============================================================================
# Text
# =============================================================================

_FONTS: dict[int, ImageFont.ImageFont] = {}


def load_font(size: int) -> ImageFont.ImageFont:
    font = _FONTS.get(size)
    if font is not None:
        return font
    for candidate in FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(candidate, size)
            break
        except OSError:
            continue
    else:
        try:
            font = ImageFont.load_default(size=size)  # Pillow >= 10.1
        except TypeError:
            font = ImageFont.load_default()
    _FONTS[size] = font
    return font


class CaptionRenderer:
    """
    Black caption strips with centered text. Strips are cached per
    (text, color); the optional step number is drawn on a copy per frame.
    """

    def __init__(self, width: int, height: int, show_step: bool):
        self.width = width
        self.height = height
        self.margin = max(4, height // 4)
        self.base_font_size = max(8, int(height * 0.55))
        self.step_font = load_font(max(8, int(height * 0.38)))
        self.show_step = show_step
        self.cache: dict[tuple, np.ndarray] = {}

        # Keep centered text clear of the step number on the left.
        if show_step:
            probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
            left, _, right, _ = probe.textbbox((0, 0), "step 00000", font=self.step_font)
            self.side_reserve = (right - left) + 2 * self.margin
        else:
            self.side_reserve = self.margin

    def _fitting_font(self, draw: ImageDraw.ImageDraw, text: str):
        available = self.width - 2 * self.side_reserve
        size = self.base_font_size
        while True:
            font = load_font(size)
            box = draw.textbbox((0, 0), text, font=font)
            if box[2] - box[0] <= available or size <= 8:
                return font, box
            size -= 2

    def strip(self, text: str, color: tuple[int, int, int]) -> np.ndarray:
        key = (text, color)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        image = Image.new("RGB", (self.width, self.height), CAPTION_BACKGROUND)
        if text:
            draw = ImageDraw.Draw(image)
            font, (left, top, right, bottom) = self._fitting_font(draw, text)
            x = (self.width - (right - left)) // 2 - left
            y = (self.height - (bottom - top)) // 2 - top
            draw.text((x, y), text, font=font, fill=color)

        strip = np.asarray(image, dtype=np.uint8)
        self.cache[key] = strip
        return strip

    def render(self, text: str, color: tuple[int, int, int], step: int | None) -> np.ndarray:
        strip = self.strip(text, color)
        if not self.show_step or step is None:
            return strip

        image = Image.fromarray(strip.copy())
        draw = ImageDraw.Draw(image)
        label = f"step {step}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=self.step_font)
        y = (self.height - (bottom - top)) // 2 - top
        draw.text((self.margin - left, y), label, font=self.step_font, fill=STEP_COLOR)
        return np.asarray(image, dtype=np.uint8)


# =============================================================================
# Session data
# =============================================================================


def load_session(session_dir: Path):
    session_dir = Path(session_dir)
    missing = [
        name
        for name in (OBSERVATIONS_FILENAME, TRANSITIONS_FILENAME, SESSION_SUMMARY_FILENAME)
        if not (session_dir / name).exists()
    ]
    if missing:
        raise FileNotFoundError(f"{session_dir} is missing: {', '.join(missing)}")

    observations = np.load(session_dir / OBSERVATIONS_FILENAME, mmap_mode="r", allow_pickle=False)
    with np.load(session_dir / TRANSITIONS_FILENAME, allow_pickle=False) as npz:
        transitions = {name: npz[name] for name in npz.files}
    with (session_dir / SESSION_SUMMARY_FILENAME).open("r", encoding="utf-8") as file:
        summary = json.load(file)

    if len(observations) != len(transitions["action"]) + 1:
        raise ValueError("observations.npy must hold one more frame than there are transitions.")
    return observations, transitions, summary


def load_effectiveness(session_dir: Path) -> dict[int, Any] | None:
    path = Path(session_dir) / VALIDATION_FILENAME
    if not path.exists():
        return None
    effects = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                row = json.loads(line)
                effects[int(row["transition_idx"])] = row.get("effective")
    return effects


def action_names() -> dict[int, str]:
    try:
        from craftax.craftax.constants import Action

        return {action.value: action.name for action in Action}
    except Exception:
        return {}


def default_video_name(summary: dict, session_dir: Path) -> str:
    participant = summary.get("participant_id") or session_dir.parent.name
    recording = summary.get("recording_session_id")
    episode = summary.get("episode_index")
    if recording and recording != summary.get("session_id") and episode is not None:
        return f"{participant}_{str(recording)[:8]}_ep{int(episode):03d}.mp4"
    return f"{participant}_{str(summary.get('session_id') or session_dir.name)[:8]}.mp4"


def source_copy_path(session_dir: Path, summary: dict) -> Path:
    name = summary.get("source", {}).get("processed_source_filename") or "source.pkl.pbz2"
    return Path(session_dir) / name


def choose_video_fps(steps_per_second: float) -> int:
    for fps in STANDARD_VIDEO_FPS:
        ratio = fps / steps_per_second
        if ratio >= 1 and abs(ratio - round(ratio)) < 1e-9:
            return fps
    return 30


# =============================================================================
# Game frames
# =============================================================================


def scale_up(image: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return np.ascontiguousarray(image)
    return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)


class AgentFrames:
    """Frames from observations.npy (random access)."""

    def __init__(self, observations: np.ndarray, scale: int):
        self.observations = observations
        self.scale = scale
        height, width = observations.shape[1:3]
        self.width = width * scale
        self.height = height * scale
        self.caption_height = (width // HUD_COLUMNS) * scale

    def get(self, index: int) -> np.ndarray:
        return scale_up(np.asarray(self.observations[index]), self.scale)


def import_episode_io(session_dir: Path):
    try:
        import episode_io

        return episode_io
    except ImportError:
        pass
    # Fall back to the importer's folder: processed_data/<participant>/<session>.
    for folder in (Path(__file__).resolve().parent, Path(session_dir).resolve().parents[2]):
        if (folder / "episode_io.py").exists():
            sys.path.insert(0, str(folder))
            import episode_io

            return episode_io
    raise RuntimeError(
        "Human view of this recording needs episode_io.py next to "
        "render_session_video.py (or next to the processed_data folder)."
    )


def iter_source_states(source_path: Path, session_dir: Path) -> Iterator[Any]:
    """state[0], state[1], ... from the session's stored recording."""
    with open(source_path, "rb") as file:
        magic = file.read(4)

    if magic.startswith(b"\x28\xb5\x2f\xfd"):  # zstd: always the v3 stream format
        legacy = None
    else:
        with bz2.BZ2File(source_path, "rb") as file:
            first = pickle.load(file)
        if isinstance(first, dict) and first.get("type") == "header":
            legacy = None
        elif isinstance(first, dict) and "state" in first:
            legacy = first  # v1/v2: one pickled dictionary
        else:
            raise ValueError(f"{source_path.name}: unrecognized recording format.")
        del first

    if legacy is not None:
        yield from legacy["state"]
        return

    episode_io = import_episode_io(session_dir)
    for record in episode_io.iter_records(source_path):
        kind = record.get("type")
        if kind == "header":
            yield record["initial_state"]
        elif kind == "step":
            yield record["state"]


class HumanFrames:
    """
    Frames re-rendered from the recording at the recorder's resolution.
    Sequential access only (indices must not decrease).
    """

    def __init__(self, session_dir: Path, summary: dict, scale: int, progress=print):
        source_path = source_copy_path(session_dir, summary)
        if not source_path.exists():
            raise FileNotFoundError(
                f"Human view needs the stored recording ({source_path.name}) in the "
                "session folder; re-import the recording to create it."
            )

        import jax
        from craftax.craftax.constants import BLOCK_PIXEL_SIZE_HUMAN, INVENTORY_OBS_HEIGHT, OBS_DIM
        from craftax.craftax.renderer import make_craftax_pixel_renderer

        progress("Preparing the human-view renderer (JAX compiles it first)...")
        self.render_fn = jax.jit(make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_HUMAN))
        self.scale = scale
        self.width = OBS_DIM[1] * BLOCK_PIXEL_SIZE_HUMAN * scale
        self.height = (OBS_DIM[0] + INVENTORY_OBS_HEIGHT) * BLOCK_PIXEL_SIZE_HUMAN * scale
        self.caption_height = BLOCK_PIXEL_SIZE_HUMAN * scale

        self.states = iter_source_states(source_path, session_dir)
        self.next_index = 0
        self.cached_index = -1
        self.cached_frame: np.ndarray | None = None

    def get(self, index: int) -> np.ndarray:
        if index == self.cached_index:
            return self.cached_frame
        if index < self.next_index:
            raise RuntimeError("Human-view frames must be requested in order.")

        while self.next_index <= index:
            try:
                state = next(self.states)
            except StopIteration:
                raise ValueError(f"The recording ended before state {index}.") from None
            if self.next_index == index:
                pixels = np.asarray(self.render_fn(state))
                frame = np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
                self.cached_frame = scale_up(frame, self.scale)
                self.cached_index = index
            self.next_index += 1

        return self.cached_frame


# =============================================================================
# Rendering
# =============================================================================


def render_video(
    session_dir: Path,
    output_path: Path,
    view: str = DEFAULT_VIEW,
    scale: int | None = None,
    steps_per_second: float = DEFAULT_STEPS_PER_SECOND,
    start: int = 0,
    end: int | None = None,
    color_effect: bool = False,
    show_key: bool = False,
    show_step: bool = False,
    auto_noop_speedup: int = 1,
    end_hold_seconds: float = DEFAULT_END_HOLD_SECONDS,
    video_fps: int | None = None,
    crf: int = DEFAULT_CRF,
    preset: str = DEFAULT_PRESET,
    progress=print,
) -> Path:
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("The 'imageio-ffmpeg' package is required: pip install imageio-ffmpeg") from None

    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}.")
    scale = DEFAULT_SCALE[view] if scale is None else int(scale)
    if scale < 1 or steps_per_second <= 0:
        raise ValueError("scale and steps_per_second must be positive.")
    speedup = max(1, int(auto_noop_speedup))

    session_dir = Path(session_dir)
    observations, transitions, summary = load_session(session_dir)
    num_transitions = len(transitions["action"])

    end = num_transitions if end is None else min(int(end), num_transitions)
    start = max(0, int(start))
    if start >= end:
        raise ValueError(f"Nothing to render: start={start}, end={end}.")

    effects = None
    if color_effect:
        effects = load_effectiveness(session_dir)
        if effects is None:
            progress("WARNING: no validation.jsonl in the session; all actions stay white.")

    names = action_names()
    codes = summary.get("transitions", {}).get("input_source_codes") or DEFAULT_INPUT_SOURCE_CODES
    source_names = {int(code): name for name, code in codes.items()}
    input_sources = transitions.get("input_source")
    pressed_keys = transitions.get("pressed_key")

    def auto_noop(t: int) -> str | None:
        if input_sources is None:
            return None
        name = source_names.get(int(input_sources[t]))
        return name if name in AUTO_NOOP_CAPTIONS else None

    def caption(t: int) -> tuple[str, tuple[int, int, int]]:
        auto = auto_noop(t)
        if auto is not None:
            text = AUTO_NOOP_CAPTIONS[auto] + (" >>" if speedup > 1 else "")
        else:
            action = int(transitions["action"][t])
            text = names.get(action, f"ACTION {action}").replace("_", " ")
            if show_key and pressed_keys is not None and str(pressed_keys[t]):
                text += f"  [{pressed_keys[t]}]"
        color = TEXT_COLOR
        if effects is not None and effects.get(t) is False:
            color = INEFFECTIVE_COLOR
        return text, color

    frames = (
        AgentFrames(observations, scale)
        if view == "agent"
        else HumanFrames(session_dir, summary, scale, progress)
    )
    width, game_height = frames.width, frames.height
    captions = CaptionRenderer(width, frames.caption_height, show_step)
    height = game_height + frames.caption_height  # always even

    def compose(game: np.ndarray, text: str, color, step: int | None) -> np.ndarray:
        return np.ascontiguousarray(
            np.concatenate([game, captions.render(text, color, step)], axis=0)
        )

    # Each normal step is sent `speedup` times at `steps_per_second * speedup`
    # frames per second; automatic NOOPs are sent once, so they play faster.
    input_fps = steps_per_second * speedup
    video_fps = video_fps or choose_video_fps(steps_per_second)
    hold_frames = max(1, int(round(end_hold_seconds * input_fps)))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.stem + ".partial" + output_path.suffix)

    total = end - start
    progress(
        f"Rendering {total:,} steps: {view} view, {width}x{height}, "
        f"{steps_per_second:g} steps/s, {video_fps} fps video"
    )

    writer = imageio_ffmpeg.write_frames(
        str(temporary_path),
        (width, height),
        fps=input_fps,
        codec="libx264",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=1,
        output_params=[
            "-vf", f"fps={video_fps}",  # repeat frames up to a standard rate
            "-crf", str(crf),
            "-preset", preset,
            "-tune", "animation",
            "-movflags", "+faststart",  # lets YouTube/players start before full download
        ],
    )

    report_every = max(1, total // 50)
    try:
        writer.send(None)
        for index, t in enumerate(range(start, end), start=1):
            text, color = caption(t)
            frame = compose(frames.get(t), text, color, t)
            for _ in range(1 if (speedup > 1 and auto_noop(t)) else speedup):
                writer.send(frame)
            if index % report_every == 0 or index == total:
                progress(f"Rendered {index:,}/{total:,} steps ({100.0 * index / total:.1f}%)")

        # After a terminal step the next state is the following episode's
        # reset world, so hold the last gameplay frame instead.
        if bool(transitions["done"][end - 1]):
            final = compose(frames.get(end - 1), "EPISODE ENDED", TEXT_COLOR, None)
        else:
            final = compose(frames.get(end), "END" if end == num_transitions else "", TEXT_COLOR, None)
        for _ in range(hold_frames):
            writer.send(final)
        writer.close()
    except BaseException:
        try:
            writer.close()
        except Exception:
            pass
        temporary_path.unlink(missing_ok=True)
        raise

    temporary_path.replace(output_path)
    progress(f"Saved {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a processed Craftax session to MP4.")
    parser.add_argument("session_dir", type=Path, help="Processed session folder.")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output .mp4 path. Default: <participant>_<session>_ep<N>.mp4 in the current folder.")
    parser.add_argument("--view", choices=VIEWS, default=DEFAULT_VIEW,
                        help="agent: 110x130 observations scaled up (fast). human: what the player saw, 704x832 (slower).")
    parser.add_argument("--scale", type=int, default=None,
                        help="Integer pixel scale. Default: 8 for agent view (880x1120), 1 for human view (704x896).")
    parser.add_argument("--steps_per_second", type=float, default=DEFAULT_STEPS_PER_SECOND,
                        help=f"Game steps shown per second. Default: {DEFAULT_STEPS_PER_SECOND:g}.")
    parser.add_argument("--start", type=int, default=0, help="First transition to include.")
    parser.add_argument("--end", type=int, default=None, help="Stop before this transition.")
    parser.add_argument("--color_effect", action="store_true",
                        help="Show ineffective actions in red (needs validation.jsonl).")
    parser.add_argument("--show_key", action="store_true", help="Add the pressed key to the action text.")
    parser.add_argument("--show_step", action="store_true", help="Show the transition index at the left.")
    parser.add_argument("--auto_noop_speedup", type=int, default=1,
                        help="Play the recorder's automatic sleep/rest NOOPs this many times faster. Default: 1.")
    parser.add_argument("--end_hold_seconds", type=float, default=DEFAULT_END_HOLD_SECONDS,
                        help="How long the last frame stays on screen.")
    parser.add_argument("--video_fps", type=int, default=None,
                        help="Frame rate of the file. Default: 24 if the step rate divides it, else 30/25/60.")
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF, help="x264 quality (lower is better).")
    parser.add_argument("--preset", default=DEFAULT_PRESET, help="x264 preset (ultrafast ... veryslow).")
    args = parser.parse_args()

    try:
        session_dir = args.session_dir.resolve()
        output = args.output
        if output is None:
            _, _, summary = load_session(session_dir)
            output = Path.cwd() / default_video_name(summary, session_dir)
        render_video(
            session_dir,
            output,
            view=args.view,
            scale=args.scale,
            steps_per_second=args.steps_per_second,
            start=args.start,
            end=args.end,
            color_effect=args.color_effect,
            show_key=args.show_key,
            show_step=args.show_step,
            auto_noop_speedup=args.auto_noop_speedup,
            end_hold_seconds=args.end_hold_seconds,
            video_fps=args.video_fps,
            crf=args.crf,
            preset=args.preset,
            progress=lambda message: print(message, flush=True),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
