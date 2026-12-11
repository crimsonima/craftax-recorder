import argparse
import csv
import json
import os
import platform
import queue
import re
import sys
import threading
import time
import uuid

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pygame

from craftax.craftax.constants import (
    BLOCK_PIXEL_SIZE_HUMAN,
    INVENTORY_OBS_HEIGHT,
    OBS_DIM,
    Achievement,
    Action,
)
from craftax.craftax.envs.craftax_symbolic_env import CraftaxSymbolicEnv as CraftaxEnv
from craftax.craftax.renderer import make_craftax_pixel_renderer
from craftax.craftax_env import make_craftax_env_from_name

from episode_io import (
    CODECS,
    DEFAULT_COMPRESSION_LEVEL,
    FILE_SUFFIX,
    FORMAT_VERSION,
    TMP_SUFFIX,
    RecordStreamWriter,
    RunningEpisodeStats,
    require_codec,
    sync_to_disk,
)

RECORDER_VERSION = "0.3.1"
ENVIRONMENT_NAME = "Craftax-Symbolic-v1"

DEFAULT_MIN_EPISODE_STATES = 100
DEFAULT_QUEUE_SIZE = 256  # at most ~75 MB of states waiting to be written
DEFAULT_FLUSH_SECONDS = 5.0  # at most this much play is lost on a hard crash
EPISODE_SUMMARY_FILENAME = "episodes.csv"

# The game window is shrunk to fit the screen, leaving room for the menu bar,
# Dock or taskbar, and the window title bar.
WINDOW_MARGIN_X = 40
WINDOW_MARGIN_Y = 160
MIN_WINDOW_SCALE = 0.5


def is_writable_directory(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def get_application_directory() -> Path:
    """
    Folder for recorder_config.json and recordings/.

    Running from source: next to this file. Packaged executable: next to the
    executable, so volunteers find recordings/ beside the program. Exceptions,
    which use ~/Documents/Craftax Recorder instead: a macOS .app bundle (must
    not be written to), and a folder that is not writable (for example when
    the program was unpacked into Program Files).
    """
    if getattr(sys, "frozen", False):
        executable_dir = Path(sys.executable).resolve().parent
        fallback = Path.home() / "Documents" / "Craftax Recorder"
        if sys.platform == "darwin" and ".app/Contents/" in executable_dir.as_posix():
            return fallback
        if not is_writable_directory(executable_dir):
            return fallback
        return executable_dir

    return Path(__file__).resolve().parent


APPLICATION_DIR = get_application_directory()
CONFIG_PATH = APPLICATION_DIR / "recorder_config.json"
RECORDINGS_DIR = APPLICATION_DIR / "recordings"


KEY_MAPPING = {
    pygame.K_q: Action.NOOP,
    pygame.K_w: Action.UP,
    pygame.K_d: Action.RIGHT,
    pygame.K_s: Action.DOWN,
    pygame.K_a: Action.LEFT,
    pygame.K_SPACE: Action.DO,
    pygame.K_1: Action.MAKE_WOOD_PICKAXE,
    pygame.K_2: Action.MAKE_STONE_PICKAXE,
    pygame.K_3: Action.MAKE_IRON_PICKAXE,
    pygame.K_4: Action.MAKE_DIAMOND_PICKAXE,
    pygame.K_5: Action.MAKE_WOOD_SWORD,
    pygame.K_6: Action.MAKE_STONE_SWORD,
    pygame.K_7: Action.MAKE_IRON_SWORD,
    pygame.K_8: Action.MAKE_DIAMOND_SWORD,
    pygame.K_t: Action.PLACE_TABLE,
    pygame.K_TAB: Action.SLEEP,
    pygame.K_r: Action.PLACE_STONE,
    pygame.K_f: Action.PLACE_FURNACE,
    pygame.K_p: Action.PLACE_PLANT,
    pygame.K_e: Action.REST,
    pygame.K_COMMA: Action.ASCEND,
    pygame.K_PERIOD: Action.DESCEND,
    pygame.K_y: Action.MAKE_IRON_ARMOUR,
    pygame.K_u: Action.MAKE_DIAMOND_ARMOUR,
    pygame.K_i: Action.SHOOT_ARROW,
    pygame.K_o: Action.MAKE_ARROW,
    pygame.K_g: Action.CAST_FIREBALL,
    pygame.K_h: Action.CAST_ICEBALL,
    pygame.K_j: Action.PLACE_TORCH,
    pygame.K_z: Action.DRINK_POTION_RED,
    pygame.K_x: Action.DRINK_POTION_GREEN,
    pygame.K_c: Action.DRINK_POTION_BLUE,
    pygame.K_v: Action.DRINK_POTION_PINK,
    pygame.K_b: Action.DRINK_POTION_CYAN,
    pygame.K_n: Action.DRINK_POTION_YELLOW,
    pygame.K_m: Action.READ_BOOK,
    pygame.K_k: Action.ENCHANT_SWORD,
    pygame.K_l: Action.ENCHANT_ARMOUR,
    pygame.K_LEFTBRACKET: Action.MAKE_TORCH,
    pygame.K_RIGHTBRACKET: Action.LEVEL_UP_DEXTERITY,
    pygame.K_MINUS: Action.LEVEL_UP_STRENGTH,
    pygame.K_EQUALS: Action.LEVEL_UP_INTELLIGENCE,
    pygame.K_SEMICOLON: Action.ENCHANT_BOW,
}


SUMMARY_FIELDS = [
    "episode_index",
    "session_id",
    "recording_session_id",
    "filename",
    "num_gameplay_states",
    "num_stored_states",
    "num_actions",
    "terminated",
    "max_player_level",
    "total_reward",
    "episode_started_utc",
    "episode_finished_utc",
    "duration_seconds",
    "file_bytes",
]


def scalar_bool(value: Any) -> bool:
    return bool(np.asarray(value).item())


def scalar_int(value: Any) -> int:
    return int(np.asarray(value).item())


def scalar_float(value: Any) -> float:
    return float(np.asarray(value).item())


def prompt_for_participant_id() -> str:
    saved_participant_id = load_participant_id()

    while True:
        if saved_participant_id:
            raw_id = input(f"Participant ID [{saved_participant_id}]: ").strip()
            raw_id = raw_id or saved_participant_id
        else:
            raw_id = input("Participant ID (for example P001): ").strip()

        try:
            participant_id = validate_participant_id(raw_id)
        except ValueError as exc:
            print(f"\nInvalid participant ID: {exc}\n")
            continue

        confirm = (
            input(f"Confirm participant ID [{participant_id}]? (y/n): ").strip().lower()
        )

        if confirm == "y":
            save_participant_id(participant_id)
            return participant_id

        print()


def validate_participant_id(participant_id: str) -> str:
    participant_id = participant_id.strip().upper()

    if not re.fullmatch(r"[A-Z0-9_-]{1,32}", participant_id):
        raise ValueError(
            "Participant ID must contain only letters, numbers, underscores, "
            "or hyphens, and must be 1-32 characters long."
        )

    return participant_id


def load_participant_id() -> str:
    if not CONFIG_PATH.exists():
        return ""

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = json.load(file)
        return str(config.get("participant_id", "")).strip().upper()
    except (OSError, json.JSONDecodeError):
        return ""


def save_participant_id(participant_id: str) -> None:
    config = {"participant_id": participant_id}

    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)


def write_summary_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            file.flush()
            sync_to_disk(file)

        os.replace(temporary_path, path)

    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def choose_window_scale(
    native_size: tuple[int, int],
    requested_scale: float | None,
) -> float:
    """
    Scale for the game window. Uses the requested scale if given; otherwise
    the largest scale up to 1.0 at which the window fits on the screen.
    Must be called after pygame.init() and before the window is created.
    """
    if requested_scale is not None:
        return float(requested_scale)

    try:
        desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
    except (AttributeError, IndexError, pygame.error):
        info = pygame.display.Info()
        desktop_width, desktop_height = info.current_w, info.current_h

    if desktop_width <= 0 or desktop_height <= 0:
        return 1.0

    native_width, native_height = native_size
    scale = min(
        1.0,
        (desktop_width - WINDOW_MARGIN_X) / native_width,
        (desktop_height - WINDOW_MARGIN_Y) / native_height,
    )
    return max(MIN_WINDOW_SCALE, scale)


class CraftaxRenderer:
    def __init__(
        self,
        env: CraftaxEnv,
        env_params,
        pixel_render_size=4,
        window_scale: float | None = None,
    ):
        self.env = env
        self.env_params = env_params
        self.pixel_render_size = pixel_render_size
        self.pygame_events = []

        # Size the game renders at.
        self.native_size = (
            OBS_DIM[1] * BLOCK_PIXEL_SIZE_HUMAN * pixel_render_size,
            (OBS_DIM[0] + INVENTORY_OBS_HEIGHT)
            * BLOCK_PIXEL_SIZE_HUMAN
            * pixel_render_size,
        )

        pygame.init()
        pygame.display.set_caption("Craftax Demonstration Recorder")
        pygame.key.set_repeat(250, 75)

        # Shrink the window when the screen is too small to show it whole
        # (common on laptops, including MacBooks with the Dock visible).
        self.window_scale = choose_window_scale(self.native_size, window_scale)
        self.screen_size = (
            max(1, round(self.native_size[0] * self.window_scale)),
            max(1, round(self.native_size[1] * self.window_scale)),
        )
        self.window_info = {
            "native_size": list(self.native_size),
            "window_size": list(self.screen_size),
            "window_scale": self.window_scale,
            "scale_source": "argument" if window_scale is not None else "fit_to_screen",
        }

        self.screen_surface = pygame.display.set_mode(self.screen_size)

        self._render = jax.jit(make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_HUMAN))

    def update(self) -> None:
        self.pygame_events = list(pygame.event.get())
        pygame.display.flip()

    def render(self, env_state) -> None:
        self.screen_surface.fill((0, 0, 0))

        pixels = self._render(env_state)
        pixels = jnp.repeat(
            pixels,
            repeats=self.pixel_render_size,
            axis=0,
        )
        pixels = jnp.repeat(
            pixels,
            repeats=self.pixel_render_size,
            axis=1,
        )

        surface = pygame.surfarray.make_surface(np.array(pixels).transpose((1, 0, 2)))

        if self.screen_size != self.native_size:
            try:
                surface = pygame.transform.smoothscale(surface, self.screen_size)
            except ValueError:
                surface = pygame.transform.scale(surface, self.screen_size)

        self.screen_surface.blit(surface, (0, 0))

    def is_quit_requested(self) -> bool:
        return any(event.type == pygame.QUIT for event in self.pygame_events)

    def get_action_from_keypress(
        self,
        state,
    ) -> tuple[int, str | None, str] | None:
        """
        Returns:
            (action_value, pressed_key, input_source)

        pressed_key:
            Actual physical key name for a real key press.
            None for recorder-generated sleep/rest NOOPs.

        input_source:
            KEYPRESS
            NOOP          -- explicit Q press
            NOOP_SLEEP    -- automatic NOOP while sleeping
            NOOP_REST     -- automatic NOOP while resting
        """
        if scalar_bool(state.is_sleeping):
            return (
                Action.NOOP.value,
                None,
                "NOOP_SLEEP",
            )

        if scalar_bool(state.is_resting):
            return (
                Action.NOOP.value,
                None,
                "NOOP_REST",
            )

        for event in self.pygame_events:
            if event.type != pygame.KEYDOWN:
                continue

            if event.key not in KEY_MAPPING:
                continue

            action = KEY_MAPPING[event.key]
            pressed_key = pygame.key.name(event.key).upper()

            if action == Action.NOOP:
                input_source = "NOOP"
            else:
                input_source = "KEYPRESS"

            return (
                action.value,
                pressed_key,
                input_source,
            )

        return None


def print_new_achievements(old_achievements, new_achievements) -> None:
    for i in range(len(old_achievements)):
        if old_achievements[i] == 0 and new_achievements[i] == 1:
            print(
                f"{Achievement(i).name} "
                f"({new_achievements.sum()}/{len(Achievement)})"
            )


# --------------------------------------------------------------------------
# Streaming episode writer
# --------------------------------------------------------------------------


class RecorderWriteError(RuntimeError):
    """The background writer failed (for example, the disk is full)."""


_STOP = object()


class EpisodeStreamWriter:
    """
    Writes episodes to disk record by record on a background thread.

    The game loop hands over one small record per step through a bounded
    queue. Memory use is therefore limited by the queue size, not by how long
    an episode lasts. If the disk falls behind, the queue fills and the game
    loop waits briefly instead of buffering more states in RAM.

    Each episode is written to <name>.tmp and renamed to its final name only
    after its footer has been written. A .tmp file left behind by a crash
    holds everything up to the last flush and can be finalized with
    `python episode_io.py --recover <file>.tmp`.

    If writing fails, the error is stored and raised in the game loop on its
    next call to raise_if_failed(), so problems surface immediately.
    """

    def __init__(
        self,
        session_dir: Path,
        *,
        codec: str,
        compression_level: int,
        queue_size: int,
        flush_seconds: float,
    ):
        self.session_dir = session_dir
        self.summary_path = session_dir / EPISODE_SUMMARY_FILENAME
        self.codec = codec
        self.compression_level = compression_level
        self.flush_seconds = flush_seconds

        self.summary_rows: list[dict[str, Any]] = []
        self.error: BaseException | None = None

        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._current: RecordStreamWriter | None = None
        self._current_final_path: Path | None = None
        self._last_flush = time.monotonic()
        self._warned_backlog = False

        self.session_dir.mkdir(parents=True, exist_ok=True)
        write_summary_csv_atomic(self.summary_path, self.summary_rows)

        self._thread = threading.Thread(
            target=self._run,
            name="craftax-episode-writer",
            daemon=False,
        )
        self._thread.start()

    # ---- called from the game loop -------------------------------------

    def start_episode(self, final_path: Path, header: dict[str, Any]) -> None:
        self._put(("start", final_path, header))

    def add_step(self, record: dict[str, Any]) -> None:
        self._put(("step", record))

    def end_episode(
        self,
        footer: dict[str, Any],
        summary_row: dict[str, Any],
        keep: bool,
    ) -> None:
        self._put(("end", footer, summary_row, keep))

    def raise_if_failed(self) -> None:
        if self.error is not None:
            raise RecorderWriteError(
                f"Writing episode data failed: {self.error!r}"
            ) from self.error

    def close(self) -> None:
        """Wait for everything queued to be written, then stop the thread."""
        if self._thread.is_alive():
            self._queue.put(_STOP)
            self._thread.join()
        self.raise_if_failed()

    def _put(self, item) -> None:
        while True:
            self.raise_if_failed()
            try:
                self._queue.put(item, timeout=0.25)
                return
            except queue.Full:
                if not self._warned_backlog:
                    self._warned_backlog = True
                    print(
                        "\nWarning: the disk writer is falling behind; the game "
                        "pauses briefly while it catches up."
                    )

    # ---- background thread ---------------------------------------------

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=self.flush_seconds)
            except queue.Empty:
                item = None  # idle: just flush below

            if item is _STOP:
                break

            if self.error is not None:
                continue  # after a failure, keep draining so the game never blocks

            try:
                if item is not None:
                    self._handle(item)
                if (
                    self._current is not None
                    and time.monotonic() - self._last_flush >= self.flush_seconds
                ):
                    self._current.flush()
                    self._last_flush = time.monotonic()
            except BaseException as exc:
                self.error = exc
                self._abandon_current()

        # Normal shutdown sends end_episode first; this only matters if not.
        self._abandon_current()

    def _handle(self, item) -> None:
        kind = item[0]

        if kind == "step":
            self._require_open().dump(item[1])

        elif kind == "start":
            _, final_path, header = item
            if self._current is not None:
                raise RuntimeError("start_episode called while an episode is open.")
            tmp_path = final_path.with_name(final_path.name + TMP_SUFFIX)
            self._current = RecordStreamWriter(
                tmp_path, self.codec, self.compression_level
            )
            self._current_final_path = final_path
            self._current.dump(header)
            self._current.flush()
            self._last_flush = time.monotonic()

        elif kind == "end":
            _, footer, summary_row, keep = item
            self._finish_current(footer, summary_row, keep)

        else:
            raise ValueError(f"Unknown writer command {kind!r}")

    def _require_open(self) -> RecordStreamWriter:
        if self._current is None:
            raise RuntimeError("No episode is open for writing.")
        return self._current

    def _finish_current(
        self,
        footer: dict[str, Any],
        summary_row: dict[str, Any],
        keep: bool,
    ) -> None:
        stream = self._require_open()
        final_path = self._current_final_path
        tmp_path = stream.path

        stream.dump({"type": "footer", "metadata": footer})
        stream.close()
        self._current = None
        self._current_final_path = None

        if not keep:
            tmp_path.unlink(missing_ok=True)
            print(
                f"\nEpisode {summary_row['episode_index']} skipped: "
                f"{summary_row['num_gameplay_states']:,} gameplay states "
                f"(below the minimum)."
            )
            return

        os.replace(tmp_path, final_path)

        summary_row = dict(summary_row)
        summary_row["filename"] = final_path.name
        summary_row["file_bytes"] = final_path.stat().st_size

        # Only publish the CSV row after the final file exists.
        self.summary_rows.append(summary_row)
        write_summary_csv_atomic(self.summary_path, self.summary_rows)

        size_mb = summary_row["file_bytes"] / 1e6
        print(
            f"\nSaved episode {summary_row['episode_index']} "
            f"({summary_row['num_gameplay_states']:,} gameplay states, "
            f"{size_mb:.1f} MB):"
        )
        print(final_path.resolve())

    def _abandon_current(self) -> None:
        if self._current is not None:
            print(
                f"\nEpisode file left incomplete (recoverable): "
                f"{self._current.path.resolve()}"
            )
            self._current.abandon()
            self._current = None
            self._current_final_path = None


# --------------------------------------------------------------------------
# Episode bookkeeping (game-loop side; holds no states)
# --------------------------------------------------------------------------


@dataclass
class EpisodeContext:
    episode_index: int
    session_id: str
    start_wall: datetime
    start_mono: float
    last_action_mono: float
    stats: RunningEpisodeStats
    final_path: Path


def make_episode_filename(
    *,
    episode_index: int,
    session_id: str,
    god_mode: bool,
    codec: str,
) -> str:
    filename = f"episode_{episode_index:04d}_{session_id.split('-')[0]}"

    if god_mode:
        filename += "_GM"

    return filename + FILE_SUFFIX[codec]


def begin_episode(
    *,
    writer: EpisodeStreamWriter,
    session_dir: Path,
    initial_state,
    env_params,
    participant_id: str,
    recording_session_id: str,
    recording_session_started_utc: str,
    episode_index: int,
    rng_seed: int,
    god_mode: bool,
    fps: int,
    pixel_render_size: int,
    window_info: dict[str, Any] | None = None,
) -> EpisodeContext:
    start_wall = datetime.now(timezone.utc)
    start_mono = time.perf_counter()
    session_id = str(uuid.uuid4())

    metadata = {
        "format_version": FORMAT_VERSION,
        "participant_id": participant_id,
        "session_id": session_id,
        "recording_session_id": recording_session_id,
        "episode_index": episode_index,
        "rng_seed": int(rng_seed),
        "recording_session_started_utc": recording_session_started_utc,
        "recording_started_utc": start_wall.isoformat(),
        "craftax_version": version("craftax"),
        "jax_version": version("jax"),
        "jax_backend": jax.default_backend(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "god_mode": bool(god_mode),
        "env_params": jax.device_get(env_params),
        "fps": int(fps),
        "pixel_render_size": int(pixel_render_size),
        "window": window_info,
        "timestamp_unit": "seconds",
        "timestamp_reference": "episode_start_monotonic",
        "delta_time_definition": "time_since_previous_recorded_action",
        "recorder_version": RECORDER_VERSION,
        "packaged_executable": bool(getattr(sys, "frozen", False)),
        "environment_name": ENVIRONMENT_NAME,
        "auto_reset": True,
        "compression": writer.codec,
        "compression_level": writer.compression_level,
        "record_layout": (
            "Compressed stream of pickled records: one header "
            "(metadata, initial_state), one step record per action "
            "(holding the state after that action), one footer. "
            "See episode_io.py."
        ),
        "pressed_key_semantics": (
            "Physical pygame key name; null for recorder-generated "
            "sleep/rest NOOPs."
        ),
        "input_source_values": [
            "KEYPRESS",
            "NOOP",
            "NOOP_SLEEP",
            "NOOP_REST",
        ],
        "step_rng_semantics": (
            "PRNG key passed to env.step for this action. Replaying "
            "env.step(step_rng[t], state[t], action[t], env_params) from the "
            "initial state reproduces state[t+1] on the same craftax/JAX "
            "versions and backend."
        ),
    }

    final_path = session_dir / make_episode_filename(
        episode_index=episode_index,
        session_id=session_id,
        god_mode=god_mode,
        codec=writer.codec,
    )

    writer.start_episode(
        final_path,
        {
            "type": "header",
            "metadata": metadata,
            "initial_state": jax.device_get(initial_state),
        },
    )

    return EpisodeContext(
        episode_index=episode_index,
        session_id=session_id,
        start_wall=start_wall,
        start_mono=start_mono,
        last_action_mono=start_mono,
        stats=RunningEpisodeStats(initial_state),
        final_path=final_path,
    )


def finish_episode(
    *,
    episode: EpisodeContext,
    writer: EpisodeStreamWriter,
    recording_session_id: str,
    min_episode_states: int,
) -> None:
    finished_wall = datetime.now(timezone.utc)
    duration = float(max(0.0, time.perf_counter() - episode.start_mono))
    stats = episode.stats

    footer = {
        "recording_finished_utc": finished_wall.isoformat(),
        "duration_seconds": duration,
        **stats.footer_fields(),
    }

    summary_row = {
        "episode_index": episode.episode_index,
        "session_id": episode.session_id,
        "recording_session_id": recording_session_id,
        "filename": "",
        "num_gameplay_states": stats.num_gameplay_states,
        "num_stored_states": stats.num_states,
        "num_actions": stats.num_actions,
        "terminated": stats.terminated,
        "max_player_level": stats.max_player_level,
        "total_reward": stats.total_reward,
        "episode_started_utc": episode.start_wall.isoformat(),
        "episode_finished_utc": footer["recording_finished_utc"],
        "duration_seconds": duration,
        "file_bytes": "",
    }

    writer.end_episode(
        footer,
        summary_row,
        keep=stats.num_gameplay_states >= min_episode_states,
    )


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------


def main(args) -> None:
    if args.min_episode_states < 0:
        raise ValueError("--min_episode_states must be >= 0.")
    if args.queue_size < 1:
        raise ValueError("--queue_size must be >= 1.")
    if args.flush_seconds <= 0:
        raise ValueError("--flush_seconds must be > 0.")
    if args.window_scale is not None and not 0.1 <= args.window_scale <= 4.0:
        raise ValueError("--window_scale must be between 0.1 and 4.0.")

    APPLICATION_DIR.mkdir(parents=True, exist_ok=True)

    # Fail before the participant starts playing, not when the first save happens.
    require_codec(args.codec)
    compression_level = (
        DEFAULT_COMPRESSION_LEVEL[args.codec]
        if args.compression_level is None
        else args.compression_level
    )

    participant_id = prompt_for_participant_id()

    env = make_craftax_env_from_name(
        ENVIRONMENT_NAME,
        auto_reset=True,
    )
    env_params = env.default_params

    print("Controls")
    for key, action in KEY_MAPPING.items():
        print(f"{pygame.key.name(key)}: " f"{action.name.lower()}")

    if args.god_mode:
        env_params = env_params.replace(god_mode=True)

    seed = np.random.randint(2**31)
    rng = jax.random.PRNGKey(seed)
    rng, reset_rng = jax.random.split(rng)
    obs, env_state = env.reset(
        reset_rng,
        env_params,
    )

    pixel_render_size = 64 // BLOCK_PIXEL_SIZE_HUMAN

    renderer = CraftaxRenderer(
        env,
        env_params,
        pixel_render_size=pixel_render_size,
        window_scale=args.window_scale,
    )
    renderer.render(env_state)

    step_fn = jax.jit(env.step)

    recording_session_id = str(uuid.uuid4())
    recording_session_started = datetime.now(timezone.utc)
    recording_session_started_utc = recording_session_started.isoformat()

    timestamp_text = recording_session_started.strftime("%Y-%m-%d_%H%M%S")
    short_recording_id = recording_session_id.split("-")[0]

    session_folder_name = f"session_{timestamp_text}_" f"{short_recording_id}"

    if args.god_mode:
        session_folder_name += "_GM"

    session_dir = RECORDINGS_DIR / participant_id / session_folder_name

    writer = EpisodeStreamWriter(
        session_dir,
        codec=args.codec,
        compression_level=compression_level,
        queue_size=args.queue_size,
        flush_seconds=args.flush_seconds,
    )

    def new_episode(index: int, initial_state) -> EpisodeContext:
        return begin_episode(
            writer=writer,
            session_dir=session_dir,
            initial_state=initial_state,
            env_params=env_params,
            participant_id=participant_id,
            recording_session_id=recording_session_id,
            recording_session_started_utc=recording_session_started_utc,
            episode_index=index,
            rng_seed=int(seed),
            god_mode=bool(args.god_mode),
            fps=int(args.fps),
            pixel_render_size=int(pixel_render_size),
            window_info=renderer.window_info,
        )

    episode_index = 1
    episode = new_episode(episode_index, env_state)

    print()
    print(f"Recording session: {recording_session_id}")
    print(f"Output folder: {session_dir.resolve()}")
    print(f"Compression: {args.codec} (level {compression_level})")
    print(
        f"Window: {renderer.screen_size[0]}x{renderer.screen_size[1]} "
        f"(scale {renderer.window_scale:.2f})"
    )
    if sys.platform == "darwin":
        print("If keys do not respond, click once inside the game window.")
    print("Minimum episode length: " f"{args.min_episode_states} gameplay states")
    print()

    clock = pygame.time.Clock()
    failure: BaseException | None = None

    try:
        while not renderer.is_quit_requested():
            # Surface disk problems immediately instead of at episode end.
            writer.raise_if_failed()

            result = renderer.get_action_from_keypress(env_state)

            if result is not None:
                (
                    action,
                    pressed_key,
                    input_source,
                ) = result

                rng, step_rng = jax.random.split(rng)
                old_achievements = env_state.achievements

                current_action_mono = time.perf_counter()
                elapsed_since_episode_start = current_action_mono - episode.start_mono
                delta_since_previous_action = (
                    current_action_mono - episode.last_action_mono
                )
                episode.last_action_mono = current_action_mono

                (
                    obs,
                    env_state,
                    reward,
                    done,
                    info,
                ) = step_fn(
                    step_rng,
                    env_state,
                    action,
                    env_params,
                )

                new_achievements = env_state.achievements
                print_new_achievements(
                    old_achievements,
                    new_achievements,
                )

                reward_value = scalar_float(reward)
                done_value = scalar_bool(done)

                if reward_value > 0.8:
                    print(f"Reward: " f"{reward_value}\n")

                # One self-contained record per step. It is handed to the
                # writer thread and not kept here, so RAM does not grow.
                writer.add_step(
                    {
                        "type": "step",
                        "t": episode.stats.num_actions,
                        "action": int(action),
                        "action_name": Action(action).name,
                        "pressed_key": pressed_key,
                        "input_source": input_source,
                        "reward": reward_value,
                        "done": done_value,
                        "timestamp": elapsed_since_episode_start,
                        "delta_time": delta_since_previous_action,
                        "step_rng": np.asarray(step_rng),
                        "state": jax.device_get(env_state),
                    }
                )
                episode.stats.add_step(reward_value, done_value, env_state)

                renderer.render(env_state)

                if done_value:
                    finish_episode(
                        episode=episode,
                        writer=writer,
                        recording_session_id=recording_session_id,
                        min_episode_states=args.min_episode_states,
                    )

                    # auto_reset=True means env_state is already the reset
                    # state for the next episode. It is both:
                    #
                    # 1. the stored state[t+1] of the terminal transition
                    #    above, and
                    # 2. the initial state of the next episode.
                    episode_index += 1
                    episode = new_episode(episode_index, env_state)

            renderer.update()
            clock.tick(args.fps)

    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Finishing safe shutdown...")

    except BaseException as exc:
        failure = exc

    finally:
        # Close the game window immediately. Saving continues in the console.
        pygame.quit()

    if isinstance(failure, RecorderWriteError):
        print()
        print(f"RECORDING STOPPED: {failure}")
        print(
            "Data written before the failure is in the .tmp file listed above; "
            "recover it with: python episode_io.py --recover <file>.tmp"
        )
        try:
            writer.close()
        except RecorderWriteError:
            pass
        input("Press Enter to exit...")
        raise SystemExit(1)

    # Window closed, Ctrl+C, or an unexpected error in the game loop: the
    # current episode is already on disk, so give it a footer either way.
    if failure is not None:
        print(f"\nUnexpected error: {failure!r}. Saving the current episode...")

    finish_episode(
        episode=episode,
        writer=writer,
        recording_session_id=recording_session_id,
        min_episode_states=args.min_episode_states,
    )

    print()
    print("Finishing the last writes. Do not close this console yet...")

    writer.close()

    print()
    print("All saves completed safely.")
    print("Episode summary:")
    print((session_dir / EPISODE_SUMMARY_FILENAME).resolve())
    print()

    if failure is not None:
        raise failure

    input("Press Enter to exit...")


def entry_point() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--god_mode",
        action="store_true",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
    )
    parser.add_argument(
        "--min_episode_states",
        type=int,
        default=DEFAULT_MIN_EPISODE_STATES,
        help=(
            "Do not save episodes with fewer "
            "than this many gameplay states. "
            f"Default: {DEFAULT_MIN_EPISODE_STATES}."
        ),
    )
    parser.add_argument(
        "--codec",
        choices=CODECS,
        default="zstd",
        help="Compression for episode files. Default: zstd.",
    )
    parser.add_argument(
        "--compression_level",
        type=int,
        default=None,
        help=(
            "Compression level. Default: "
            + ", ".join(f"{c} {lvl}" for c, lvl in DEFAULT_COMPRESSION_LEVEL.items())
            + "."
        ),
    )
    parser.add_argument(
        "--queue_size",
        type=int,
        default=DEFAULT_QUEUE_SIZE,
        help=(
            "Maximum number of steps waiting to be written (~0.3 MB each). "
            f"Default: {DEFAULT_QUEUE_SIZE}."
        ),
    )
    parser.add_argument(
        "--window_scale",
        type=float,
        default=None,
        help=(
            "Game window scale (1.0 = 704x832). Default: the largest scale "
            "up to 1.0 that fits the screen."
        ),
    )
    parser.add_argument(
        "--flush_seconds",
        type=float,
        default=DEFAULT_FLUSH_SECONDS,
        help=(
            "How often buffered data is forced to disk; bounds what a hard "
            f"crash can lose. Default: {DEFAULT_FLUSH_SECONDS}."
        ),
    )

    args, rest_args = parser.parse_known_args(sys.argv[1:])

    if rest_args:
        raise ValueError(f"Unknown args {rest_args}")

    if args.debug:
        with jax.disable_jit():
            main(args)
    else:
        main(args)


if __name__ == "__main__":
    entry_point()
