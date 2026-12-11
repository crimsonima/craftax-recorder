import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from craftax.craftax.constants import Action

OBSERVATIONS_FILENAME = "observations.npy"
TRANSITIONS_FILENAME = "transitions.npz"
SESSION_SUMMARY_FILENAME = "session.json"
VALIDATION_FILENAME = "validation.jsonl"

NORMAL_PLAY_DELAY_MS = 200  # 5 steps per second
FAST_PLAY_DELAY_MS = 40  # 25 steps per second

# Real-time playback waits as long as the participant did, but shortens
# longer pauses to this, the same threshold the importer uses for active time.
REAL_TIME_MAX_GAP_SECONDS = 5.0
DEFAULT_ACTIVE_TIME_THRESHOLD_SECONDS = 5.0

DISPLAY_SCALE = 4
INFO_PANEL_LINES = 16

# Codes the importer writes to transitions["input_source"]. Sessions processed
# by importer 2.0+ also store this mapping in session.json, which takes
# precedence; this default is only a fallback.
DEFAULT_INPUT_SOURCE_CODES = {
    "KEYPRESS": 0,
    "NOOP": 1,
    "NOOP_SLEEP": 2,
    "NOOP_REST": 3,
}

INPUT_SOURCE_DESCRIPTIONS = {
    "KEYPRESS": "key press",
    "NOOP": "Q pressed",
    "NOOP_SLEEP": "auto, sleeping",
    "NOOP_REST": "auto, resting",
}

RECORDER_GENERATED_INPUT_SOURCES = {"NOOP_SLEEP", "NOOP_REST"}

# Timeline strip under the seek bar. Each pixel column covers one or more
# transitions and shows the highest-priority category among them; the list
# is in increasing priority.
TIMELINE_HEIGHT = 12
TIMELINE_CATEGORIES = [
    ("none", "#e4e4e4", None),
    ("auto_noop", "#9ecae1", "auto NOOP"),
    ("ineffective", "#f4a3a3", "ineffective"),
    ("reward", "#e0b000", "reward"),
    ("episode_end", "#7b3fa0", "episode end"),
    ("invalid", "#c00000", "invalid"),
]
TIMELINE_CODE = {name: code for code, (name, _, _) in enumerate(TIMELINE_CATEGORIES)}
TIMELINE_PALETTE = np.array(
    [[int(color[i : i + 2], 16) for i in (1, 3, 5)] for _, color, _ in TIMELINE_CATEGORIES],
    dtype=np.uint8,
)
TIMELINE_MARKER_COLOR = "#000000"

# Helper scripts run as separate processes, found next to this viewer or next
# to the processed_data folder (where import_sessions.py normally lives).
IMPORTER_SCRIPT = "import_sessions.py"
VIDEO_SCRIPT = "render_session_video.py"
JOB_POLL_MS = 200

# Video export: (crf, x264 preset) per quality choice. Lower crf = better.
VIDEO_QUALITY_OPTIONS = {
    "Standard (fast encode)": (18, "veryfast"),
    "High (slower encode)": (14, "medium"),
    "Small file": (24, "medium"),
}
DEFAULT_EXPORT_SETTINGS = {
    "view": "agent",
    "scale": {"agent": 8, "human": 1},
    "steps_per_second": 4.0,
    "fast_forward": False,
    "speedup": 4,
    "end_hold_seconds": 1.0,
    "color_effect": False,
    "show_key": False,
    "show_step": False,
    "quality": "Standard (fast encode)",
}
# Frame sizes before scaling: game area plus one caption row.
VIDEO_BASE_SIZE = {"agent": (110, 140), "human": (704, 896)}
JOB_PROGRESS_PATTERN = re.compile(r"\((\d+(?:\.\d+)?)%\)")


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def format_duration(seconds) -> str:
    """1:02:03.4 for an hour or more, otherwise 2:03.4."""
    if seconds is None:
        return "n/a"
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours >= 1:
        return f"{int(hours)}:{int(minutes):02d}:{secs:04.1f}"
    return f"{int(minutes)}:{secs:04.1f}"


def format_value(value):
    """Compact text for validation details; booleans pass through for coloring."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return "[" + ", ".join(str(format_value(item)) for item in value) + "]"
    return value


def text_insert_line(
    text_widget: tk.Text,
    label: str,
    value,
    bool_colors: bool = True,
    value_tag: str | None = None,
) -> None:
    text_widget.insert("end", f"{label:<22}: ")

    if bool_colors and value is True:
        text_widget.insert("end", "True", "bool_true")
    elif bool_colors and value is False:
        text_widget.insert("end", "False", "bool_false")
    elif value_tag:
        text_widget.insert("end", str(value), value_tag)
    else:
        text_widget.insert("end", str(value))

    text_widget.insert("end", "\n")


class ExportVideoDialog:
    """
    Modal window for choosing video export settings. After it closes,
    `result` is None (cancelled) or (settings dict, output Path).
    """

    def __init__(self, parent: tk.Tk, settings: dict, context: dict):
        self.context = context
        self.result = None
        self.scale_by_view = dict(settings["scale"])

        window = tk.Toplevel(parent)
        self.window = window
        window.title("Export video")
        window.transient(parent)
        window.resizable(False, False)

        body = ttk.Frame(window, padding=12)
        body.pack(fill="both", expand=True)
        pad = {"padx": 6, "pady": 3}

        # View -----------------------------------------------------------
        view_frame = ttk.LabelFrame(body, text="View", padding=8)
        view_frame.grid(row=0, column=0, sticky="ew", **pad)

        human_ok = context["has_source"]
        self.view_var = tk.StringVar(
            value=settings["view"] if (settings["view"] != "human" or human_ok) else "agent"
        )
        ttk.Radiobutton(
            view_frame,
            text="Agent view: 110x130 observations scaled up (fast)",
            variable=self.view_var,
            value="agent",
            command=self.on_view_changed,
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(
            view_frame,
            text="Human view: 704x832, what the player saw (slower)",
            variable=self.view_var,
            value="human",
            command=self.on_view_changed,
            state="normal" if human_ok else "disabled",
        ).grid(row=1, column=0, columnspan=3, sticky="w")
        if not human_ok:
            ttk.Label(
                view_frame,
                text="   (needs the stored recording in the session folder)",
                foreground="#808080",
            ).grid(row=2, column=0, columnspan=3, sticky="w")

        ttk.Label(view_frame, text="Pixel scale:").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.scale_var = tk.StringVar(value=str(self.scale_by_view[self.view_var.get()]))
        ttk.Spinbox(view_frame, from_=1, to=16, width=5, textvariable=self.scale_var).grid(
            row=3, column=1, sticky="w", pady=(6, 0)
        )

        # Timing ---------------------------------------------------------
        timing = ttk.LabelFrame(body, text="Timing", padding=8)
        timing.grid(row=1, column=0, sticky="ew", **pad)

        ttk.Label(timing, text="Steps per second:").grid(row=0, column=0, sticky="w")
        self.sps_var = tk.StringVar(value=f"{settings['steps_per_second']:g}")
        ttk.Spinbox(
            timing, from_=0.5, to=60, increment=0.5, width=6, textvariable=self.sps_var
        ).grid(row=0, column=1, sticky="w")

        self.fast_forward_var = tk.BooleanVar(value=settings["fast_forward"])
        ttk.Checkbutton(
            timing,
            text="Fast-forward sleeping/resting (auto NOOPs) by",
            variable=self.fast_forward_var,
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.speedup_var = tk.StringVar(value=str(settings["speedup"]))
        speedup_row = ttk.Frame(timing)
        speedup_row.grid(row=1, column=1, sticky="w", pady=(4, 0))
        ttk.Spinbox(speedup_row, from_=2, to=32, width=4, textvariable=self.speedup_var).pack(side="left")
        ttk.Label(speedup_row, text="x").pack(side="left", padx=(2, 0))

        ttk.Label(timing, text="Hold last frame (s):").grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.hold_var = tk.StringVar(value=f"{settings['end_hold_seconds']:g}")
        ttk.Spinbox(
            timing, from_=0, to=10, increment=0.5, width=6, textvariable=self.hold_var
        ).grid(row=2, column=1, sticky="w", pady=(4, 0))

        # Range ----------------------------------------------------------
        range_frame = ttk.LabelFrame(body, text="Range (transition indices)", padding=8)
        range_frame.grid(row=2, column=0, sticky="ew", **pad)

        n = context["num_transitions"]
        ttk.Label(range_frame, text="From:").grid(row=0, column=0, sticky="w")
        self.start_var = tk.StringVar(value="0")
        ttk.Entry(range_frame, width=8, textvariable=self.start_var).grid(row=0, column=1, sticky="w")
        ttk.Label(range_frame, text="to (not incl.):").grid(row=0, column=2, sticky="w", padx=(10, 0))
        self.end_var = tk.StringVar(value=str(n))
        ttk.Entry(range_frame, width=8, textvariable=self.end_var).grid(row=0, column=3, sticky="w")

        buttons = ttk.Frame(range_frame)
        buttons.grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Button(buttons, text="Whole session", command=self.set_whole_range).pack(side="left")
        ttk.Button(buttons, text="From current step", command=self.set_from_current).pack(
            side="left", padx=(6, 0)
        )

        # Caption --------------------------------------------------------
        caption = ttk.LabelFrame(body, text="Caption", padding=8)
        caption.grid(row=3, column=0, sticky="ew", **pad)

        validation_ok = context["has_validation"]
        self.color_var = tk.BooleanVar(value=settings["color_effect"] and validation_ok)
        ttk.Checkbutton(
            caption,
            text="Ineffective actions in red, effective in white",
            variable=self.color_var,
            state="normal" if validation_ok else "disabled",
        ).grid(row=0, column=0, sticky="w")
        if not validation_ok:
            ttk.Label(
                caption, text="   (no validation results in this session)", foreground="#808080"
            ).grid(row=1, column=0, sticky="w")
        self.key_var = tk.BooleanVar(value=settings["show_key"])
        ttk.Checkbutton(caption, text="Show the key pressed, e.g. DO  [SPACE]", variable=self.key_var).grid(
            row=2, column=0, sticky="w"
        )
        self.step_var = tk.BooleanVar(value=settings["show_step"])
        ttk.Checkbutton(caption, text="Show the step number", variable=self.step_var).grid(
            row=3, column=0, sticky="w"
        )

        # Quality and output --------------------------------------------
        output_frame = ttk.LabelFrame(body, text="Output", padding=8)
        output_frame.grid(row=4, column=0, sticky="ew", **pad)

        ttk.Label(output_frame, text="Quality:").grid(row=0, column=0, sticky="w")
        self.quality_var = tk.StringVar(value=settings["quality"])
        ttk.Combobox(
            output_frame,
            textvariable=self.quality_var,
            values=list(VIDEO_QUALITY_OPTIONS),
            state="readonly",
            width=24,
        ).grid(row=0, column=1, columnspan=2, sticky="w")

        ttk.Label(output_frame, text="File:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.output_var = tk.StringVar(value=str(context["default_output"]))
        ttk.Entry(output_frame, width=46, textvariable=self.output_var).grid(
            row=1, column=1, sticky="ew", pady=(4, 0)
        )
        ttk.Button(output_frame, text="Browse...", command=self.browse).grid(
            row=1, column=2, sticky="w", padx=(6, 0), pady=(4, 0)
        )

        # Summary and buttons ------------------------------------------
        self.summary_var = tk.StringVar()
        ttk.Label(body, textvariable=self.summary_var, foreground="#1f4e8c").grid(
            row=5, column=0, sticky="w", padx=6, pady=(8, 4)
        )

        actions = ttk.Frame(body)
        actions.grid(row=6, column=0, sticky="e", padx=6, pady=(4, 0))
        ttk.Button(actions, text="Cancel", command=self.cancel).pack(side="right")
        ttk.Button(actions, text="Export", command=self.export).pack(side="right", padx=(0, 6))

        for variable in (
            self.view_var, self.scale_var, self.sps_var, self.fast_forward_var,
            self.speedup_var, self.hold_var, self.start_var, self.end_var,
        ):
            variable.trace_add("write", lambda *args: self.update_summary())
        self.update_summary()

        window.bind("<Return>", lambda event: self.export())
        window.bind("<Escape>", lambda event: self.cancel())
        window.protocol("WM_DELETE_WINDOW", self.cancel)

    def show(self):
        """Run modally and return the result."""
        self.window.grab_set()
        self.window.focus_set()
        self.window.wait_window()
        return self.result

    # ---- helpers -----------------------------------------------------

    def on_view_changed(self) -> None:
        self.scale_var.set(str(self.scale_by_view.get(self.view_var.get(), 1)))

    def set_whole_range(self) -> None:
        self.start_var.set("0")
        self.end_var.set(str(self.context["num_transitions"]))

    def set_from_current(self) -> None:
        position = min(self.context["current_position"], self.context["num_transitions"] - 1)
        self.start_var.set(str(position))
        self.end_var.set(str(self.context["num_transitions"]))

    def browse(self) -> None:
        current = Path(self.output_var.get() or self.context["default_output"])
        path = filedialog.asksaveasfilename(
            parent=self.window,
            title="Save video as",
            defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4")],
            initialdir=str(current.parent),
            initialfile=current.name,
        )
        if path:
            self.output_var.set(path)

    def read_settings(self) -> tuple[dict, Path]:
        """Parse and check every field; raises ValueError with a readable message."""
        n = self.context["num_transitions"]

        def number(variable, name, cast, minimum):
            try:
                value = cast(str(variable.get()).strip())
            except ValueError:
                raise ValueError(f"{name} must be a number.") from None
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}.")
            return value

        view = self.view_var.get()
        scale = number(self.scale_var, "Pixel scale", int, 1)
        sps = number(self.sps_var, "Steps per second", float, 0.1)
        speedup = number(self.speedup_var, "Fast-forward factor", int, 2)
        hold = number(self.hold_var, "Hold last frame", float, 0)
        start = number(self.start_var, "From", int, 0)
        end = number(self.end_var, "To", int, 1)
        if end > n:
            raise ValueError(f"To must be at most {n}.")
        if start >= end:
            raise ValueError("From must be smaller than To.")

        output_text = self.output_var.get().strip()
        if not output_text:
            raise ValueError("Choose an output file.")
        output = Path(output_text).expanduser()
        if output.suffix.lower() != ".mp4":
            output = output.with_name(output.name + ".mp4")

        scales = dict(self.scale_by_view)
        scales[view] = scale
        settings = {
            "view": view,
            "scale": scales,
            "steps_per_second": sps,
            "fast_forward": bool(self.fast_forward_var.get()),
            "speedup": speedup,
            "end_hold_seconds": hold,
            "color_effect": bool(self.color_var.get()),
            "show_key": bool(self.key_var.get()),
            "show_step": bool(self.step_var.get()),
            "quality": self.quality_var.get(),
            "start": start,
            "end": end,
        }
        return settings, output

    def update_summary(self) -> None:
        try:
            settings, _ = self.read_settings()
        except ValueError as exc:
            self.summary_var.set(str(exc))
            return

        start, end = settings["start"], settings["end"]
        auto = int(np.count_nonzero(self.context["auto_noop"][start:end]))
        steps = end - start
        if settings["fast_forward"]:
            step_seconds = (steps - auto + auto / settings["speedup"]) / settings["steps_per_second"]
        else:
            step_seconds = steps / settings["steps_per_second"]
        seconds = step_seconds + settings["end_hold_seconds"]

        view = settings["view"]
        scale = settings["scale"][view]
        width, height = (value * scale for value in VIDEO_BASE_SIZE[view])
        self.summary_var.set(
            f"{steps:,} steps -> {width}x{height}, {format_duration(seconds)} long"
        )

    def export(self) -> None:
        try:
            settings, output = self.read_settings()
        except ValueError as exc:
            messagebox.showerror("Export video", str(exc), parent=self.window)
            return

        if output.exists() and not messagebox.askyesno(
            "Export video", f"{output.name} exists. Replace it?", parent=self.window
        ):
            return

        self.result = (settings, output)
        self.window.destroy()

    def cancel(self) -> None:
        self.result = None
        self.window.destroy()


class CraftaxViewer:
    def __init__(self, root: tk.Tk):
        self.root = root

        self.session_dir: Path | None = None
        self.processed_data_root: Path | None = None

        # Every processed folder under processed_data_root, sorted, with its
        # session.json content: [{"folder": Path, "summary": dict}, ...]
        self.session_entries: list[dict] = []
        self.session_folders: list[Path] = []
        self.session_folder_index: int | None = None

        self.session_summary: dict = {}
        self.observations: np.ndarray | None = None
        self.transitions: dict[str, np.ndarray] | None = None
        self.validation: dict = {}

        # input_source code -> name for the loaded session.
        self.input_source_names: dict[int, str] = {}

        # cumulative_player_time[t] = active play time until action t.
        self.cumulative_player_time: np.ndarray | None = None
        # Active play time of earlier episodes of the same recording session.
        self.session_time_offset: float | None = None
        self.num_earlier_episodes = 0

        self.timeline_codes: np.ndarray | None = None
        self.timeline_img = None

        self.num_observations = 0
        self.num_transitions = 0

        # Position on the slider: 0..num_transitions. Position t < n shows
        # state t and transition t; position n shows the final state.
        self.current_transition_idx = 0

        self.playing = False
        self.fast_play = False
        self.updating_slider = False
        # The one pending playback step, so playback never runs twice.
        self.play_after_id: str | None = None

        self.tk_img = None
        self.canvas_image_id = None

        self.browser_window: tk.Toplevel | None = None
        self.browser_tree: ttk.Treeview | None = None
        self.browser_leaf_folders: dict[str, Path] = {}

        # One background job at a time (revalidation or video export).
        self.job_process: subprocess.Popen | None = None
        self.job_description = ""
        self.job_queue: queue.Queue = queue.Queue()
        self.job_output: deque[str] = deque(maxlen=40)
        self.job_on_success = None
        self.last_video_dir: Path | None = None
        self.export_settings = json.loads(json.dumps(DEFAULT_EXPORT_SETTINGS))
        self.export_dialog: ExportVideoDialog | None = None

        self.build_ui()
        self.bind_shortcuts()
        self.show_empty_state()

    # ============================================================
    # Searches
    # ============================================================

    def jump_to_next_action_press(self) -> None:
        if self.num_transitions == 0 or self.transitions is None:
            return

        action_name = self.get_requested_validation_action()

        if action_name is None:
            return

        target = Action[action_name].value
        actions = self.transitions["action"]

        for transition_idx in range(self.current_transition_idx + 1, self.num_transitions):
            if int(actions[transition_idx]) == target:
                self.pause()
                self.jump_to_position(transition_idx)
                return

        messagebox.showinfo(
            "Next action press",
            f"No later press was found for action {action_name}.",
        )

    def get_requested_validation_action(self) -> str | None:
        value = self.validation_action_entry.get().strip().upper()

        if not value:
            messagebox.showinfo(
                "Action",
                "Enter an action name, such as DO, UP, DOWN, LEFT, or RIGHT.",
            )
            return None

        try:
            Action[value]
        except KeyError:
            valid_names = ", ".join(action.name for action in Action)

            messagebox.showerror(
                "Validation action",
                f"Unknown action name: {value}\n\nValid names include:\n{valid_names}",
            )
            return None

        return value

    def jump_to_next_effective_action(self) -> None:
        self.jump_to_next_effectiveness_match(wanted_effective=True)

    def jump_to_next_ineffective_action(self) -> None:
        self.jump_to_next_effectiveness_match(wanted_effective=False)

    def jump_to_next_effectiveness_match(self, wanted_effective: bool) -> None:
        if self.num_transitions == 0:
            return

        action_name = self.get_requested_validation_action()

        if action_name is None:
            return

        for transition_idx in range(self.current_transition_idx + 1, self.num_transitions):
            row = self.validation.get(transition_idx)

            if row is None:
                continue

            row_action_name = str(row.get("action_name", "")).upper()

            if row_action_name == action_name and row.get("effective") is wanted_effective:
                self.pause()
                self.jump_to_position(transition_idx)
                return

        effectiveness_text = "effective" if wanted_effective else "ineffective"

        messagebox.showinfo(
            f"Next {effectiveness_text} action",
            f"No later {effectiveness_text} validation result "
            f"was found for action {action_name}.",
        )

    # ============================================================
    # UI
    # ============================================================

    def build_ui(self) -> None:
        self.root.title("Craftax Session Viewer")

        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        top_controls = ttk.Frame(main)
        top_controls.pack(fill="x", pady=(0, 10))

        ttk.Button(
            top_controls,
            text="Open Session Folder",
            command=self.open_session_folder,
        ).pack(side="left", padx=(0, 10))

        ttk.Button(
            top_controls,
            text="Browse sessions (b)",
            command=self.open_session_browser,
        ).pack(side="left", padx=(0, 10))

        ttk.Button(
            top_controls,
            text="Prev session",
            command=self.prev_session,
        ).pack(side="left", padx=(0, 5))

        ttk.Button(
            top_controls,
            text="Next session",
            command=self.next_session,
        ).pack(side="left", padx=(0, 10))

        self.revalidate_button = ttk.Button(
            top_controls,
            text="Revalidate actions",
            command=self.revalidate_actions,
        )
        self.revalidate_button.pack(side="left", padx=(0, 5))

        self.export_video_button = ttk.Button(
            top_controls,
            text="Export video",
            command=self.export_video,
        )
        self.export_video_button.pack(side="left", padx=(0, 10))

        self.job_status_var = tk.StringVar(value="")
        ttk.Label(top_controls, textvariable=self.job_status_var).pack(side="right")

        self.session_label_var = tk.StringVar(value="No session folder selected")

        ttk.Label(top_controls, textvariable=self.session_label_var).pack(side="left")

        self.image_canvas = tk.Canvas(
            main,
            width=440,
            height=520,
            highlightthickness=0,
            background="black",
        )
        self.image_canvas.pack()
        # Clicking the game image takes keyboard focus away from text boxes,
        # so the shortcuts work again.
        self.image_canvas.bind("<Button-1>", lambda event: self.root.focus_set())

        seek_frame = ttk.Frame(main)
        seek_frame.pack(fill="x", pady=(8, 0))
        seek_frame.columnconfigure(0, weight=1)

        self.seek_scale = ttk.Scale(
            seek_frame,
            from_=0,
            to=0,
            orient="horizontal",
            command=self.on_seek_slider,
        )
        self.seek_scale.grid(row=0, column=0, sticky="ew")

        self.seek_label_var = tk.StringVar(value="0 / 0")

        ttk.Label(
            seek_frame,
            textvariable=self.seek_label_var,
            width=30,
        ).grid(row=0, column=1, padx=(10, 0))

        self.timeline_canvas = tk.Canvas(
            seek_frame,
            height=TIMELINE_HEIGHT,
            highlightthickness=0,
            background=TIMELINE_CATEGORIES[0][1],
            cursor="hand2",
        )
        self.timeline_canvas.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self.timeline_canvas.bind("<Configure>", lambda event: self.redraw_timeline())
        self.timeline_canvas.bind("<Button-1>", self.on_timeline_click)
        self.timeline_canvas.bind("<B1-Motion>", self.on_timeline_click)

        info_frame = ttk.Frame(main)
        info_frame.pack(anchor="w", pady=(10, 10), fill="x")

        self.info_transition = tk.Text(
            info_frame,
            width=56,
            height=INFO_PANEL_LINES,
            font=("Consolas", 11),
            wrap="none",
        )

        self.info_session = tk.Text(
            info_frame,
            width=64,
            height=INFO_PANEL_LINES,
            font=("Consolas", 10),
            wrap="none",
        )

        self.info_validation = tk.Text(
            info_frame,
            width=56,
            height=INFO_PANEL_LINES,
            font=("Consolas", 11),
            wrap="none",
        )

        self.info_transition.pack(side="left", anchor="n", padx=(0, 10))
        self.info_validation.pack(side="left", anchor="n", padx=(0, 10))
        self.info_session.pack(side="left", anchor="n")

        for widget in [
            self.info_transition,
            self.info_validation,
            self.info_session,
        ]:
            widget.tag_config("bool_true", foreground="#0a8f08")
            widget.tag_config("bool_false", foreground="#c00000")
            widget.tag_config("auto_input", foreground="#c06000")
            widget.tag_config("muted", foreground="#707070")
            widget.config(state="disabled")

        controls = ttk.Frame(main)
        controls.pack(fill="x")

        ttk.Button(controls, text="Prev step", command=self.prev_step).pack(side="left", padx=5)
        ttk.Button(controls, text="Play", command=self.play).pack(side="left", padx=5)
        ttk.Button(controls, text="Pause", command=self.pause).pack(side="left", padx=5)
        ttk.Button(controls, text="Next step", command=self.next_step).pack(side="left", padx=5)
        ttk.Button(controls, text="Fast play (f)", command=self.toggle_fast_play).pack(
            side="left", padx=5
        )

        self.real_time_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            controls,
            text="Real-time pace",
            variable=self.real_time_var,
            command=self.update_playback_label,
        ).pack(side="left", padx=5)

        ttk.Button(
            controls,
            text="Reload validation (r)",
            command=self.reload_validation,
        ).pack(side="left", padx=5)

        ttk.Label(controls, text="Jump to transition:").pack(side="left", padx=(20, 5))

        self.jump_entry = ttk.Entry(controls, width=10)
        self.jump_entry.pack(side="left")
        self.jump_entry.bind("<Return>", lambda event: self.jump_to_transition())
        self.jump_entry.bind("<Escape>", lambda event: self.root.focus_set())

        ttk.Button(controls, text="Go", command=self.jump_to_transition).pack(side="left", padx=5)

        ttk.Label(controls, text="Validation action:").pack(side="left", padx=(20, 5))

        self.validation_action_entry = ttk.Entry(controls, width=10)
        self.validation_action_entry.pack(side="left")
        self.validation_action_entry.bind(
            "<Return>", lambda event: self.jump_to_next_action_press()
        )
        self.validation_action_entry.bind("<Escape>", lambda event: self.root.focus_set())

        ttk.Button(controls, text="Next press", command=self.jump_to_next_action_press).pack(
            side="left", padx=5
        )
        ttk.Button(
            controls,
            text="Next effective",
            command=self.jump_to_next_effective_action,
        ).pack(side="left", padx=5)
        ttk.Button(
            controls,
            text="Next ineffective",
            command=self.jump_to_next_ineffective_action,
        ).pack(side="left", padx=5)

        self.playback_label_var = tk.StringVar(value="Paused")

        ttk.Label(controls, textvariable=self.playback_label_var).pack(side="left", padx=(20, 0))

        footer = ttk.Frame(main)
        footer.pack(fill="x", pady=(6, 0))

        hint = (
            "Shortcuts: Left/Right = one step, Space = play/pause, f = fast play, "
            "r = reload validation, b = browse (inactive while typing in a box; Esc leaves it)"
        )
        ttk.Label(footer, text=hint).pack(side="left")

        legend = ttk.Frame(footer)
        legend.pack(side="right")
        ttk.Label(legend, text="Timeline:").pack(side="left", padx=(0, 4))
        for _, color, label in TIMELINE_CATEGORIES:
            if label is None:
                continue
            tk.Label(legend, background=color, width=2).pack(side="left", padx=(6, 2))
            ttk.Label(legend, text=label).pack(side="left")

    def bind_shortcuts(self) -> None:
        def shortcut(handler):
            def on_key(event):
                # While typing in a text box, keys belong to the box.
                if isinstance(event.widget, tk.Entry):
                    return None
                handler()
                return "break"

            return on_key

        self.root.bind("<Left>", shortcut(self.prev_step))
        self.root.bind("<Right>", shortcut(self.next_step))
        self.root.bind("<space>", shortcut(self.toggle_play_pause))
        self.root.bind("f", shortcut(self.toggle_fast_play))
        self.root.bind("r", shortcut(self.reload_validation))
        self.root.bind("b", shortcut(self.open_session_browser))

    # ============================================================
    # Loading and session discovery
    # ============================================================

    def load_validation(self):
        self.validation = {}

        if self.session_dir is None:
            return

        path = self.session_dir / VALIDATION_FILENAME

        if not path.exists():
            return

        with open(path, "r", encoding="utf8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                item = json.loads(line)

                self.validation[item["transition_idx"]] = item

    def reload_validation(self):
        self.load_validation()
        self.rebuild_timeline()

        if self.num_transitions:
            self.show_current_transition()

    def open_session_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select processed Craftax session folder")

        if not folder:
            return

        self.load_session_from_folder(Path(folder))

    def load_session_from_folder(self, folder: Path) -> None:
        try:
            self.load_session(folder)
            self.show_current_transition()
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))
            self.release_session_data()
            self.show_empty_state()

        self.update_browser_selection()

    def load_session(self, folder: Path) -> None:
        folder = folder.resolve()

        observations_path = folder / OBSERVATIONS_FILENAME
        transitions_path = folder / TRANSITIONS_FILENAME
        session_json_path = folder / SESSION_SUMMARY_FILENAME

        missing = [
            path.name
            for path in [observations_path, transitions_path, session_json_path]
            if not path.exists()
        ]

        if missing:
            raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

        self.pause()
        self.release_session_data()

        self.session_summary = read_json(session_json_path)

        observations = np.load(observations_path, mmap_mode="r", allow_pickle=False)

        # Read every transition array once. Indexing an NpzFile directly
        # re-reads the whole array from the archive on every access.
        with np.load(transitions_path, allow_pickle=False) as npz:
            transitions = {name: npz[name] for name in npz.files}

        num_observations = len(observations)
        num_transitions = len(transitions["action"])

        if num_observations != num_transitions + 1:
            raise ValueError(
                "Invalid observations/transitions lengths: "
                f"{num_observations} observations and "
                f"{num_transitions} transitions."
            )

        if num_transitions == 0:
            raise ValueError("This session contains no transitions.")

        self.observations = observations
        self.transitions = transitions
        self.num_observations = num_observations
        self.num_transitions = num_transitions

        codes = (
            self.session_summary.get("transitions", {}).get("input_source_codes")
            or DEFAULT_INPUT_SOURCE_CODES
        )
        self.input_source_names = {int(code): name for name, code in codes.items()}

        self.cumulative_player_time = self.compute_cumulative_player_time()

        self.session_dir = folder
        self.current_transition_idx = 0

        # Validation belongs to this session; never keep the previous one's.
        self.load_validation()

        self.refresh_global_session_list(folder)
        self.compute_session_time_offset()
        self.rebuild_timeline()

        # Positions run to num_transitions so the final state can be shown.
        self.seek_scale.configure(to=max(0, self.num_transitions))

        participant_id = self.session_summary.get("participant_id", folder.parent.name)
        session_id = self.session_summary.get("session_id", folder.name)
        recording_session_id = self.session_summary.get("recording_session_id")
        episode_index = self.session_summary.get("episode_index")

        if recording_session_id and recording_session_id != session_id and episode_index:
            label = (
                f"{participant_id} / session {str(recording_session_id)[:8]} / "
                f"episode {episode_index}"
            )
        else:
            label = f"{participant_id} / {session_id}"

        self.root.title(f"Craftax Viewer — {label}")
        self.session_label_var.set(label)

    def compute_cumulative_player_time(self) -> np.ndarray:
        """
        Active play time until each action, using the importer's rule: each
        gap counts up to the active-time threshold, and the startup gap is
        left out when the importer left it out.
        """
        timing = self.session_summary.get("timing", {})
        threshold = timing.get("active_time_threshold_seconds") or DEFAULT_ACTIVE_TIME_THRESHOLD_SECONDS
        exclude_first = timing.get("active_time_excludes_first_delta", True)

        counted = np.minimum(
            np.asarray(self.transitions["delta_time"], dtype=np.float64),
            float(threshold),
        )
        if exclude_first and len(counted):
            counted[0] = 0.0

        return np.cumsum(counted)

    def compute_session_time_offset(self) -> None:
        """Active time of the earlier episodes of this recording session."""
        self.session_time_offset = None
        self.num_earlier_episodes = 0

        summary = self.session_summary
        recording_session_id = summary.get("recording_session_id")
        episode_index = summary.get("episode_index")

        if (
            not recording_session_id
            or recording_session_id == summary.get("session_id")
            or episode_index is None
            or self.session_dir is None
        ):
            return

        participant = self.session_dir.parent.name
        offset = 0.0
        earlier = 0

        for entry in self.session_entries:
            other = entry["summary"]
            other_index = other.get("episode_index")
            if (
                entry["folder"].parent.name == participant
                and other.get("recording_session_id") == recording_session_id
                and other_index is not None
                and int(other_index) < int(episode_index)
            ):
                offset += float(other.get("timing", {}).get("active_time_capped_seconds") or 0.0)
                earlier += 1

        self.session_time_offset = offset
        self.num_earlier_episodes = earlier

    def scan_sessions(self, processed_root: Path) -> None:
        """
        Expected structure:

        processed_data/
            participant_id/
                session_id/
                    observations.npy
                    transitions.npz
                    session.json
        """
        entries: list[dict] = []

        for participant_dir in processed_root.iterdir():
            if not participant_dir.is_dir():
                continue

            for session_dir in participant_dir.iterdir():
                if not session_dir.is_dir():
                    continue

                required = [
                    session_dir / OBSERVATIONS_FILENAME,
                    session_dir / TRANSITIONS_FILENAME,
                    session_dir / SESSION_SUMMARY_FILENAME,
                ]

                if not all(path.exists() for path in required):
                    continue

                try:
                    summary = read_json(session_dir / SESSION_SUMMARY_FILENAME)
                except Exception:
                    summary = {}

                entries.append({"folder": session_dir.resolve(), "summary": summary})

        def sort_key(entry: dict):
            start_time = entry["summary"].get("recording", {}).get("recording_started_utc") or ""
            return (
                entry["folder"].parent.name.lower(),
                start_time,
                entry["folder"].name.lower(),
            )

        entries.sort(key=sort_key)

        self.session_entries = entries
        self.session_folders = [entry["folder"] for entry in entries]
        self.processed_data_root = processed_root

    def refresh_global_session_list(self, current_folder: Path) -> None:
        # processed_data/<participant>/<session>
        self.scan_sessions(current_folder.parent.parent)

        try:
            self.session_folder_index = self.session_folders.index(current_folder.resolve())
        except ValueError:
            self.session_folder_index = None

    def prev_session(self) -> None:
        if self.session_folder_index is None or not self.session_folders:
            return

        if self.session_folder_index <= 0:
            messagebox.showinfo("Previous session", "Already at the first session.")
            return

        self.load_session_from_folder(self.session_folders[self.session_folder_index - 1])

    def next_session(self) -> None:
        if self.session_folder_index is None or not self.session_folders:
            return

        if self.session_folder_index >= (len(self.session_folders) - 1):
            messagebox.showinfo("Next session", "Already at the last session.")
            return

        self.load_session_from_folder(self.session_folders[self.session_folder_index + 1])

    # ============================================================
    # Session browser
    # ============================================================

    def open_session_browser(self) -> None:
        if self.processed_data_root is None:
            folder = filedialog.askdirectory(title="Select the processed_data folder")
            if not folder:
                return
            root = Path(folder).resolve()
        else:
            root = self.processed_data_root

        try:
            # Rescan so newly imported sessions appear.
            self.scan_sessions(root)
        except Exception as exc:
            messagebox.showerror("Browse sessions", str(exc))
            return

        if not self.session_entries:
            messagebox.showinfo(
                "Browse sessions",
                f"No processed sessions were found under:\n{root}\n\n"
                "Select the processed_data folder (it contains one folder per participant).",
            )
            self.processed_data_root = None
            return

        if self.session_dir is not None:
            try:
                self.session_folder_index = self.session_folders.index(self.session_dir)
            except ValueError:
                self.session_folder_index = None

        if self.browser_window is not None and self.browser_window.winfo_exists():
            self.browser_window.destroy()

        window = tk.Toplevel(self.root)
        window.title("Craftax sessions")
        window.geometry("820x540")
        window.protocol("WM_DELETE_WINDOW", self.close_session_browser)

        columns = ("actions", "ended", "level", "player_time", "validation")
        tree = ttk.Treeview(window, columns=columns, show="tree headings", selectmode="browse")
        tree.heading("#0", text="Participant / recording session / episode")
        tree.column("#0", width=330)
        for column, heading, width in [
            ("actions", "Actions", 80),
            ("ended", "Ended", 90),
            ("level", "Max level", 75),
            ("player_time", "Player time", 95),
            ("validation", "Validation", 120),
        ]:
            tree.heading(column, text=heading)
            tree.column(column, width=width, anchor="center")

        scrollbar = ttk.Scrollbar(window, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)

        ttk.Label(
            window,
            text="Double-click or press Enter on an episode/session to open it.",
        ).pack(side="bottom", anchor="w", padx=8, pady=6)
        scrollbar.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)

        self.browser_leaf_folders = {}

        # participant -> recording session -> [entries]
        grouped: dict[str, dict[str, list[dict]]] = {}
        for entry in self.session_entries:
            summary = entry["summary"]
            participant = entry["folder"].parent.name
            recording_id = (
                summary.get("recording_session_id")
                or summary.get("session_id")
                or entry["folder"].name
            )
            grouped.setdefault(participant, {}).setdefault(str(recording_id), []).append(entry)

        for participant, recordings in grouped.items():
            num_files = sum(len(items) for items in recordings.values())
            participant_node = tree.insert(
                "",
                "end",
                iid=f"participant:{participant}",
                text=f"{participant}   ({len(recordings)} recording sessions, {num_files} files)",
                open=False,
            )

            for recording_id, items in recordings.items():
                items.sort(key=lambda entry: entry["summary"].get("episode_index") or 0)
                first = items[0]["summary"]
                started = (
                    first.get("recording", {}).get("recording_session_started_utc")
                    or first.get("recording", {}).get("recording_started_utc")
                    or ""
                )
                total_actions = sum(
                    int(entry["summary"].get("counts", {}).get("num_actions") or 0)
                    for entry in items
                )
                total_time = sum(
                    float(entry["summary"].get("timing", {}).get("active_time_capped_seconds") or 0.0)
                    for entry in items
                )
                levels = [
                    entry["summary"].get("episodes", {}).get("session_max_player_level")
                    for entry in items
                ]
                levels = [level for level in levels if level is not None]

                session_node = tree.insert(
                    participant_node,
                    "end",
                    iid=f"recording:{participant}:{recording_id}",
                    text=f"{started[:16].replace('T', ' ')}   {recording_id[:8]}",
                    values=(
                        f"{total_actions:,}",
                        "",
                        max(levels) if levels else "",
                        format_duration(total_time),
                        "",
                    ),
                    open=False,
                )

                for entry in items:
                    leaf_id = str(entry["folder"])
                    self.browser_leaf_folders[leaf_id] = entry["folder"]
                    tree.insert(
                        session_node,
                        "end",
                        iid=leaf_id,
                        text=self.browser_leaf_text(entry["summary"]),
                        values=self.browser_leaf_values(entry["summary"]),
                    )

        tree.bind("<Double-1>", self.on_browser_open)
        tree.bind("<Return>", self.on_browser_open)

        self.browser_window = window
        self.browser_tree = tree
        self.update_browser_selection()
        tree.focus_set()

    @staticmethod
    def browser_leaf_text(summary: dict) -> str:
        episode_index = summary.get("episode_index")
        source_format = summary.get("source", {}).get("source_format") or ""
        if episode_index is not None:
            return f"Episode {episode_index}"
        episodes = summary.get("episodes", {}).get("num_episodes")
        version = source_format.split("-")[0] if source_format else "v1"
        return f"Whole session ({version}, {episodes} episodes)"

    @staticmethod
    def browser_leaf_values(summary: dict) -> tuple:
        episodes = summary.get("episodes", {})
        terminal = int(episodes.get("num_terminal_transitions") or 0)
        if summary.get("episode_index") is not None:
            ended = "died" if terminal else "stopped"
        else:
            ended = f"{terminal} deaths"

        validation = summary.get("validation")
        if summary.get("validation_error"):
            validation_text = "error"
        elif not validation:
            validation_text = "n/a"
        elif validation.get("num_invalid_transitions"):
            validation_text = f"{validation['num_invalid_transitions']} invalid"
        else:
            validation_text = "ok"

        level = episodes.get("session_max_player_level")
        return (
            f"{int(summary.get('counts', {}).get('num_actions') or 0):,}",
            ended,
            "" if level is None else level,
            format_duration(summary.get("timing", {}).get("active_time_capped_seconds")),
            validation_text,
        )

    def on_browser_open(self, event=None) -> str:
        if self.browser_tree is None:
            return "break"
        item = self.browser_tree.focus()
        folder = self.browser_leaf_folders.get(item)
        if folder is None:
            # A participant or recording-session row: expand/collapse it.
            if item:
                self.browser_tree.item(item, open=not self.browser_tree.item(item, "open"))
            return "break"
        self.load_session_from_folder(folder)
        return "break"

    def update_browser_selection(self) -> None:
        tree = self.browser_tree
        if (
            tree is None
            or self.browser_window is None
            or not self.browser_window.winfo_exists()
            or self.session_dir is None
        ):
            return
        leaf_id = str(self.session_dir)
        if not tree.exists(leaf_id):
            return
        parent = tree.parent(leaf_id)
        while parent:
            tree.item(parent, open=True)
            parent = tree.parent(parent)
        tree.selection_set(leaf_id)
        tree.focus(leaf_id)
        tree.see(leaf_id)

    def close_session_browser(self) -> None:
        if self.browser_window is not None:
            self.browser_window.destroy()
        self.browser_window = None
        self.browser_tree = None

    # ============================================================
    # Timeline strip
    # ============================================================

    def rebuild_timeline(self) -> None:
        """Category code per transition (see TIMELINE_CATEGORIES)."""
        if self.transitions is None or self.num_transitions == 0:
            self.timeline_codes = None
            self.redraw_timeline()
            return

        codes = np.zeros(self.num_transitions, dtype=np.int8)

        if "input_source" in self.transitions:
            auto_codes = [
                code
                for code, name in self.input_source_names.items()
                if name in RECORDER_GENERATED_INPUT_SOURCES
            ]
            codes[np.isin(self.transitions["input_source"], auto_codes)] = TIMELINE_CODE["auto_noop"]

        ineffective = [
            idx
            for idx, row in self.validation.items()
            if row.get("effective") is False and 0 <= idx < self.num_transitions
        ]
        codes[ineffective] = TIMELINE_CODE["ineffective"]

        codes[np.asarray(self.transitions["reward"]) > 0] = TIMELINE_CODE["reward"]
        codes[np.asarray(self.transitions["done"], dtype=bool)] = TIMELINE_CODE["episode_end"]

        invalid = [
            idx
            for idx, row in self.validation.items()
            if row.get("valid") is False and 0 <= idx < self.num_transitions
        ]
        codes[invalid] = TIMELINE_CODE["invalid"]

        self.timeline_codes = codes
        self.redraw_timeline()

    def redraw_timeline(self) -> None:
        canvas = self.timeline_canvas
        canvas.delete("all")
        self.timeline_img = None

        width = canvas.winfo_width()
        codes = self.timeline_codes

        if codes is None or len(codes) == 0 or width < 2:
            return

        # Start index of the transitions each pixel column covers.
        starts = (np.arange(width, dtype=np.int64) * len(codes)) // width
        column_codes = np.maximum.reduceat(codes, starts)

        row = TIMELINE_PALETTE[column_codes]
        image = np.repeat(row[np.newaxis, :, :], TIMELINE_HEIGHT, axis=0)

        self.timeline_img = ImageTk.PhotoImage(Image.fromarray(image))
        canvas.create_image(0, 0, anchor="nw", image=self.timeline_img)
        canvas.create_line(0, 0, 0, TIMELINE_HEIGHT, fill=TIMELINE_MARKER_COLOR, width=2, tags="marker")
        self.update_timeline_marker()

    def update_timeline_marker(self) -> None:
        if self.timeline_codes is None:
            return
        width = self.timeline_canvas.winfo_width()
        x = int(self.current_transition_idx * (width - 1) / max(1, self.num_transitions))
        self.timeline_canvas.coords("marker", x, 0, x, TIMELINE_HEIGHT)

    def on_timeline_click(self, event) -> None:
        if self.num_transitions == 0:
            return
        width = max(1, self.timeline_canvas.winfo_width() - 1)
        position = int(round(event.x / width * self.num_transitions))
        self.pause()
        self.jump_to_position(position)

    # ============================================================
    # Rendering
    # ============================================================

    def show_current_transition(self) -> None:
        if self.observations is None or self.transitions is None or self.num_transitions == 0:
            self.show_empty_state()
            return

        position = self.current_transition_idx

        observation = np.asarray(self.observations[position])

        image = Image.fromarray(observation)

        display_width = observation.shape[1] * DISPLAY_SCALE
        display_height = observation.shape[0] * DISPLAY_SCALE

        image = image.resize((display_width, display_height), Image.Resampling.NEAREST)

        self.tk_img = ImageTk.PhotoImage(image)

        self.image_canvas.config(width=display_width, height=display_height)

        if self.canvas_image_id is None:
            self.canvas_image_id = self.image_canvas.create_image(
                0, 0, anchor="nw", image=self.tk_img
            )
        else:
            self.image_canvas.itemconfig(self.canvas_image_id, image=self.tk_img)

        if position >= self.num_transitions:
            self.update_final_state_info()
            self.update_validation_info(None)
        else:
            transition_idx = position

            action_value = int(self.transitions["action"][transition_idx])

            try:
                action_name = Action(action_value).name
            except ValueError:
                action_name = f"UNKNOWN_{action_value}"

            input_source, pressed_key, player_chosen = self.get_input_info(transition_idx)

            self.update_transition_info(
                transition_idx=transition_idx,
                action_value=action_value,
                action_name=action_name,
                reward=float(self.transitions["reward"][transition_idx]),
                done=bool(self.transitions["done"][transition_idx]),
                timestamp=float(self.transitions["timestamp"][transition_idx]),
                delta_time=float(self.transitions["delta_time"][transition_idx]),
                episode_idx=int(self.transitions["episode_idx"][transition_idx]),
                input_source=input_source,
                pressed_key=pressed_key,
                player_chosen=player_chosen,
            )

            self.update_validation_info(transition_idx)

        self.update_session_info()
        self.update_seek_display()

    def get_input_info(
        self,
        transition_idx: int,
    ) -> tuple[str | None, str | None, bool | None]:
        """
        (input_source name, pressed key, player_chosen) for one transition.
        Each is None when the session was processed by an importer that did
        not write the field (before importer 2.0).
        """
        input_source = None
        pressed_key = None
        player_chosen = None

        if "input_source" in self.transitions:
            code = int(self.transitions["input_source"][transition_idx])
            input_source = self.input_source_names.get(code, f"UNKNOWN_{code}")

        if "pressed_key" in self.transitions:
            pressed_key = str(self.transitions["pressed_key"][transition_idx])

        if "player_chosen" in self.transitions:
            player_chosen = bool(self.transitions["player_chosen"][transition_idx])

        return input_source, pressed_key, player_chosen

    def player_time_at(self, position: int) -> float | None:
        """Active play time until the action at this position (or the last one)."""
        if self.cumulative_player_time is None or len(self.cumulative_player_time) == 0:
            return None
        index = min(position, len(self.cumulative_player_time) - 1)
        return float(self.cumulative_player_time[index])

    def insert_player_time_lines(self, widget: tk.Text, position: int) -> None:
        player_time = self.player_time_at(position)
        text_insert_line(widget, "player_time", format_duration(player_time), bool_colors=False)

        if self.session_time_offset is not None and player_time is not None:
            earlier = self.num_earlier_episodes
            note = f" (+{earlier} earlier ep.)" if earlier else ""
            text_insert_line(
                widget,
                "player_time_session",
                format_duration(self.session_time_offset + player_time) + note,
                bool_colors=False,
            )

    def update_transition_info(
        self,
        transition_idx: int,
        action_value: int,
        action_name: str,
        reward: float,
        done: bool,
        timestamp: float,
        delta_time: float,
        episode_idx: int,
        input_source: str | None = None,
        pressed_key: str | None = None,
        player_chosen: bool | None = None,
    ) -> None:
        widget = self.info_transition
        widget.config(state="normal")
        widget.delete("1.0", "end")

        widget.insert("end", "transition\n----------\n")

        text_insert_line(
            widget,
            "transition_idx",
            f"{transition_idx}  (state {transition_idx} -> {transition_idx + 1})",
            bool_colors=False,
        )
        text_insert_line(widget, "episode_idx", episode_idx, bool_colors=False)
        text_insert_line(widget, "action", f"{action_name} ({action_value})", bool_colors=False)

        if input_source is None:
            text_insert_line(widget, "input_source", "n/a (re-import to add)", bool_colors=False)
        else:
            description = INPUT_SOURCE_DESCRIPTIONS.get(input_source, "")
            text = f"{input_source} ({description})" if description else input_source
            text_insert_line(
                widget,
                "input_source",
                text,
                bool_colors=False,
                value_tag="auto_input" if input_source in RECORDER_GENERATED_INPUT_SOURCES else None,
            )

        if pressed_key is None:
            key_text = "n/a (re-import to add)"
        elif pressed_key == "":
            key_text = "(none: recorder NOOP)"
        else:
            key_text = pressed_key
            if self.session_summary.get("input_sources", {}).get("derived"):
                key_text += " (derived)"

        text_insert_line(widget, "pressed_key", key_text, bool_colors=False)
        text_insert_line(
            widget,
            "player_chosen",
            "n/a" if player_chosen is None else player_chosen,
            bool_colors=True,
        )
        text_insert_line(widget, "reward", f"{reward:.4f}", bool_colors=False)
        text_insert_line(widget, "done", done, bool_colors=True)
        text_insert_line(widget, "timestamp", f"{timestamp:.3f} s", bool_colors=False)
        text_insert_line(widget, "delta_time", f"{delta_time:.3f} s", bool_colors=False)

        self.insert_player_time_lines(widget, transition_idx)

        if done:
            widget.insert("end", "EPISODE BOUNDARY: next state is a reset\n", "bool_false")

        widget.config(state="disabled")

    def update_final_state_info(self) -> None:
        widget = self.info_transition
        widget.config(state="normal")
        widget.delete("1.0", "end")

        widget.insert("end", "final state\n-----------\n")

        text_insert_line(widget, "state_idx", self.num_transitions, bool_colors=False)
        self.insert_player_time_lines(widget, self.num_transitions)

        widget.insert("end", "\n")
        if bool(self.transitions["done"][-1]):
            widget.insert("end", "Auto-reset state: the first state of\n", "bool_false")
            widget.insert("end", "the next episode, not part of this one.\n", "bool_false")
        else:
            widget.insert("end", "Last recorded state. The recording\n")
            widget.insert("end", "stopped before the episode ended.\n")
        widget.insert("end", "No action follows this state.\n", "muted")

        widget.config(state="disabled")

    def update_validation_info(self, transition_idx: int | None) -> None:
        widget = self.info_validation
        widget.config(state="normal")
        widget.delete("1.0", "end")

        widget.insert("end", "validation\n----------\n")

        item = None if transition_idx is None else self.validation.get(transition_idx)

        if transition_idx is None:
            widget.insert("end", "No transition (final state).\n")
        elif item is None:
            widget.insert("end", "No validation available.\n")
        else:
            lines_used = 2

            for key in ["valid", "effective", "outcome", "validator"]:
                if key in item:
                    text_insert_line(widget, key, item.get(key))
                    lines_used += 1

            extra = [
                (key, item[key])
                for key in ("position_before", "position_after", "direction_before", "direction_after")
                if key in item
            ]
            details = item.get("details")
            if isinstance(details, dict):
                extra += list(details.items())

            available = INFO_PANEL_LINES - lines_used
            if len(extra) > available:
                shown = extra[: max(0, available - 1)]
            else:
                shown = extra

            for key, value in shown:
                text_insert_line(widget, key, format_value(value))

            hidden = len(extra) - len(shown)
            if hidden:
                widget.insert("end", f"... {hidden} more in {VALIDATION_FILENAME}\n", "muted")

        widget.config(state="disabled")

    def update_session_info(self) -> None:
        summary = self.session_summary

        timing = summary.get("timing", {})
        episodes = summary.get("episodes", {})

        widget = self.info_session
        widget.config(state="normal")
        widget.delete("1.0", "end")

        widget.insert("end", "session\n-------\n")

        session_id = summary.get("session_id")
        text_insert_line(widget, "participant_id", summary.get("participant_id"), bool_colors=False)
        text_insert_line(widget, "session_id", session_id, bool_colors=False)

        recording_session_id = summary.get("recording_session_id")
        if recording_session_id and recording_session_id != session_id:
            text_insert_line(
                widget,
                "recording_session",
                f"{str(recording_session_id)[:8]}  episode {summary.get('episode_index')}",
                bool_colors=False,
            )

        text_insert_line(
            widget,
            "source_format",
            summary.get("source", {}).get("source_format", "n/a"),
            bool_colors=False,
        )
        text_insert_line(
            widget,
            "transitions / obs",
            f"{self.num_transitions:,} / {self.num_observations:,}",
            bool_colors=False,
        )
        text_insert_line(widget, "num_episodes", episodes.get("num_episodes"), bool_colors=False)
        text_insert_line(
            widget,
            "max_player_level",
            episodes.get("session_max_player_level"),
            bool_colors=False,
        )

        max_reward = episodes.get("session_max_episode_reward")
        text_insert_line(
            widget,
            "max_episode_reward",
            f"{max_reward:.2f}" if isinstance(max_reward, (int, float)) else max_reward,
            bool_colors=False,
        )
        text_insert_line(
            widget,
            "wall_duration",
            format_duration(timing.get("wall_duration_seconds")),
            bool_colors=False,
        )
        text_insert_line(
            widget,
            "active_time_capped",
            format_duration(timing.get("active_time_capped_seconds")),
            bool_colors=False,
        )

        input_sources = summary.get("input_sources")
        if input_sources:
            counts = input_sources.get("counts", {})
            text_insert_line(
                widget,
                "player_actions",
                input_sources.get("num_player_actions"),
                bool_colors=False,
            )
            text_insert_line(
                widget,
                "auto_noops",
                f"{input_sources.get('num_recorder_generated_actions')} "
                f"(sleep {counts.get('NOOP_SLEEP', 0)}, rest {counts.get('NOOP_REST', 0)})",
                bool_colors=False,
            )
            player_apm = summary.get("player_actions_per_active_minute")
            text_insert_line(
                widget,
                "player_actions/min",
                "n/a" if player_apm is None else f"{player_apm:.1f}",
                bool_colors=False,
            )
            if input_sources.get("derived"):
                widget.insert("end", "(input sources derived from v1 data)\n", "muted")
        else:
            text_insert_line(widget, "input_sources", "n/a (re-import to add)", bool_colors=False)

        widget.config(state="disabled")

    def update_seek_display(self) -> None:
        if self.num_transitions == 0:
            self.seek_label_var.set("0 / 0")
            return

        self.updating_slider = True
        self.seek_scale.set(self.current_transition_idx)
        self.updating_slider = False

        if self.current_transition_idx >= self.num_transitions:
            self.seek_label_var.set(f"final state  idx={self.num_transitions}")
        else:
            self.seek_label_var.set(
                f"{self.current_transition_idx + 1:,} / "
                f"{self.num_transitions:,}  "
                f"idx={self.current_transition_idx}"
            )

        self.update_timeline_marker()

    def show_empty_state(self) -> None:
        self.pause()

        self.image_canvas.delete("all")
        self.canvas_image_id = None
        self.tk_img = None

        for widget in [
            self.info_transition,
            self.info_validation,
            self.info_session,
        ]:
            widget.config(state="normal")
            widget.delete("1.0", "end")
            widget.config(state="disabled")

        self.info_transition.config(state="normal")
        self.info_transition.insert("end", "Open a processed session folder to begin.")
        self.info_transition.config(state="disabled")

        self.seek_scale.configure(to=0)
        self.seek_label_var.set("0 / 0")

        self.timeline_codes = None
        self.redraw_timeline()

    # ============================================================
    # Navigation
    # ============================================================

    def jump_to_position(self, position: int) -> None:
        if self.num_transitions == 0:
            return

        position = max(0, min(position, self.num_transitions))

        self.current_transition_idx = position
        self.show_current_transition()

    def prev_step(self) -> None:
        self.pause()

        if self.current_transition_idx > 0:
            self.current_transition_idx -= 1
            self.show_current_transition()

    def next_step(self) -> None:
        self.pause()

        if self.current_transition_idx < self.num_transitions:
            self.current_transition_idx += 1
            self.show_current_transition()

    def on_seek_slider(self, value) -> None:
        if self.updating_slider or self.num_transitions == 0:
            return

        try:
            position = int(round(float(value)))
        except ValueError:
            return

        if position != self.current_transition_idx:
            self.pause()
            self.current_transition_idx = max(0, min(position, self.num_transitions))
            self.show_current_transition()

    def jump_to_transition(self) -> None:
        if self.num_transitions == 0:
            return

        value = self.jump_entry.get().strip()

        try:
            transition_idx = int(value)
        except ValueError:
            messagebox.showerror("Jump error", "Transition index must be an integer.")
            return

        if not (0 <= transition_idx <= self.num_transitions):
            messagebox.showerror(
                "Jump error",
                f"Transition index must be between 0 and {self.num_transitions - 1} "
                f"({self.num_transitions} shows the final state).",
            )
            return

        self.pause()
        self.jump_to_position(transition_idx)

    # ============================================================
    # Playback
    # ============================================================

    def play(self) -> None:
        if self.num_transitions == 0:
            return

        self.fast_play = False

        if not self.playing:
            self.playing = True

        self.update_playback_label()
        self.schedule_next_play_step()

    def pause(self) -> None:
        self.playing = False
        self.fast_play = False
        self.cancel_scheduled_step()
        self.update_playback_label()

    def cancel_scheduled_step(self) -> None:
        if self.play_after_id is not None:
            try:
                self.root.after_cancel(self.play_after_id)
            except tk.TclError:
                pass
            self.play_after_id = None

    def toggle_play_pause(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def toggle_fast_play(self) -> None:
        if self.num_transitions == 0:
            return

        if not self.playing:
            self.playing = True
            self.fast_play = True
        else:
            self.fast_play = not self.fast_play

        self.update_playback_label()
        self.schedule_next_play_step()

    def real_time_enabled(self) -> bool:
        return bool(self.real_time_var.get())

    def current_play_delay_ms(self) -> int:
        if self.fast_play:
            return FAST_PLAY_DELAY_MS

        if (
            self.real_time_enabled()
            and self.transitions is not None
            and self.current_transition_idx < self.num_transitions
        ):
            # State t was on screen from the previous action until action t,
            # which is delta_time[t].
            gap = float(self.transitions["delta_time"][self.current_transition_idx])
            gap = min(max(gap, 0.0), REAL_TIME_MAX_GAP_SECONDS)
            return max(1, int(round(gap * 1000)))

        return NORMAL_PLAY_DELAY_MS

    def update_playback_label(self) -> None:
        if not self.playing:
            self.playback_label_var.set("Paused")
        elif self.fast_play:
            self.playback_label_var.set("Fast play — 25 steps/s")
        elif self.real_time_enabled():
            self.playback_label_var.set(
                f"Playing — real-time pace (pauses over {REAL_TIME_MAX_GAP_SECONDS:g} s shortened)"
            )
        else:
            self.playback_label_var.set("Playing — 5 steps/s")

    def schedule_next_play_step(self) -> None:
        if not self.playing:
            return

        self.cancel_scheduled_step()
        self.play_after_id = self.root.after(self.current_play_delay_ms(), self.play_loop)

    def play_loop(self) -> None:
        self.play_after_id = None

        if not self.playing:
            return

        if self.current_transition_idx >= self.num_transitions:
            self.pause()
            return

        self.current_transition_idx += 1
        self.show_current_transition()
        self.schedule_next_play_step()

    # ============================================================
    # Background jobs: revalidation and video export
    # ============================================================

    def find_helper_script(self, filename: str) -> Path | None:
        candidates = [Path(__file__).resolve().parent / filename]
        if self.processed_data_root is not None:
            candidates.append(self.processed_data_root.parent / filename)
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def job_is_running(self, title: str) -> bool:
        if self.job_process is None:
            return False
        messagebox.showinfo(
            title,
            f"Please wait: {self.job_description.lower()} is still running.",
        )
        return True

    def revalidate_actions(self) -> None:
        if self.job_is_running("Revalidate actions"):
            return

        if self.session_dir is None:
            messagebox.showinfo("Revalidate actions", "Open a session first.")
            return

        script = self.find_helper_script(IMPORTER_SCRIPT)
        if script is None:
            messagebox.showerror(
                "Revalidate actions",
                f"{IMPORTER_SCRIPT} was not found next to the viewer or next to the "
                "processed_data folder. It needs validation.py and episode_io.py "
                "beside it.",
            )
            return

        session_dir = self.session_dir
        self.start_job(
            "Revalidating",
            [sys.executable, str(script), "--revalidate", str(session_dir)],
            cwd=script.parent,
            on_success=lambda output: self.on_revalidated(session_dir),
        )

    def on_revalidated(self, session_dir: Path) -> None:
        summary_path = session_dir / SESSION_SUMMARY_FILENAME
        try:
            summary = read_json(summary_path)
        except Exception:
            summary = {}
        invalid = summary.get("validation", {}).get("num_invalid_transitions")

        if self.session_dir == session_dir:
            self.session_summary = summary or self.session_summary
            self.load_validation()
            self.rebuild_timeline()
            self.show_current_transition()

        if self.browser_window is not None and self.browser_window.winfo_exists():
            self.open_session_browser()

        self.job_status_var.set(
            f"Revalidated {session_dir.name[:8]}: {invalid} invalid"
            if invalid is not None
            else f"Revalidated {session_dir.name[:8]}"
        )

    def default_video_name(self) -> str:
        summary = self.session_summary
        participant = summary.get("participant_id") or self.session_dir.parent.name
        recording = summary.get("recording_session_id")
        episode = summary.get("episode_index")
        if recording and recording != summary.get("session_id") and episode is not None:
            return f"{participant}_{str(recording)[:8]}_ep{int(episode):03d}.mp4"
        return f"{participant}_{str(summary.get('session_id') or self.session_dir.name)[:8]}.mp4"

    def export_video(self) -> None:
        if self.job_is_running("Export video"):
            return

        if self.session_dir is None or self.transitions is None:
            messagebox.showinfo("Export video", "Open a session first.")
            return

        script = self.find_helper_script(VIDEO_SCRIPT)
        if script is None:
            messagebox.showerror(
                "Export video",
                f"{VIDEO_SCRIPT} was not found next to the viewer or next to the "
                "processed_data folder.",
            )
            return

        self.pause()
        source_name = (
            self.session_summary.get("source", {}).get("processed_source_filename")
            or "source.pkl.pbz2"
        )
        if "input_source" in self.transitions:
            auto_codes = [
                code
                for code, name in self.input_source_names.items()
                if name in RECORDER_GENERATED_INPUT_SOURCES
            ]
            auto_noop = np.isin(self.transitions["input_source"], auto_codes)
        else:
            auto_noop = np.zeros(self.num_transitions, dtype=bool)

        context = {
            "num_transitions": self.num_transitions,
            "current_position": self.current_transition_idx,
            "has_source": (self.session_dir / source_name).exists(),
            "has_validation": (self.session_dir / VALIDATION_FILENAME).exists(),
            "auto_noop": auto_noop,
            "default_output": (self.last_video_dir or Path.home()) / self.default_video_name(),
        }

        self.export_dialog = ExportVideoDialog(self.root, self.export_settings, context)
        result = self.export_dialog.show()
        self.export_dialog = None
        if result is None:
            return

        settings, output = result
        self.export_settings = {
            key: value for key, value in settings.items() if key not in ("start", "end")
        }
        self.last_video_dir = output.parent

        view = settings["view"]
        crf, preset = VIDEO_QUALITY_OPTIONS.get(
            settings["quality"], VIDEO_QUALITY_OPTIONS["Standard (fast encode)"]
        )
        command = [
            sys.executable, str(script), str(self.session_dir),
            "-o", str(output),
            "--view", view,
            "--scale", str(settings["scale"][view]),
            "--steps_per_second", f"{settings['steps_per_second']:g}",
            "--start", str(settings["start"]),
            "--end", str(settings["end"]),
            "--end_hold_seconds", f"{settings['end_hold_seconds']:g}",
            "--crf", str(crf),
            "--preset", preset,
        ]
        if settings["fast_forward"]:
            command += ["--auto_noop_speedup", str(settings["speedup"])]
        if settings["color_effect"]:
            command.append("--color_effect")
        if settings["show_key"]:
            command.append("--show_key")
        if settings["show_step"]:
            command.append("--show_step")

        self.start_job(
            "Exporting video",
            command,
            cwd=script.parent,
            on_success=lambda lines: self.job_status_var.set(f"Video saved: {output.name}"),
        )

    def start_job(self, description: str, command: list[str], cwd: Path, on_success) -> None:
        if self.job_is_running(description):
            return

        try:
            process = subprocess.Popen(
                command,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
            )
        except OSError as exc:
            messagebox.showerror(description, f"Could not start:\n{exc}")
            return

        self.job_process = process
        self.job_description = description
        self.job_queue = queue.Queue()
        self.job_output = deque(maxlen=40)
        self.job_on_success = on_success

        threading.Thread(
            target=self._read_job_output,
            args=(process, self.job_queue),
            daemon=True,
        ).start()

        self.revalidate_button.config(state="disabled")
        self.export_video_button.config(state="disabled")
        self.job_status_var.set(f"{description}: starting...")
        self.root.after(JOB_POLL_MS, self.poll_job)

    @staticmethod
    def _read_job_output(process: subprocess.Popen, output_queue: queue.Queue) -> None:
        for line in process.stdout:
            output_queue.put(line.rstrip())
        output_queue.put(None)  # end of output

    def poll_job(self) -> None:
        process = self.job_process
        if process is None:
            return

        finished = False
        while True:
            try:
                line = self.job_queue.get_nowait()
            except queue.Empty:
                break
            if line is None:
                finished = True
                break
            if line:
                self.job_output.append(line)
                match = JOB_PROGRESS_PATTERN.search(line)
                if match:
                    self.job_status_var.set(f"{self.job_description}: {match.group(1)}%")

        if not finished:
            self.root.after(JOB_POLL_MS, self.poll_job)
            return

        return_code = process.wait()
        description = self.job_description
        on_success = self.job_on_success
        output = list(self.job_output)

        self.job_process = None
        self.job_on_success = None
        self.revalidate_button.config(state="normal")
        self.export_video_button.config(state="normal")

        if return_code == 0:
            self.job_status_var.set(f"{description}: done")
            if on_success is not None:
                on_success(output)
        else:
            self.job_status_var.set(f"{description}: failed")
            messagebox.showerror(
                description,
                "\n".join(output[-15:]) or f"Exited with code {return_code}.",
            )

    # ============================================================
    # Cleanup
    # ============================================================

    def release_session_data(self) -> None:
        self.observations = None
        self.transitions = None
        self.session_summary = {}
        self.validation = {}
        self.input_source_names = {}
        self.cumulative_player_time = None
        self.session_time_offset = None
        self.num_earlier_episodes = 0
        self.timeline_codes = None

        self.num_observations = 0
        self.num_transitions = 0

    def close(self) -> None:
        if self.job_process is not None:
            if not messagebox.askyesno(
                "Quit",
                f"{self.job_description} is still running. Stop it and quit?",
            ):
                return
            self.job_process.terminate()

        self.pause()
        self.close_session_browser()
        self.release_session_data()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()

    viewer = CraftaxViewer(root)

    root.protocol("WM_DELETE_WINDOW", viewer.close)

    root.mainloop()


if __name__ == "__main__":
    main()
