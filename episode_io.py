"""
Craftax episode files, format version 3 (streamed records).

An episode file is one compressed stream containing many small, independent
pickles ("records"), written one at a time while the episode is played:

    header   {"type": "header", "metadata": {...}, "initial_state": EnvState}
    step     {"type": "step", "t": 0, "action": ..., "state": EnvState, ...}
    step     {"type": "step", "t": 1, ...}
    ...
    footer   {"type": "footer", "metadata": {...end-of-episode fields...}}

Every step record holds the state *after* that step, so
    state[0]   = header["initial_state"]
    state[t+1] = step record t ["state"]
which matches the "state"/"action" lists of format version 2.

Because each record is written and then dropped, the recorder's memory use
does not grow with episode length. The compressor's window spans several
consecutive states, so each new state costs only the bytes that changed.

A file without a footer was interrupted (crash, power loss, killed process).
Everything up to the last flush is still readable; see `recover_episode`.

States are stored as EnvState objects with NumPy leaves, so loading requires
craftax to be importable (as with format version 2).

Command line:
    python episode_io.py FILE [FILE ...]            print a summary of each file
    python episode_io.py --recover FILE.tmp [...]   finalize interrupted files
"""

from __future__ import annotations

import argparse
import bz2
import io
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np

try:
    import zstandard
except ImportError:  # bz2 still works without it
    zstandard = None


FORMAT_VERSION = 3
CODECS = ("zstd", "bz2")
DEFAULT_COMPRESSION_LEVEL = {"zstd": 3, "bz2": 9}
FILE_SUFFIX = {"zstd": ".pkls.zst", "bz2": ".pkls.bz2"}
TMP_SUFFIX = ".tmp"

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_BZ2_MAGIC = b"BZh"

STEP_FIELDS = [
    "action",
    "action_name",
    "pressed_key",
    "input_source",
    "reward",
    "done",
    "timestamp",
    "delta_time",
    "step_rng",
]


def sync_to_disk(file) -> None:
    """
    Push a file's written data to the storage device.

    On macOS, os.fsync only hands data to the drive, which may keep it in its
    own cache; F_FULLFSYNC asks the drive to store it. Elsewhere os.fsync
    is sufficient.
    """
    fd = file.fileno()
    if sys.platform == "darwin":
        try:
            import fcntl

            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except (ImportError, AttributeError, OSError):
            pass
    os.fsync(fd)


def require_codec(codec: str) -> None:
    if codec not in CODECS:
        raise ValueError(f"Unknown codec {codec!r}; expected one of {CODECS}.")
    if codec == "zstd" and zstandard is None:
        raise RuntimeError(
            "The 'zstandard' package is required for zstd files. "
            "Install it with `pip install zstandard`, or record with --codec bz2."
        )


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


class RecordStreamWriter:
    """
    Appends pickled records to a compressed file without keeping them in RAM.

    Memory use is constant: the pickler's memo is cleared after every record,
    and the compressor only keeps its own fixed-size window.
    """

    def __init__(self, path: Path, codec: str, level: int | None = None):
        require_codec(codec)
        self.path = Path(path)
        self.codec = codec
        self.level = DEFAULT_COMPRESSION_LEVEL[codec] if level is None else level
        self.records_written = 0
        self.uncompressed_bytes = 0
        self._dirty = False

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._raw = open(self.path, "wb")
        self._compressor = self._open_compressor()
        # The pickler writes through self.write, so the compressor object can
        # be swapped (bz2 checkpoints) without recreating the pickler.
        self._pickler = pickle.Pickler(self, protocol=pickle.HIGHEST_PROTOCOL)

    def _open_compressor(self):
        if self.codec == "zstd":
            return zstandard.ZstdCompressor(level=self.level).stream_writer(
                self._raw, closefd=False
            )
        # A BZ2File given a file object never closes that file object.
        return bz2.BZ2File(self._raw, "wb", compresslevel=self.level)

    def write(self, data) -> int:
        """Called by the pickler; not meant for direct use."""
        self._compressor.write(data)
        size = memoryview(data).nbytes
        self.uncompressed_bytes += size
        self._dirty = True
        return size

    def dump(self, record: dict[str, Any]) -> None:
        self._pickler.dump(record)
        self._pickler.clear_memo()
        self.records_written += 1

    def flush(self) -> None:
        """
        Make everything written so far durable and readable after a crash.

        zstd: emit the current block. bz2 cannot flush mid-stream, so the
        stream is ended and a new one started; multi-stream .bz2 files are
        valid, and bz2 blocks are independent anyway, so this costs little.
        """
        if not self._dirty:
            return
        if self.codec == "zstd":
            self._compressor.flush(zstandard.FLUSH_BLOCK)
        else:
            self._compressor.close()
            self._compressor = self._open_compressor()
        self._raw.flush()
        sync_to_disk(self._raw)
        self._dirty = False

    def close(self) -> None:
        """Finish the compressed stream and close the file."""
        self._compressor.close()
        self._raw.flush()
        sync_to_disk(self._raw)
        self._raw.close()

    def abandon(self) -> None:
        """Close the file handle after a failure, keeping what is on disk."""
        for closer in (self._compressor.close, self._raw.close):
            try:
                closer()
            except Exception:
                pass


class RunningEpisodeStats:
    """
    Summary statistics computed incrementally, so states never need to be
    kept around. With auto-reset, the state stored after a terminal step is
    the next episode's reset state and is not counted as gameplay.
    """

    def __init__(self, initial_state):
        self.num_actions = 0
        self.total_reward = 0.0
        self.terminated = False
        self.max_player_level = _scalar_int(initial_state.player_level)

    def add_step(self, reward: float, done: bool, next_state) -> None:
        self.num_actions += 1
        self.total_reward += float(reward)
        if done:
            self.terminated = True
        else:
            self.max_player_level = max(
                self.max_player_level, _scalar_int(next_state.player_level)
            )

    @property
    def num_states(self) -> int:
        return self.num_actions + 1

    @property
    def num_gameplay_states(self) -> int:
        return self.num_states - 1 if self.terminated else self.num_states

    def footer_fields(self) -> dict[str, Any]:
        return {
            "num_actions": self.num_actions,
            "num_states": self.num_states,
            "num_gameplay_states": self.num_gameplay_states,
            "num_episodes": 1,
            "episode_terminated": self.terminated,
            "max_player_level": self.max_player_level,
            "total_reward": self.total_reward,
        }


def _scalar_int(value) -> int:
    return int(np.asarray(value).item())


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def detect_codec(path: Path) -> str:
    with open(path, "rb") as file:
        magic = file.read(4)
    if magic.startswith(_ZSTD_MAGIC):
        return "zstd"
    if magic.startswith(_BZ2_MAGIC):
        return "bz2"
    raise ValueError(f"{path}: not a zstd or bz2 file.")


def _open_decompressed(path: Path):
    codec = detect_codec(path)
    require_codec(codec)
    if codec == "bz2":
        return bz2.BZ2File(path, "rb")
    reader = zstandard.ZstdDecompressor().stream_reader(
        open(path, "rb"), read_across_frames=True, closefd=True
    )
    return io.BufferedReader(reader)


def _read_errors() -> tuple[type[BaseException], ...]:
    errors: tuple[type[BaseException], ...] = (
        EOFError,
        pickle.UnpicklingError,
        OSError,
        ValueError,
    )
    if zstandard is not None:
        errors += (zstandard.ZstdError,)
    return errors


def iter_records(path: Path, allow_truncated: bool = False) -> Iterator[dict]:
    """
    Yield records one at a time. Memory use is one record, regardless of
    episode length, so this is the way to process very long episodes.

    A complete file ends with a footer record. If the file was cut off,
    reading stops at the last complete record when allow_truncated is True;
    otherwise the error is raised.
    """
    path = Path(path)
    seen_footer = False
    with _open_decompressed(path) as file:
        while True:
            try:
                record = pickle.load(file)
            except EOFError:
                if seen_footer:
                    return
                if allow_truncated:
                    return
                raise EOFError(f"{path}: file ended before the footer record.")
            except _read_errors() as exc:
                if allow_truncated and not seen_footer:
                    return
                raise RuntimeError(f"{path}: unreadable record ({exc!r})") from exc

            if isinstance(record, dict) and record.get("type") == "footer":
                seen_footer = True
            yield record


def load_episode(path: Path, allow_truncated: bool = False) -> dict[str, Any]:
    """
    Load a whole episode into the version-2 dictionary layout:

        {"metadata": {...}, "state": [...], "action": [...], "reward": [...], ...}

    Differences from version 2: reward/done are Python floats/bools instead of
    JAX scalars, states have NumPy leaves instead of JAX arrays, and there is
    an extra "step_rng" list. metadata["complete"] is False for an interrupted
    file (only possible with allow_truncated=True).

    Files written by the old recorder (format version 2) are returned as-is.

    Note that this holds every state in memory (~290 KB each). For very long
    episodes, prefer iter_records().
    """
    path = Path(path)
    records = iter_records(path, allow_truncated=allow_truncated)

    first = next(records, None)
    if first is None:
        raise EOFError(f"{path}: no readable records.")
    if isinstance(first, dict) and "type" not in first and "metadata" in first:
        return first  # format version 2: a single pickled dictionary
    if first.get("type") != "header":
        raise ValueError(f"{path}: first record is not a header.")

    metadata = dict(first["metadata"])
    episode: dict[str, Any] = {"metadata": metadata, "state": [first["initial_state"]]}
    for field in STEP_FIELDS:
        episode[field] = []

    footer = None
    for record in records:
        kind = record.get("type")
        if kind == "step":
            episode["state"].append(record["state"])
            for field in STEP_FIELDS:
                episode[field].append(record.get(field))
        elif kind == "footer":
            footer = record["metadata"]

    if footer is not None:
        metadata.update(footer)
        metadata["complete"] = True
    else:
        metadata.update(_stats_from_loaded(episode))
        metadata["complete"] = False
    return episode


def _stats_from_loaded(episode: dict[str, Any]) -> dict[str, Any]:
    stats = RunningEpisodeStats(episode["state"][0])
    for reward, done, state in zip(
        episode["reward"], episode["done"], episode["state"][1:]
    ):
        stats.add_step(reward, done, state)
    return stats.footer_fields()


# --------------------------------------------------------------------------
# Recovery and inspection
# --------------------------------------------------------------------------


def recover_episode(tmp_path: Path, output_path: Path | None = None) -> Path:
    """
    Turn an interrupted .tmp episode file into a complete file with a footer.
    Streams record by record, so memory use stays constant. The session's
    episodes.csv is not modified.
    """
    tmp_path = Path(tmp_path)
    if output_path is None:
        name = tmp_path.name
        if name.endswith(TMP_SUFFIX):
            name = name[: -len(TMP_SUFFIX)]
        output_path = tmp_path.with_name(name.replace(".pkls.", "_recovered.pkls.", 1))
    output_path = Path(output_path)

    codec = detect_codec(tmp_path)
    records = iter_records(tmp_path, allow_truncated=True)
    header = next(records, None)
    if not isinstance(header, dict) or header.get("type") != "header":
        raise ValueError(f"{tmp_path}: no readable header; nothing to recover.")

    writer = RecordStreamWriter(output_path, codec)
    try:
        writer.dump(header)
        stats = RunningEpisodeStats(header["initial_state"])
        for record in records:
            if record.get("type") != "step":
                continue
            writer.dump(record)
            stats.add_step(record["reward"], record["done"], record["state"])
        footer = stats.footer_fields()
        footer["recovered_from"] = tmp_path.name
        footer["recording_finished_utc"] = None
        footer["duration_seconds"] = None
        writer.dump({"type": "footer", "metadata": footer})
        writer.close()
    except BaseException:
        writer.abandon()
        raise
    return output_path


def summarize(path: Path) -> str:
    path = Path(path)
    size = path.stat().st_size
    header = None
    footer = None
    steps = 0
    for record in iter_records(path, allow_truncated=True):
        kind = record.get("type") if isinstance(record, dict) else None
        if kind == "header":
            header = record["metadata"]
        elif kind == "step":
            steps += 1
        elif kind == "footer":
            footer = record["metadata"]
        elif kind is None and isinstance(record, dict) and "metadata" in record:
            meta = record["metadata"]
            return (
                f"{path.name}: format {meta.get('format_version')} (legacy), "
                f"{meta.get('num_states')} states, {size / 1e6:.2f} MB"
            )
    status = "complete" if footer else "INTERRUPTED (no footer; use --recover)"
    per_state = size / max(steps + 1, 1)
    lines = [
        f"{path.name}: {status}",
        f"  codec {detect_codec(path)}, {size / 1e6:.2f} MB, "
        f"{steps:,} steps, {per_state:,.0f} bytes/state",
    ]
    if header:
        lines.append(
            f"  participant {header.get('participant_id')}, "
            f"episode {header.get('episode_index')}"
        )
    if footer:
        lines.append(
            f"  terminated {footer.get('episode_terminated')}, "
            f"max level {footer.get('max_player_level')}, "
            f"total reward {footer.get('total_reward'):.2f}"
        )
    return "\n".join(lines)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--recover",
        action="store_true",
        help="Write a complete copy of each interrupted (.tmp) file.",
    )
    args = parser.parse_args()

    for path in args.files:
        try:
            if args.recover:
                output = recover_episode(path)
                print(f"Recovered {path.name} -> {output.name}")
                print(summarize(output))
            else:
                print(summarize(path))
        except Exception as exc:
            print(f"{path}: ERROR: {exc}", file=sys.stderr)


if __name__ == "__main__":
    _main()
