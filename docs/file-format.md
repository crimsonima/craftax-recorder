# Recordings and processed output

## Recordings

The recorder writes one file per episode:

```
recordings/<participant>/session_<YYYY-MM-DD_HHMMSS>_<id>/episode_<NNNN>_<id>.pkls.zst
recordings/<participant>/session_<...>/episodes.csv        one summary row per finished episode
```

An episode file (format version 3) is one compressed stream of small, independent pickled records, written while the episode is played:

```
header   {"type": "header", "metadata": {...}, "initial_state": EnvState}
step     {"type": "step", "t": 0, "action": ..., "state": EnvState, ...}
step     {"type": "step", "t": 1, ...}
...
footer   {"type": "footer", "metadata": {...end-of-episode fields...}}
```

Each step record holds the state after that step, so `state[0]` is the header's `initial_state` and `state[t+1]` is step record `t`'s `state`. Step records also hold `action`, `action_name`, `pressed_key`, `input_source`, `reward`, `done`, `timestamp` (seconds since the episode started), `delta_time` (seconds since the previous action) and `step_rng`, the random key passed to `env.step`. With it, `env.step(step_rng[t], state[t], action[t], env_params)` reproduces `state[t+1]` exactly.

`input_source` is `KEYPRESS` for a key the player pressed, `NOOP` for the no-op key, and `NOOP_SLEEP` or `NOOP_REST` for the steps the recorder takes on its own while the player sleeps or rests, which take game time.

The header's `metadata` records the participant ID, session and episode IDs, start time, recorder, Craftax, JAX and Python versions, platform, environment parameters and window size, and describes the fields above in words. Files are zstd-compressed by default (`.pkls.zst`); `--codec bz2` writes `.pkls.bz2`.

States are Craftax `EnvState` objects with NumPy leaves, so reading a recording needs `craftax` installed. Loading a pickle can run code: only open recordings from people you trust.

```python
import episode_io

for record in episode_io.iter_records("episode_0001_cbc371da.pkls.zst"):
    if record["type"] == "step":
        print(record["t"], record["action_name"], record["pressed_key"])

episode = episode_io.load_episode("episode_0001_cbc371da.pkls.zst")   # everything at once
```

`python episode_io.py FILE` prints a summary of a recording.

### Interrupted recordings

The recorder writes to `<name>.tmp` and renames the file when the episode ends. A file still ending in `.tmp` was interrupted by a crash, a power cut or a killed process; everything up to the last flush (at most a few seconds before) is readable. The importer skips such files. Finish them first:

```bash
python episode_io.py --recover path/to/episode_0003_xxxx.pkls.zst.tmp
```

The importer also reads the earlier formats: version 1 (`*.pkl.pbz2`, one pickle per recording session, recorder 0.1) and version 2 (`*.pkl.pbz2`, one pickle per episode, recorder 0.2).

## Processed output

The importer reads everything under `data_main/`. The participant folder name is taken as the participant ID; if a recording holds a different ID, the folder's is used and the recording's is kept in `session.json` as `participant_id_in_recording`. Each episode becomes one folder:

```
processed_data/<participant>/<session_id>/
    observations.npy    (steps + 1, 130, 110, 3) uint8, the agent's pixel view of every state
    transitions.npz     per step: action, reward, done, timestamp, delta_time,
                        episode_idx, input_source, player_chosen, pressed_key, step_rng
    validation.jsonl    one verdict per judged action (see validation.md)
    issues.jsonl        invalid transitions and actions without a rule
    session.json        versions, environment, timing, input sources, per-episode
                        endings and level timings, validation totals
    source.pkls.zst     an unchanged copy of the recording
processed_data/<participant>/player.json    totals for the participant
reports/                                     dataset reports, starting with summary.md
```

Transition `t` goes from `observations[t]` to `observations[t+1]`. `player_chosen` is false for the recorder's automatic steps.

Options:

```bash
python import_sessions.py --skip-existing         # only import new recordings
python import_sessions.py --overwrite             # import everything again
python import_sessions.py --validation-only       # rerun validation and summaries, without rendering
python import_sessions.py --revalidate SESSION    # rerun validation for one processed folder
python dataset_reports.py                         # rebuild reports/ only (no JAX needed)
```
