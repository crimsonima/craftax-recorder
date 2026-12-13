<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/replay-dark.gif">
    <img src="docs/media/replay-light.gif" width="720" alt="A recorded Craftax game replayed next to the validator's verdict for each key press. Most presses change the game; two presses of the space bar on stone change nothing because the player has no pickaxe yet.">
  </picture>
</p>

# Craftax recorder and validator

A recorder for human play of [Craftax](https://github.com/MichaelTMatthews/Craftax) that keeps the full game state behind every key press, and a validator that checks each press against the game's own rules to decide whether it changed anything.

I built it to study ineffective actions in inverse dynamics models. Eleven players recorded 45.8 hours of play with it, and the validator judged 618,718 of their presses: **15.2% changed nothing**, from 4.5% to 33.8% depending on the player.

**[Project page with an interactive replay](https://crimsonima.github.io/craftax/)**  
[Player handbook](https://github.com/crimsonima/Craftax-Player-Guide), the guide the study's players followed

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25127092.svg)](https://doi.org/10.5281/zenodo.25127092)

## Try it

The repository includes three complete games I recorded myself, in `data_main/`.

```bash
git clone https://github.com/crimsonima/craftax-recorder
cd craftax-recorder
pip install -r requirements.txt
python import_sessions.py    # render, validate and report: about 6 minutes and 2 GB for the three games
python craftax_viewer.py     # choose "Browse sessions" and select the processed_data folder
```

The importer's summary is in `reports/summary.md`. To turn a game into a video, with presses that had no effect captioned in red:

```bash
python render_session_video.py processed_data/P000/<session> --color_effect --show_key
python render_session_video.py processed_data/P000/<session> --view human --start 0 --end 600
```

The first command uses the model's 110 × 130 view scaled up; `--view human` re-renders the 704 × 832 view the player saw. The viewer's "Export video" button runs the same script. You need Python 3.10 or newer; the viewer uses Tk, which some Linux distributions package separately (`sudo apt install python3-tk` on Debian and Ubuntu).

To record your own games:

```bash
python craftax_recorder.py
```

The recorder asks for a participant ID (for example `P001`), opens the game, and saves each episode to `recordings/<ID>/session_<time>_<id>/`. To import your games, copy the participant folder into `data_main/`. The controls are in the [handbook](https://github.com/crimsonima/Craftax-Player-Guide/blob/main/docs/controls.md).

## What is in the repository

| File | What it does |
| --- | --- |
| `craftax_recorder.py` | The recorder. Every key press is one game step, saved with the key, the action, timing, the full engine state after the step and the random key the game used, so any step can be replayed exactly. Episodes stream to disk in a background thread, so a crash loses at most a few seconds of play. |
| `episode_io.py` | Reads and writes the episode files, and finishes interrupted ones: `python episode_io.py --recover FILE.tmp`. |
| `import_sessions.py` | Imports recordings: renders the agent's 110 × 130 pixel view for every state, writes the transitions, runs the validator, checks that each stored step agrees with the game's logic, and builds the reports. |
| `validation.py` | The validator: one rule for each of the 42 actions other than no-op. |
| `dataset_reports.py` | Dataset reports: players, episodes, time to reach each level, achievements and every issue found. Runs at the end of each import, or on its own without JAX. |
| `craftax_viewer.py` | Steps through a processed game with the transition and the validator's verdict side by side, and jumps to the next press with no effect. |
| `render_session_video.py` | Renders a processed game, or any stretch of it, to an MP4 with each action captioned, from the model's view or the player's. |
| `data_main/P000/` | Three sample games, each played to the end. |

<p align="center"><img src="docs/media/viewer.png" width="720" alt="The viewer window at a press of the space bar on stone. The validation panel shows effective false, outcome missing_required_pickaxe, pickaxe level 0 and the map unchanged."></p>

## How a press is judged

There is no general "something changed" test. Each action has its own rule, which looks only at the parts of the state that action can change, together with what is needed to interpret them. If none of the action's possible outcomes happened, the press had no effect, and the rule names why in an outcome such as `missing_required_pickaxe` or `water_already_full_no_effect`. A change somewhere else, such as a cow wandering past, cannot make a press look effective.

No effect does not mean a mistake. Searching grass for a sapling succeeds one time in ten, so most searches leave no trace.

The rules contain no learned component and no thresholds. Where the state alone cannot settle a case, they use the game's own logic functions; combat, for example, is judged from the state before the press with the game's damage formula. The rules, their families and the outcome names are in [docs/validation.md](docs/validation.md).

## Output

For every recorded episode the importer writes `processed_data/<participant>/<session>/`:

| File | Contents |
| --- | --- |
| `observations.npy` | Agent-view frames, `(steps + 1, 130, 110, 3)` uint8 |
| `transitions.npz` | Per step: action, reward, done, timestamp, time since the previous press, input source, whether the player chose it, the key, and the random key |
| `validation.jsonl` | Per judged press: `effective`, `valid`, the outcome and the evidence the rule used |
| `issues.jsonl` | Every transition the importer could not explain |
| `session.json` | Versions, timings, how each episode ended, when each level was reached, and validation totals |
| `source.pkls.zst` | A copy of the original recording |

The recording format and the output files are described in [docs/file-format.md](docs/file-format.md).

## Cite

If you use the recorder, the validator or the sample games, please cite the software, archived on Zenodo as [10.5281/zenodo.25127092](https://doi.org/10.5281/zenodo.25127092). GitHub's "Cite this repository" button gives the same entry from [CITATION.cff](CITATION.cff). A paper on the study is in preparation.

```bibtex
@software{hadavi_craftax_recorder_2026,
  author  = {Hadavi, Nima},
  title   = {Craftax recorder and validator},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.25127092},
  url     = {https://github.com/crimsonima/craftax-recorder}
}
```

Please also cite Craftax:

```bibtex
@inproceedings{matthews2024craftax,
  author    = {Michael Matthews and Michael Beukman and Benjamin Ellis and Mikayel Samvelyan and Matthew Jackson and Samuel Coward and Jakob Foerster},
  title     = {Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning},
  booktitle = {International Conference on Machine Learning ({ICML})},
  year      = {2024}
}
```

## Licence

The code is under the [MIT licence](LICENSE). The sample games in `data_main/` are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Craftax itself is MIT-licensed by Michael Matthews.

Recordings are pickle streams, and loading a pickle can run code: only open recordings from people you trust.
