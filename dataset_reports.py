"""
Dataset-wide reports for processed Craftax recordings.

Reads every processed_data/<participant>/<session>/session.json (and
issues.jsonl) written by import_sessions.py and writes to reports/:

    summary.md           overview: players, level timings, wins, issues
    players.csv          one row per participant
    episodes.csv         one row per episode (progress, timings, end)
    level_progress.csv   per level: how many episodes reach it, and how fast
    level_progress_by_player.csv
    achievements.csv     share of episodes unlocking each achievement
    issues.csv           every invalid transition and unhandled action
    id_corrections.csv   recordings whose participant ID came from the folder

import_sessions.py runs this at the end of every import. Run it on its own
(fast, no JAX needed) to rebuild the reports:

    python dataset_reports.py

Definitions
-----------
Level: Craftax's internal floor index, as in the recorder's max_player_level:
0 Overworld, 1 Dungeon, 2 Gnomish Mines, 3 Sewers, 4 Vault, 5 Troll Mines,
6 Fire Realm, 7 Ice Realm, 8 Graveyard. Finishing the game (defeating the
Necromancer) counts as one more milestone after level 8.

Steps: game steps, i.e. actions including the recorder's automatic NOOPs
while sleeping/resting (sleeping takes game time).

Active time: time between actions, each gap counted up to 5 seconds, so
breaks do not count as play.

Skill index (par ratio): for every milestone (each level, and finishing), the
"par" is the median number of steps that episodes in this dataset needed to
get from the previous milestone to it. A player's skill index is

    sum of par over all milestones reached in all their episodes
    ---------------------------------------------------------------
          all steps they spent, in all their episodes

It is progress per step, measured in par: 1.0 means every level was reached
as fast as the median episode reached it AND no steps were spent without
progress. Steps spent wandering, dying early or stopping lower it, so most
players score below 1; compare players with each other. It rewards
progressing far with few steps. It is relative to the current dataset, so
values shift as data is added, and it is unreliable for players with few
milestones (see skill_milestones).

God-mode episodes are excluded from timings, skill and achievement
statistics, and counted separately.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FLOOR_NAMES = [
    "Overworld", "Dungeon", "Gnomish Mines", "Sewers", "Vault",
    "Troll Mines", "Fire Realm", "Ice Realm", "Graveyard",
]
MILESTONES = [str(level) for level in range(1, len(FLOOR_NAMES))] + ["finish"]

ACHIEVEMENT_COUNT = 67  # Craftax 1.6.1


# =============================================================================
# Helpers
# =============================================================================


def milestone_name(milestone: str) -> str:
    return "Finished the game" if milestone == "finish" else f"{milestone} {FLOOR_NAMES[int(milestone)]}"




def mean(values):
    return statistics.fmean(values) if values else None


def median(values):
    return float(statistics.median(values)) if values else None


def fmt(value, digits=1, empty="–"):
    if value is None:
        return empty
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def crafter_score(success_rates_percent: list[float]) -> float | None:
    """Crafter/Craftax score: geometric mean of (1 + success rate %) minus 1."""
    if not success_rates_percent:
        return None
    return math.exp(statistics.fmean(math.log(1 + rate) for rate in success_rates_percent)) - 1


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0].keys()) if rows else ["empty"])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def markdown_table(headers: list[str], rows: list[list[Any]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(headers) - 1)
    marks = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(marks) + " |"]
    lines += ["| " + " | ".join(fmt(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


# =============================================================================
# Loading
# =============================================================================


def load_sessions(processed_dir: Path) -> list[dict[str, Any]]:
    sessions = []
    for summary_path in sorted(processed_dir.glob("*/*/session.json")):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        issues = []
        issues_path = summary_path.parent / "issues.jsonl"
        if issues_path.exists():
            for line in issues_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    issues.append(json.loads(line))
        sessions.append(
            {
                "folder": summary_path.parent,
                "relative_folder": summary_path.parent.relative_to(processed_dir.parent).as_posix(),
                "summary": summary,
                "issues": issues,
                "has_issue_file": issues_path.exists(),
            }
        )
    return sessions


def episode_rows(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for session in sessions:
        summary = session["summary"]
        per_episode_file = summary.get("episode_index") is not None
        issue_counts = Counter((issue.get("episode_idx"), issue["kind"]) for issue in session["issues"])

        for episode in summary.get("episodes", {}).get("per_episode", []):
            if not episode.get("num_actions"):
                continue  # empty reset "episode" at the end of a v1 session
            has_progress = "first_reach_steps" in episode
            reach_steps = episode.get("first_reach_steps", {})
            reach_seconds = episode.get("first_reach_active_seconds", {})
            max_level = episode.get("max_player_level")
            finished = bool(episode.get("finished_game"))
            god_mode = bool(episode.get("god_mode", summary.get("environment", {}).get("god_mode")))

            row = {
                "participant_id": summary.get("participant_id"),
                "recording_session_id": summary.get("recording_session_id") or summary.get("session_id"),
                "session_id": summary.get("session_id"),
                "episode": summary.get("episode_index") if per_episode_file else episode["episode_idx"] + 1,
                "episode_idx_in_file": episode["episode_idx"],
                "started_utc": summary.get("recording", {}).get("recording_started_utc"),
                "source_format": summary.get("source", {}).get("source_format"),
                "original_file": summary.get("source", {}).get("original_relative_path"),
                "processed_folder": session["relative_folder"],
                "god_mode": god_mode,
                "steps": episode["num_actions"],
                "active_minutes": (
                    round(episode["active_seconds"] / 60, 2) if "active_seconds" in episode else None
                ),
                "max_level": max_level,
                "deepest_floor": FLOOR_NAMES[max_level] if max_level is not None else None,
                "finished_game": finished,
                "end_reason": episode.get("end_reason", "unknown (re-import)"),
                "end_reason_exact": episode.get("end_reason_exact"),
                "achievements_unlocked": len(episode.get("achievements", [])) if has_progress else None,
                "invalid_transitions": issue_counts[(episode["episode_idx"], "invalid")],
                "unhandled_actions": issue_counts[(episode["episode_idx"], "unhandled")],
                "validated": session["has_issue_file"],
                "has_progress_data": has_progress,
                "_achievements": episode.get("achievements", []),
                "_reach_steps": reach_steps,
            }
            for milestone in MILESTONES:
                row[f"steps_to_{milestone}"] = reach_steps.get(milestone)
                seconds = reach_seconds.get(milestone)
                row[f"active_min_to_{milestone}"] = round(seconds / 60, 2) if seconds is not None else None
            rows.append(row)
    return rows


# =============================================================================
# Statistics
# =============================================================================


def milestone_costs(episode: dict[str, Any]) -> dict[str, int]:
    """Steps from the previous milestone to each milestone the episode reached."""
    reach = episode["_reach_steps"]
    costs, previous = {}, 0
    for milestone in MILESTONES:
        if milestone not in reach:
            break
        costs[milestone] = reach[milestone] - previous
        previous = reach[milestone]
    return costs


def level_progress(episodes: list[dict[str, Any]], participant: str | None = None) -> list[dict[str, Any]]:
    pool = [
        e for e in episodes
        if e["has_progress_data"] and not e["god_mode"] and (participant is None or e["participant_id"] == participant)
    ]
    rows = []
    for milestone in MILESTONES:
        reached = [e for e in pool if e[f"steps_to_{milestone}"] is not None]
        steps = [e[f"steps_to_{milestone}"] for e in reached]
        minutes = [e[f"active_min_to_{milestone}"] for e in reached if e[f"active_min_to_{milestone}"] is not None]
        segment = [milestone_costs(e)[milestone] for e in reached]
        rows.append(
            {
                "milestone": milestone_name(milestone),
                "episodes_reached": len(reached),
                "reach_rate_pct": round(100 * len(reached) / len(pool), 1) if pool else None,
                "players_reached": len({e["participant_id"] for e in reached}),
                "mean_steps": round(mean(steps), 1) if steps else None,
                "median_steps": median(steps),
                "fastest_steps": min(steps) if steps else None,
                "mean_active_min": round(mean(minutes), 2) if minutes else None,
                "median_active_min": round(median(minutes), 2) if minutes else None,
                "par_steps_from_previous": median(segment),
                "_key": milestone,
            }
        )
    return rows


def skill_indices(episodes: list[dict[str, Any]], progress_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    par = {row["_key"]: row["par_steps_from_previous"] for row in progress_rows}
    by_player: dict[str, dict[str, Any]] = defaultdict(lambda: {"par": 0.0, "steps": 0, "milestones": 0})
    for e in episodes:
        if e["god_mode"] or not e["has_progress_data"]:
            continue
        player = by_player[e["participant_id"]]
        player["steps"] += e["steps"]
        for milestone in milestone_costs(e):
            if par.get(milestone) is not None:
                player["par"] += par[milestone]
                player["milestones"] += 1
    return {
        participant: {
            "skill_index": round(values["par"] / values["steps"], 3) if values["steps"] else None,
            "skill_milestones": values["milestones"],
        }
        for participant, values in by_player.items()
    }


def achievement_rates(episodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    pool = [e for e in episodes if e["has_progress_data"] and not e["god_mode"]]
    try:
        from craftax.craftax.constants import Achievement

        names = [a.name for a in Achievement]
    except Exception:  # craftax not installed: use the achievements seen
        names = sorted({name for e in pool for name in e["_achievements"]})
    counts = Counter(name for e in pool for name in set(e["_achievements"]))
    rows = [
        {
            "achievement": name,
            "episodes_unlocked": counts[name],
            "success_rate_pct": round(100 * counts[name] / len(pool), 2) if pool else None,
        }
        for name in names
    ]
    score = crafter_score([row["success_rate_pct"] for row in rows]) if pool else None
    return rows, score


# =============================================================================
# Reports
# =============================================================================


def build_reports(processed_dir: Path, report_dir: Path, quiet: bool = False) -> Path:
    processed_dir = Path(processed_dir)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(processed_dir)
    episodes = episode_rows(sessions)
    real = [e for e in episodes if not e["god_mode"]]
    participants = sorted({e["participant_id"] for e in episodes})

    progress = level_progress(episodes)
    skills = skill_indices(episodes, progress)
    achievement_rows, overall_score = achievement_rates(episodes)

    # ---- players ---------------------------------------------------------
    players = []
    for participant in participants:
        mine = [e for e in episodes if e["participant_id"] == participant]
        mine_real = [e for e in mine if not e["god_mode"]]
        my_sessions = [s for s in sessions if s["summary"].get("participant_id") == participant]
        validation = [s["summary"].get("validation", {}) for s in my_sessions]
        effective = sum(v.get("num_effective_actions", 0) or 0 for v in validation)
        ineffective = sum(v.get("num_ineffective_actions", 0) or 0 for v in validation)
        _, player_score = achievement_rates(mine_real)
        deepest = max((e["max_level"] for e in mine_real if e["max_level"] is not None), default=None)
        players.append(
            {
                "participant_id": participant,
                "recording_sessions": len({e["recording_session_id"] for e in mine}),
                "episodes": len(mine_real),
                "god_mode_episodes": len(mine) - len(mine_real),
                "total_steps": sum(e["steps"] for e in mine_real),
                "active_hours": round(sum(e["active_minutes"] or 0 for e in mine_real) / 60, 2),
                "median_episode_steps": median([e["steps"] for e in mine_real]),
                "deepest_level": deepest,
                "deepest_floor": FLOOR_NAMES[deepest] if deepest is not None else None,
                "episodes_level_5_plus": sum((e["max_level"] or 0) >= 5 for e in mine_real),
                "wins": sum(e["finished_game"] for e in mine_real),
                "skill_index": skills.get(participant, {}).get("skill_index"),
                "skill_milestones": skills.get(participant, {}).get("skill_milestones", 0),
                "craftax_score": round(player_score, 2) if player_score is not None else None,
                "ineffective_action_pct": (
                    round(100 * ineffective / (effective + ineffective), 1) if effective + ineffective else None
                ),
                "invalid_transitions": sum(e["invalid_transitions"] for e in mine),
                "unhandled_actions": sum(e["unhandled_actions"] for e in mine),
                "files_with_corrected_id": sum(
                    bool(s["summary"].get("participant_id_corrected")) for s in my_sessions
                ),
            }
        )

    # ---- issues and ID corrections ----------------------------------------
    issues = []
    for session in sessions:
        summary = session["summary"]
        for issue in session["issues"]:
            issues.append(
                {
                    "participant_id": summary.get("participant_id"),
                    "processed_folder": session["relative_folder"],
                    "episode": summary.get("episode_index")
                    if summary.get("episode_index") is not None
                    else (issue.get("episode_idx") or 0) + 1,
                    "transition_idx": issue["transition_idx"],
                    "episode_step": issue.get("episode_step"),
                    "kind": issue["kind"],
                    "action_name": issue.get("action_name"),
                    "outcome": issue.get("outcome"),
                    "status": issue.get("status"),
                    "details": json.dumps(issue.get("details"), ensure_ascii=False),
                    "session_id": summary.get("session_id"),
                    "original_file": summary.get("source", {}).get("original_relative_path"),
                }
            )
    issues.sort(key=lambda r: (r["participant_id"] or "", r["processed_folder"], r["transition_idx"]))

    corrections = [
        {
            "participant_id": s["summary"].get("participant_id"),
            "participant_id_in_recording": s["summary"].get("participant_id_in_recording"),
            "session_id": s["summary"].get("session_id"),
            "original_file": s["summary"].get("source", {}).get("original_relative_path"),
            "processed_folder": s["relative_folder"],
        }
        for s in sessions
        if s["summary"].get("participant_id_corrected")
    ]

    # ---- CSV files -------------------------------------------------------
    public = lambda rows: [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
    episode_fields = [k for k in (episodes[0] if episodes else {}) if not k.startswith("_")]
    write_csv(report_dir / "episodes.csv", public(episodes), episode_fields or None)
    write_csv(report_dir / "players.csv", players)
    write_csv(report_dir / "level_progress.csv", public(progress))
    write_csv(
        report_dir / "level_progress_by_player.csv",
        [
            {"participant_id": participant, **row}
            for participant in participants
            for row in public(level_progress(episodes, participant))
            if row["episodes_reached"]
        ],
    )
    write_csv(report_dir / "achievements.csv", achievement_rows)
    write_csv(
        report_dir / "issues.csv",
        issues,
        ["participant_id", "processed_folder", "episode", "transition_idx", "episode_step", "kind",
         "action_name", "outcome", "status", "details", "session_id", "original_file"],
    )
    write_csv(
        report_dir / "id_corrections.csv",
        corrections,
        ["participant_id", "participant_id_in_recording", "session_id", "original_file", "processed_folder"],
    )

    # ---- summary.md -------------------------------------------------------
    wins = [e for e in real if e["finished_game"]]
    needs_reimport = sum(not e["has_progress_data"] for e in episodes)
    not_validated = sum(not s["has_issue_file"] for s in sessions)
    end_reasons = Counter(e["end_reason"] for e in real)
    depth = Counter(e["max_level"] for e in real)

    md = ["# Craftax dataset summary", ""]
    md += [
        f"- **Participants:** {len(participants)}  ·  **recording sessions:** "
        f"{len({e['recording_session_id'] for e in episodes})}  ·  **episodes:** {len(real)}"
        + (f" (+{len(episodes) - len(real)} god-mode, excluded)" if len(episodes) > len(real) else ""),
        f"- **Steps:** {sum(e['steps'] for e in real):,}  ·  **active play time:** "
        f"{sum(e['active_minutes'] or 0 for e in real) / 60:,.1f} h  ·  "
        f"**median episode:** {fmt(median([e['steps'] for e in real]))} steps",
        f"- **Episode endings:** " + ", ".join(f"{k} {v}" for k, v in end_reasons.most_common()),
        f"- **Games finished:** {len(wins)}  ·  **episodes reaching level 5+:** "
        f"{sum((e['max_level'] or 0) >= 5 for e in real)}",
        f"- **Craftax score** (geometric mean of achievement success rates): {fmt(overall_score, 2)}",
        f"- **Invalid transitions:** {sum(r['kind'] == 'invalid' for r in issues):,}  ·  "
        f"**unhandled actions:** {sum(r['kind'] == 'unhandled' for r in issues):,}  ·  "
        f"**participant IDs taken from folders:** {len(corrections)} file(s)",
    ]
    if needs_reimport or not_validated:
        md.append(
            f"- ⚠️ {needs_reimport} episode(s) were processed by an older importer (no level timings or "
            f"endings) and {not_validated} session(s) have no issues file: re-import with "
            "`python import_sessions.py --overwrite`."
        )

    md += ["", "## Players", ""]
    md.append(
        markdown_table(
            ["Participant", "Episodes", "Active h", "Deepest floor", "Wins", "Level 5+",
             "Skill index", "Craftax score", "Ineffective %", "Issues"],
            [
                [p["participant_id"], p["episodes"], p["active_hours"],
                 f"{p['deepest_level']} {p['deepest_floor']}" if p["deepest_floor"] else None,
                 p["wins"], p["episodes_level_5_plus"], p["skill_index"],
                 p["craftax_score"], p["ineffective_action_pct"],
                 p["invalid_transitions"] + p["unhandled_actions"]]
                for p in sorted(players, key=lambda p: -(p["skill_index"] or 0))
            ],
            "lrrlrrrrrr",
        )
    )
    md += [
        "",
        "Sorted by **skill index**: progress per step, in units of the dataset's median pace "
        "(1.0 = every level reached at the median pace with no steps wasted; most players score "
        "below 1; higher is better). Compare players with each other, and treat it with caution "
        "for players with few levels reached (`skill_milestones` in players.csv). Definition: "
        "`dataset_reports.py`.",
    ]

    md += ["", "## Time to reach each level", "",
           "Counted from the start of the episode, over episodes that reached the level.", ""]
    md.append(
        markdown_table(
            ["Milestone", "Episodes", "% of episodes", "Players", "Mean steps", "Median steps",
             "Mean active min", "Median active min", "Par (steps from previous)"],
            [
                [r["milestone"], r["episodes_reached"], r["reach_rate_pct"], r["players_reached"],
                 r["mean_steps"], r["median_steps"], r["mean_active_min"], r["median_active_min"],
                 r["par_steps_from_previous"]]
                for r in progress
            ],
        )
    )

    md += ["", "## Deepest floor reached", ""]
    md.append(
        markdown_table(
            ["Floor", "Episodes"],
            [[f"{level} {FLOOR_NAMES[level]}", depth.get(level, 0)] for level in range(len(FLOOR_NAMES))],
        )
    )

    md += ["", "## Games finished (Necromancer defeated)", ""]
    if wins:
        md.append(
            markdown_table(
                ["Participant", "Episode", "Steps", "Active min", "Processed folder"],
                [[e["participant_id"], e["episode"], e["steps_to_finish"], e["active_min_to_finish"],
                  e["processed_folder"]] for e in wins],
                "lrrrl",
            )
        )
    else:
        md.append("None yet.")

    md += ["", "## Invalid transitions and unhandled actions", ""]
    if issues:
        by_player = Counter((r["participant_id"], r["kind"]) for r in issues)
        md.append(
            markdown_table(
                ["Participant", "Invalid", "Unhandled"],
                [[p, by_player[(p, "invalid")], by_player[(p, "unhandled")]]
                 for p in sorted({r["participant_id"] for r in issues})],
            )
        )
        md += ["", "Most common outcomes:", ""]
        md.append(
            markdown_table(
                ["Kind", "Action", "Outcome", "Count"],
                [[kind, action, outcome, count] for (kind, action, outcome), count in
                 Counter((r["kind"], r["action_name"], r["outcome"]) for r in issues).most_common(15)],
                "lllr",
            )
        )
        md.append(
            "\nEvery case is in **`issues.csv`**, with its processed folder and `transition_idx`: open "
            "the folder in the viewer and enter the index under *Jump to transition*."
        )
    else:
        md.append("None.")

    if corrections:
        md += ["", "## Participant IDs taken from folder names", ""]
        md.append(
            markdown_table(
                ["Folder ID (used)", "ID in recording", "Files"],
                [[a, b, n] for (a, b), n in Counter(
                    (c["participant_id"], c["participant_id_in_recording"]) for c in corrections).items()],
                "llr",
            )
        )
        md.append("\nDetails: `id_corrections.csv`.")

    md += ["", "## Files", "",
           "`players.csv`, `episodes.csv`, `level_progress.csv`, "
           "`level_progress_by_player.csv`, `achievements.csv`, `issues.csv`, `id_corrections.csv`."]
    (report_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    if not quiet:
        print()
        print(f"{'Participant':<14}{'Episodes':>9}{'Active h':>10}{'Deepest':>9}{'Wins':>6}"
              f"{'Skill':>8}{'Issues':>8}")
        for p in sorted(players, key=lambda p: -(p["skill_index"] or 0)):
            print(f"{p['participant_id']:<14}{p['episodes']:>9}{p['active_hours']:>10.1f}"
                  f"{fmt(p['deepest_level']):>9}{p['wins']:>6}"
                  f"{fmt(p['skill_index'], 2):>8}{p['invalid_transitions'] + p['unhandled_actions']:>8}")
        print()
    return report_dir


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    processed = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "processed_data"
    reports = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "reports"
    print(f"Reports written to {build_reports(processed, reports)}")
