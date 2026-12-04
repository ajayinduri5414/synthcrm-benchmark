"""Blind practitioner packet generation and aggregate-only validation."""

from collections import defaultdict
from pathlib import Path
import itertools
import secrets

import numpy as np

from .audit import corpus_paths
from .common import new_directory, read_json, rows_csv, rows_jsonl, stable_seed, write_csv, write_json
from .features import aggregate, project


def _sessions(root):
    sessions = defaultdict(list)
    for org, public, _, _ in corpus_paths(root):
        actors = {row["actor_id"]: row for row in rows_csv(public / "actors.csv")}
        for raw in rows_jsonl(public / "audit.jsonl"):
            event = project(raw, "native")
            principal = event["actor_id"]
            actor = actors[principal]
            key = (org, event["day"], principal)
            sessions[key].append({"minute_utc": event["minute"], "account_role": actor["role"],
                                  "account_type": actor["kind"], "action": event["action"],
                                  "object_type": event["entity_type"], "channel": event["source"],
                                  "result": event["outcome"], "records": event["row_count"]})
    return sessions


def pack(full, ablated, destination, pairs, seed):
    if pairs < 1:
        raise ValueError("Choose a positive number of pairs.")
    left, right = _sessions(full), _sessions(ablated)
    candidates = sorted(key for key in left.keys() & right.keys() if left[key] != right[key])
    if len(candidates) < pairs:
        raise ValueError(f"Found {len(candidates)} distinct paired sessions, fewer than {pairs} requested.")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), replace=False, size=pairs)
    # This salt protects the assignment from reconstruction from the public seed.
    salt = secrets.randbits(64)
    figures, labels, survey = [], [], []
    for number, index in enumerate(chosen):
        key = candidates[index]
        pair_id = f"pair-{number + 1:03d}"
        left_first = bool(stable_seed(salt, pair_id) % 2)
        figures.append({"pair_id": pair_id, "A": left[key] if left_first else right[key],
                        "B": right[key] if left_first else left[key]})
        labels.append({"pair_id": pair_id, "full_side": "A" if left_first else "B",
                       "org": key[0], "day": key[1]})
        survey.append({"pair_id": pair_id, "rater_id": "", "preferred": "",
                       "rating_a": "", "rating_b": "", "comment": ""})
    with new_directory(destination) as root:
        share, private = root / "share", root / "private"
        share.mkdir()
        private.mkdir()
        write_json(share / "sessions.json", figures)
        write_csv(share / "responses.csv", survey)
        write_csv(private / "key.csv", labels)
        (share / "instructions.txt").write_text(
            "Use a study-assigned pseudonymous rater ID. For each pair, choose A or B as the more "
            "plausible account-day for the shown role and rate each session on a 1 (least plausible) "
            "to 5 (most plausible) scale. Consider timing, action mix, and workflow context. "
            "Optional comments should describe log characteristics. Return the completed CSV "
            "through the study organizer's chosen channel.\n", encoding="utf-8")


def score_study(key_path, responses, destination, draws=1000, seed=3141):
    key = {row["pair_id"]: row["full_side"] for row in rows_csv(key_path)}
    seen, by_rater, by_pair = set(), defaultdict(list), defaultdict(list)
    count, total_delta = 0, 0
    for path in responses:
        for row in rows_csv(path):
            identity = (row["rater_id"].strip(), row["pair_id"])
            if not identity[0] or identity[1] not in key or identity in seen:
                raise ValueError(f"Blank, unknown, or repeated rater/pair assignment: {identity}")
            seen.add(identity)
            preferred = row["preferred"].strip().upper()
            a, b = int(row["rating_a"]), int(row["rating_b"])
            if preferred not in {"A", "B"} or a not in range(1, 6) or b not in range(1, 6):
                raise ValueError(f"Invalid choice or score in {identity}")
            full_a = key[identity[1]] == "A"
            chosen = preferred == key[identity[1]]
            delta = a - b if full_a else b - a
            count += int(chosen)
            total_delta += delta
            by_rater[identity[0]].append((int(chosen), delta))
            by_pair[identity[1]].append(preferred)
    if not seen:
        raise ValueError("Supply completed practitioner responses.")
    draws = max(draws, 10)
    rng = np.random.default_rng(seed)
    grouped = [np.asarray(items) for _, items in sorted(by_rater.items())]
    resampled = np.stack([
        np.mean(np.concatenate([grouped[i] for i in rng.integers(len(grouped), size=len(grouped))]), axis=0)
        for _ in range(draws)
    ])
    distinct_pairs = list(itertools.chain.from_iterable(itertools.combinations(items, 2)
                                                       for items in by_pair.values()))
    ci = np.quantile(resampled, [.025, .975], axis=0)
    result = {
        "responses": len(seen), "raters": len(by_rater), "reviewed_pairs": len(by_pair),
        "full_preference_rate": count / len(seen),
        "full_preference_rater_bootstrap_ci": ci[:, 0].tolist(),
        "rating_full_minus_ablated": total_delta / len(seen),
        "rating_diff_rater_bootstrap_ci": ci[:, 1].tolist(),
        "pairwise_rater_agreement": sum(a == b for a, b in distinct_pairs) / len(distinct_pairs) if distinct_pairs else None,
        "rater_comparisons": len(distinct_pairs),
    }
    write_json(destination, result)
    return result


def _distance(left, right):
    keys = left.keys() | right.keys()
    return .5 * sum(abs(float(left.get(key, 0)) - float(right.get(key, 0))) for key in keys)


def compare_real(corpus, approved_aggregate_path, destination):
    observed = read_json(approved_aggregate_path)
    synthetic = aggregate(corpus)
    for field in ("action_distribution", "hour_distribution_utc"):
        if not isinstance(observed.get(field), dict):
            raise ValueError(f"Approved aggregate JSON must supply {field}")
        if any(not np.isfinite(float(x)) or not 0 <= float(x) <= 1 for x in observed[field].values()):
            raise ValueError(f"Expected probabilities for {field}")
        if abs(sum(float(x) for x in observed[field].values()) - 1.0) > 0.02:
            raise ValueError(f"Probabilities in {field} must total approximately one.")
    approved_mean = float(observed["events_per_active_account_day"])
    if not np.isfinite(approved_mean) or approved_mean <= 0:
        raise ValueError("events_per_active_account_day must be positive")
    approved_summary = {key: observed[key] for key in (
        "action_distribution", "hour_distribution_utc", "events_per_active_account_day")}
    result = {"synthetic": synthetic, "approved_reference_aggregates": approved_summary,
              "action_total_variation": _distance(synthetic["action_distribution"], observed["action_distribution"]),
              "hour_total_variation": _distance(synthetic["hour_distribution_utc"], observed["hour_distribution_utc"]),
              "events_per_active_account_day_difference": synthetic["events_per_active_account_day"] - approved_mean}
    write_json(destination, result)
    return result
