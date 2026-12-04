"""Cross-corpus transfer on explicit shared account-day features."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from .common import new_directory, read_json, rows_csv, rows_jsonl, stable_seed, write_csv, write_json
from .features import BASE_NAMES, build

SHARED = ("events", "offhours", "volume")
NORMALIZED = ("org", "day", "actor", "kind", *SHARED, "label")


def normalized_synth(corpus, output):
    data = build(corpus)
    labels = {(x["org_id"], x["day"], x["actor_id"]) for x in data.incidents
              if x["outcome"] == "success" and (x["state_changed"] or x["exposed_records"])}
    cols = [BASE_NAMES.index(name) for name in ("event_count", "offhours", "rows")]
    rows = []
    for index, info in enumerate(data.rows):
        vals = [round(float(x)) for x in np.expm1(data.tabular[index, cols])]
        rows.append({**{key: info[key] for key in ("org", "day", "actor", "kind")},
                     **dict(zip(SHARED, vals)),
                     "label": int((info["org"], info["day"], info["actor"]) in labels)})
    write_csv(output, rows, NORMALIZED)


def normalize_events(event_file, field_spec, labels_file, output):
    """Normalize local published data with an explicit source-field mapping.

    Input labels use org/day/actor/kind/label columns and cover clean and
    positive rows. Unlabeled rows are carried with a blank label.
    """
    mapping = read_json(field_spec)
    required = {"org", "day", "actor", "kind", "offhours", "volume"}
    if set(mapping) != required:
        raise ValueError(f"Field mapping must provide {sorted(required)}")
    labels = {}
    for row in rows_csv(labels_file):
        key = tuple(row[k] for k in ("org", "day", "actor", "kind"))
        if key in labels or row["label"] not in {"0", "1"}:
            raise ValueError("Explicit labels must be unique and use 0 or 1")
        labels[key] = row["label"]
    totals = defaultdict(lambda: [0, 0, 0])
    records = rows_jsonl(event_file) if Path(event_file).suffix.lower() == ".jsonl" else rows_csv(event_file)
    for item in records:
        subset = {name: str(item[field]) for name, field in mapping.items()}
        key = tuple(subset[k] for k in ("org", "day", "actor", "kind"))
        values = totals[key]
        offhours, volume = int(subset["offhours"]), int(subset["volume"])
        if offhours not in (0, 1) or volume < 0:
            raise ValueError("Each offhours value must be 0/1 and volume must be nonnegative.")
        values[0] += 1
        values[1] += offhours
        values[2] += volume
    values = (
        {**dict(zip(("org", "day", "actor", "kind"), key)), **dict(zip(SHARED, val)),
         "label": labels.get(key, "")} for key, val in sorted(totals.items())
    )
    write_csv(output, values, NORMALIZED)


def _read_input(path, kind):
    groups = defaultdict(list)
    seen = set()
    for row in rows_csv(path):
        if set(NORMALIZED) - row.keys():
            raise ValueError(f"Expected normalized columns {NORMALIZED}")
        if row["label"] == "" or (kind and row["kind"] != kind):
            continue
        org, day, actor, row_kind = (row[x] for x in ("org", "day", "actor", "kind"))
        identity = org, day, actor, row_kind
        values = [float(row[name]) for name in SHARED]
        label = int(row["label"])
        if identity in seen or label not in {0, 1} or not np.isfinite(values).all() or min(values) < 0:
            raise ValueError(f"Invalid or duplicate normalized record in {Path(path).name}")
        seen.add(identity)
        groups[org].append((int(day), actor, label, values))
    train, test = [], []
    for org, records in sorted(groups.items()):
        days = sorted({record[0] for record in records})
        if len(days) < 3:
            continue
        split = days[min(len(days) - 1, max(1, int(.6 * len(days))))]
        train.extend((org, *record) for record in records if record[0] < split and record[2] == 0)
        test.extend((org, *record) for record in records if record[0] >= split)
    if len(train) < 20 or not test:
        raise ValueError(f"{Path(path).name} needs at least 20 clean training rows and an eligible test suffix")
    return train, test


def matrix(inputs, destination, kind=None, budget=10, seed=84):
    if len(inputs) < 2:
        raise ValueError("Supply at least two independently sourced normalized datasets.")
    if budget < 1:
        raise ValueError("Budget must be positive.")
    data = {name: _read_input(path, kind) for name, path in inputs.items()}
    rows = []
    for source, (train, _) in data.items():
        x = np.log1p(np.asarray([row[-1] for row in train]))
        model = IsolationForest(n_estimators=80, random_state=seed, n_jobs=1).fit(x)
        for target, (_, test) in data.items():
            x_test = np.log1p(np.asarray([row[-1] for row in test]))
            actual = np.asarray([row[-2] for row in test])
            score = -model.score_samples(x_test)
            by_day = defaultdict(list)
            for i, (org, day, *_rest) in enumerate(test):
                by_day[(org, day)].append(i)
            chosen = [i for (org, day), ids in by_day.items() for i in sorted(
                ids, key=lambda idx: (-score[idx], stable_seed("review-queue", org, day, test[idx][2])))[:budget]]
            positives = int(actual.sum())
            rows.append({"train": source, "test": target, "kind": kind or "all", "budget": budget,
                         "train_benign_days": len(train), "test_days": len(test), "positive_days": positives,
                         "recall_at_budget": float(actual[chosen].sum() / positives) if positives else None,
                         "average_precision": float(average_precision_score(actual, score)) if positives else None})
    within = {row["test"]: row["recall_at_budget"] for row in rows if row["train"] == row["test"]}
    for row in rows:
        base, score = within[row["test"]], row["recall_at_budget"]
        row["recall_gap_vs_within"] = base - score if base is not None and score is not None else None
    with new_directory(destination) as root:
        write_csv(root / "transfer_matrix.csv", rows)
        write_json(root / "transfer_protocol.json", {"shared_features": SHARED, "budget": budget,
                                                     "split": "within-organization chronological 60/40",
                                                     "normalization": "explicit source map; verify units across corpora",
                                                     "train_labels": "explicit benign rows only"})
    return rows
