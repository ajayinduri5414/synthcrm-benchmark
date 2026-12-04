"""Fixed-budget incident metrics and organization-cluster uncertainty."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def rank(rows, score, eligible, k):
    accounts = defaultdict(list)
    for index in eligible:
        row = rows[index]
        accounts[(row["org"], row["day"])].append(index)
    return {
        key: sorted(indices, key=lambda i: (-score[i], rows[i]["tie_break"], rows[i]["actor"]))[:k]
        for key, indices in accounts.items()
    }


def completed(incident):
    if incident["outcome"] != "success":
        return False
    return bool(incident["exposed_records"] or incident["state_changed"] or incident["realized_cents"])


def ratio(n, d):
    return float(n / d) if d else None


def _burden(rows, incidents, selected, population):
    flagged = {(rows[i]["org"], rows[i]["day"], rows[i]["actor"]) for i in selected}
    positives = {(v["org_id"], v["day"], v["actor_id"]) for v in incidents}
    agent_positives = {(v["org_id"], v["day"], v["actor_id"]) for v in incidents
                       if v["actor_kind"] == "agent"}
    all_agent_accounts = {(rows[i]["org"], rows[i]["day"], rows[i]["actor"]) for i in population
                          if rows[i]["kind"] == "agent"}
    benign_agents = all_agent_accounts - agent_positives
    return (len(flagged & positives), len(flagged - positives),
            len(flagged & benign_agents), len(benign_agents))


def evaluate(data, score, eligible, incidents, budgets, slices=True, record_cost_cents=()):
    """Rank a single shared queue before subgroup analysis."""
    rows = data.rows
    test_keys = {(rows[i]["org"], rows[i]["day"], rows[i]["actor"]): i for i in eligible}
    incidents = [item for item in incidents
                 if (item["org_id"], item["day"], item["actor_id"]) in test_keys]
    successful = [item for item in incidents if completed(item)]
    truth = {(item["org_id"], item["day"], item["actor_id"]) for item in successful}
    true_indexes = {test_keys[key] for key in truth}
    binary = np.asarray([i in true_indexes for i in eligible], dtype=int)
    ap = float(average_precision_score(binary, score[eligible])) if binary.any() else None
    selections = {"all": successful}
    if slices:
        for field in ("fixture", "family", "stealth", "actor_kind"):
            for value in sorted({item[field] for item in successful}):
                selections[f"{field}:{value}"] = [item for item in successful if item[field] == value]
        selections["matched"] = [item for item in successful if item["matched"]]
        for kind in ("human", "agent"):
            selections[f"matched_{kind}"] = [item for item in successful
                                              if item["matched"] and item["actor_kind"] == kind]
        selections["agent_only_scenarios"] = [item for item in successful
                                              if not item["matched"] and item["actor_kind"] == "agent"]
    output, clusters = [], []
    for budget in budgets:
        tickets = rank(rows, score, eligible, budget)
        flagged_indexes = [i for vals in tickets.values() for i in vals]
        found_keys = {(rows[i]["org"], rows[i]["day"], rows[i]["actor"]) for i in flagged_indexes}
        detected, benign, benign_agent_alerts, benign_agent_days = _burden(rows, incidents,
                                                                          flagged_indexes, eligible)
        for group, values in selections.items():
            found = [item for item in values if (item["org_id"], item["day"], item["actor_id"]) in found_keys]
            total_cash = sum(item["realized_cents"] for item in values)
            caught_cash = sum(item["realized_cents"] for item in found)
            total_records = {record for item in values for record in item["exposed_records"]}
            caught_records = {record for item in found for record in item["exposed_records"]}
            row = {
                "slice": group, "budget": budget, "incidents": len(values), "detected": len(found),
                "incident_recall": ratio(len(found), len(values)), "average_precision": ap if group == "all" else None,
                "precision_at_budget": ratio(len(found_keys & truth), len(flagged_indexes)) if group == "all" else None,
                "cash_cents": total_cash, "detected_cash_cents": caught_cash,
                "cash_weighted_recall": ratio(caught_cash, total_cash),
                "unique_exposed_records": len(total_records), "detected_unique_records": len(caught_records),
                "records_weighted_recall": ratio(len(caught_records), len(total_records)),
                "nominal_value_delta_cents": sum(item["nominal_value_delta_cents"] for item in values),
                "alerts": len(flagged_indexes) if group == "all" else None,
                "benign_alerts": benign if group == "all" else None,
                "benign_agent_alerts": benign_agent_alerts if group == "all" else None,
                "benign_agent_account_days": benign_agent_days if group == "all" else None,
                "benign_agent_alert_rate": ratio(benign_agent_alerts, benign_agent_days) if group == "all" else None,
                "attempt_alerts": detected - len(found_keys & truth) if group == "all" else None,
            }
            for cost in record_cost_cents:
                row[f"impact_recall_record_{cost}_cents"] = ratio(
                    caught_cash + cost * len(caught_records), total_cash + cost * len(total_records))
            output.append(row)
            if group in {"all", "matched", "matched_human", "matched_agent", "actor_kind:agent", "actor_kind:human"}:
                per_org = defaultdict(lambda: [0, 0])
                for item in values:
                    org = item["org_id"]
                    per_org[org][0] += (org, item["day"], item["actor_id"]) in found_keys
                    per_org[org][1] += 1
                clusters.extend({"org": org, "slice": group, "budget": budget,
                                 "detected": x[0], "incidents": x[1]} for org, x in sorted(per_org.items()))
    if binary.any():
        precision, recall, thresholds = precision_recall_curve(binary, score[eligible])
        curve = [{"precision": float(p), "recall": float(r), "threshold": float(thresholds[i]) if i < len(thresholds) else None}
                 for i, (p, r) in enumerate(zip(precision, recall))]
    else:
        curve = []
    return output, clusters, curve


def bootstrap(clusters, draws, seed):
    buckets = defaultdict(lambda: defaultdict(list))
    for row in clusters:
        key = (row["experiment"], row["model"], row["training"], row["slice"], row["budget"])
        buckets[key][row["seed"]].append([row["detected"], row["incidents"]])
    rng = np.random.default_rng(seed)
    result = []
    for group, seed_groups in sorted(buckets.items()):
        arrays = [np.asarray(value) for _, value in sorted(seed_groups.items())]
        estimates = []
        for _ in range(draws):
            picked = rng.integers(len(arrays), size=len(arrays))
            samples = [arrays[i][rng.integers(len(arrays[i]), size=len(arrays[i]))].sum(axis=0)
                       for i in picked]
            n, d = np.sum(samples, axis=0)
            if d:
                estimates.append(n / d)
        n, d = np.concatenate(arrays).sum(axis=0)
        low, high = np.quantile(estimates, [.025, .975]) if estimates else (None, None)
        experiment, model, training, group_slice, k = group
        result.append({"experiment": experiment, "model": model, "training": training,
                       "slice": group_slice, "budget": k, "detected": int(n), "incidents": int(d),
                       "incident_recall": ratio(n, d),
                       "ci_low": None if low is None else float(low),
                       "ci_high": None if high is None else float(high),
                       "generator_seeds": len(arrays),
                       "organization_runs": sum(len(array) for array in arrays)})
    return result


def paired_transfer(clusters, draws, seed):
    """Bootstrap mixed-minus-human recall on matched agent incidents."""
    by_model = defaultdict(dict)
    for row in clusters:
        if row["experiment"] == "actor_transfer" and row["slice"] == "matched_agent":
            if row["training"] in {"human", "mixed"}:
                key = (row["seed"], row["org"], row["training"])
                by_model[(row["model"], row["budget"])][key] = (row["detected"], row["incidents"])
    rng = np.random.default_rng(seed)
    result = []
    for (model, budget), rows in sorted(by_model.items()):
        values = defaultdict(list)
        for run, org in sorted({(key[0], key[1]) for key in rows}):
            human = rows.get((run, org, "human"))
            mixed = rows.get((run, org, "mixed"))
            if not human or not mixed or human[1] != mixed[1]:
                raise ValueError("Unpaired transfer denominators")
            values[run].append((mixed[0] - human[0], human[1]))
        arrays = [np.asarray(group) for group in values.values()]
        delta, total = np.concatenate(arrays).sum(axis=0)
        estimates = []
        for _ in range(draws):
            totals = [arrays[i][rng.integers(len(arrays[i]), size=len(arrays[i]))].sum(axis=0)
                      for i in rng.integers(len(arrays), size=len(arrays))]
            n, d = np.sum(totals, axis=0)
            estimates.append(n / d)
        low, high = np.quantile(estimates, [.025, .975])
        result.append({"model": model, "budget": budget, "matched_agent_incidents": int(total),
                       "mixed_minus_human_recall": float(delta / total),
                       "ci_low": float(low), "ci_high": float(high)})
    return result
