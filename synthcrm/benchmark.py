"""Benchmark protocols, grouped splits, and frozen paper-table exports."""

import importlib.metadata
from collections import defaultdict
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import new_directory, read_json, stable_seed, write_csv, write_json
from .features import build
from .metrics import bootstrap, evaluate, paired_transfer
from .models import DEFAULT_MODELS, TRANSFER_MODELS, score_llm, score_model


def split(data, seed, shifted=False):
    orgs = {row["org"]: row["profile"] for row in data.rows}
    rng = np.random.default_rng(seed)
    ordered = sorted(orgs)
    rng.shuffle(ordered)
    if shifted:
        test = [org for org in ordered if orgs[org] == 3]
        candidates = [org for org in ordered if orgs[org] != 3]
    else:
        test_n = max(2, round(len(ordered) * .30))
        test, candidates = ordered[-test_n:], ordered[:-test_n]
    if len(candidates) < 3 or not test:
        raise ValueError("The organization split requires train, development and test organizations.")
    development_n = max(1, round(len(candidates) / 3))
    dev, train = candidates[-development_n:], candidates[:-development_n]
    if not train:
        raise ValueError("No training organizations remain")
    return {name: set(orgs) for name, orgs in (("train", train), ("development", dev), ("test", test))}


def sample_train(data, train_orgs, seed):
    rng = np.random.default_rng(seed)
    kinds = np.asarray([item["kind"] for item in data.rows])
    roles = np.asarray([item["role"] for item in data.rows])
    org = np.asarray([item["org"] for item in data.rows])
    clean = (~data.flags) & np.isin(org, list(train_orgs))
    accounts = {}
    for role in sorted(set(roles)):
        human = np.flatnonzero(clean & (kinds == "human") & (roles == role))
        agent = np.flatnonzero(clean & (kinds == "agent") & (roles == role))
        amount = min(len(human), len(agent))
        if amount < 2:
            continue
        rng.shuffle(human)
        rng.shuffle(agent)
        accounts[role] = (human[:amount], agent[:amount])
    if not accounts:
        return {}
    human = np.concatenate([pair[0] for pair in accounts.values()])
    agent = np.concatenate([pair[1] for pair in accounts.values()])
    mixed = np.concatenate([np.r_[a[:len(a) // 2], b[len(b) // 2:]] for a, b in accounts.values()])
    general = np.flatnonzero(clean)
    return {"human": human, "agent": agent, "mixed": mixed, "all": general}


def calibration_indices(data, orgs, training):
    eligible_kinds = {"human", "agent", "integration"} if training == "all" else (
        {"human", "agent"} if training == "mixed" else {training})
    return np.asarray([i for i, row in enumerate(data.rows)
                       if row["org"] in orgs and row["kind"] in eligible_kinds and not data.flags[i]],
                      dtype=int)


def train_and_score(corpus, models, seed, budgets, include_extras=True, clients=(), weights_dir=None,
                    record_cost_cents=()):
    generator = cases(corpus, models, seed, include_extras)
    summaries, runs, clusters, curves, partitions = [], [], [], [], []
    for experiment, variant_data, partition, training, model, train_idx in generator:
        eligible = np.asarray([i for i, row in enumerate(variant_data.rows) if row["org"] in partition["test"]],
                              dtype=int)
        details = {"seed": seed, "experiment": experiment, "training": training, "model": model}
        start = time.perf_counter()
        calibration = calibration_indices(variant_data, partition["development"], training)
        scores, parameters = score_model(model, variant_data, train_idx, seed, calibration)
        elapsed = time.perf_counter() - start
        rows, grouped, trace = evaluate(variant_data, scores, eligible, variant_data.incidents, budgets,
                                        record_cost_cents=record_cost_cents)
        summaries.extend({**details, **row} for row in rows)
        clusters.extend({**details, **row} for row in grouped)
        if experiment == "native" and training == "all":
            curves.extend({**details, **row} for row in trace)
            if weights_dir and model == "accessgraph":
                np.savez_compressed(weights_dir / f"accessgraph_seed_{seed}.npz", **parameters)
        runs.append({**details, "train_account_days": len(train_idx),
                     "dev_account_days": len(calibration), "test_account_days": len(eligible),
                     "fit_and_score_seconds": elapsed})
        partition_record = {"seed": seed, "experiment": experiment,
                            **{key: sorted(items) for key, items in partition.items()}}
        if partition_record not in partitions:
            partitions.append(partition_record)
    if clients:
        data = build(corpus, "native")
        partition = split(data, seed)
        eligible = np.asarray([i for i, row in enumerate(data.rows) if row["org"] in partition["test"]])
        for client in clients:
            start = time.perf_counter()
            scores, usage = score_llm(client, data, eligible)
            details = {"seed": seed, "experiment": "native", "training": "zero_shot",
                       "model": f"llm:{client.model}"}
            rows, grouped, trace = evaluate(data, scores, eligible, data.incidents, budgets,
                                            record_cost_cents=record_cost_cents)
            summaries.extend({**details, **row} for row in rows)
            clusters.extend({**details, **row} for row in grouped)
            curves.extend({**details, **row} for row in trace)
            runs.append({**details, "train_account_days": 0, "test_account_days": len(eligible),
                         **usage, "fit_and_score_seconds": time.perf_counter() - start})
    return summaries, runs, clusters, curves, partitions


def cases(corpus, models, seed, include_extras):
    data = build(corpus, "native")
    partition = split(data, seed)
    samples = sample_train(data, partition["train"], seed)
    for model in models:
        yield "native", data, partition, "all", model, samples["all"]
    for training in ("human", "agent", "mixed"):
        for model in TRANSFER_MODELS:
            if model in models:
                yield "actor_transfer", data, partition, training, model, samples[training]
    if include_extras:
        comparison_models = [model for model in ("ueba", "role_isolation_forest", "accessgraph") if model in models]
        if not comparison_models:
            comparison_models = list(models[:1])
        for scenario, variant in (("extended", build(corpus, "extended")),
                                  ("extended_masked", build(corpus, "extended", mask=True))):
            for model in comparison_models:
                yield scenario, variant, partition, "all", model, samples["all"]
        shifted = split(data, seed, shifted=True)
        train_idx = sample_train(data, shifted["train"], seed)["all"]
        for model in comparison_models:
            yield "held_out_profile", data, shifted, "all", model, train_idx


def _averages(rows):
    by_budget = defaultdict(list)
    for row in rows:
        key = (row["experiment"], row["training"], row["model"], row["slice"], row["budget"])
        by_budget[key].append(row)
    metrics = ("incident_recall", "precision_at_budget", "average_precision", "cash_weighted_recall",
               "records_weighted_recall", "benign_agent_alert_rate")
    if rows:
        metrics += tuple(key for key in rows[0] if key.startswith("impact_recall_record_"))
    for key, group in sorted(by_budget.items()):
        result = dict(zip(("experiment", "training", "model", "slice", "budget"), key))
        for metric in metrics:
            values = [row[metric] for row in group if row[metric] is not None]
            result[f"mean_{metric}"] = float(np.mean(values)) if values else None
        yield result


def _charts(root, averages):
    settings = dict(dpi=170, bbox_inches="tight")
    for experiment, groups, filename in (
        ("native", {"all"}, "review_budget"),
        ("native", {"stealth:low", "stealth:medium", "stealth:high"}, "stealth"),
        ("actor_transfer", {"matched_agent"}, "agent_transfer"),
    ):
        series = defaultdict(list)
        for row in averages:
            if row["experiment"] == experiment and row["slice"] in groups:
                if filename == "stealth" and row["budget"] != 10:
                    continue
                if row["mean_incident_recall"] is not None:
                    key = row["model"] if experiment == "native" else f'{row["model"]} / {row["training"]}'
                    index = row["slice"].split(":")[-1] if filename == "stealth" else row["budget"]
                    series[key].append((index, row["mean_incident_recall"]))
        if not series:
            continue
        fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
        for label, points in sorted(series.items()):
            if filename == "stealth":
                points.sort(key=lambda item: ("low", "medium", "high").index(item[0]))
            else:
                points.sort()
            x, y = zip(*points)
            ax.plot(x, y, marker="o", label=label, linewidth=1.5)
        ax.set_xlabel("Scenario difficulty" if filename == "stealth" else "Account reviews per organization per day")
        ax.set_ylabel("Mean incident recall")
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=.25)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .52))
        fig.savefig(root / f"{filename}.png", **settings)
        fig.savefig(root / f"{filename}.pdf", bbox_inches="tight")
        plt.close(fig)


def _paper_table(root, means):
    candidates = [row for row in means if row["budget"] == 10 and (
        (row["experiment"] == "native" and row["slice"] == "all") or
        (row["experiment"] == "actor_transfer" and row["slice"] == "matched_agent"))]
    headings = ("Evaluation", "Detector", "Training", "Recall", "AP", "Cash-weighted recall",
                "Record-weighted recall")
    lines = ["# SynthCRM computed results", "",
             "Synthetic observations. The budget is 10 account reviews per organization per day.", "",
             "| " + " | ".join(headings) + " |", "|" + "|".join("---" for _ in headings) + "|"]
    def pct(value):
        return "—" if value is None else f"{100 * value:.1f}%"
    for row in candidates:
        values = [row["experiment"], row["model"], row["training"]] + [
            pct(row[f"mean_{metric}"]) for metric in (
                "incident_recall", "average_precision", "cash_weighted_recall", "records_weighted_recall")]
        lines.append("| " + " | ".join(values) + " |")
    if not candidates:
        lines += ["", "No run at budget 10 was requested."]
    (root / "paper_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    def latex(text):
        replacements = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&",
                        "$": r"\$", "#": r"\#", "{": r"\{", "}": r"\}", "—": "--",
                        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
        return "".join(replacements.get(character, character) for character in str(text))
    tex = [r"\begin{tabular}{lllrrr}", r"\hline",
           r"Evaluation & Detector & Training & Recall & AP & Cash recall \\", r"\hline"]
    for row in candidates:
        vals = [row["experiment"], row["model"], row["training"], pct(row["mean_incident_recall"]),
                pct(row["mean_average_precision"]), pct(row["mean_cash_weighted_recall"])]
        tex.append(" & ".join(latex(value) for value in vals) + r" \\")
    if not candidates:
        tex.append(r"\multicolumn{6}{l}{No outcomes at a budget of ten.} \\")
    tex += [r"\hline", r"\end{tabular}"]
    (root / "paper_tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def benchmark(corpora, destination, models=DEFAULT_MODELS, include_extras=True, clients=()):
    corpora = [Path(path) for path in corpora]
    if not corpora:
        raise ValueError("Supply one or more generated corpora.")
    if not models or set(models) - set(DEFAULT_MODELS):
        raise ValueError("Supply known detector names.")
    settings = [read_json(path / "manifest.json")["config"] for path in corpora]
    seeds = [config["seed"] for config in settings]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct corpus seeds in a multi-seed analysis.")
    for field in ("review_budgets", "record_cost_cents"):
        if any(config.get(field) != settings[0].get(field) for config in settings):
            raise ValueError(f"{field} must agree across corpora.")
    all_results, all_runs, all_clusters, all_curves, all_splits = [], [], [], [], []
    with new_directory(destination) as root:
        weights = root / "weights"
        weights.mkdir()
        for corpus, config in zip(corpora, settings):
            reports = train_and_score(corpus, models, config["seed"], config["review_budgets"],
                                      include_extras, clients, weights, config.get("record_cost_cents", ()))
            for combined, per_seed in zip(
                (all_results, all_runs, all_clusters, all_curves, all_splits), reports
            ):
                combined.extend(per_seed)
        averages = list(_averages(all_results))
        intervals = bootstrap(all_clusters, settings[0]["bootstrap_samples"], seeds[0])
        write_csv(root / "metrics_by_seed.csv", all_results)
        write_csv(root / "metrics_means.csv", averages)
        write_csv(root / "recall_ci.csv", intervals)
        write_csv(root / "pr_curves.csv", all_curves)
        write_csv(root / "run_cost.csv", all_runs)
        write_csv(root / "cluster_counts.csv", all_clusters)
        contrasts = paired_transfer(all_clusters, settings[0]["bootstrap_samples"], seeds[0])
        write_csv(root / "matched_agent_contrasts.csv", contrasts)
        write_json(root / "splits.json", all_splits)
        write_json(root / "evaluation_manifest.json", {
            "seeds": seeds, "models": list(models), "llm_models": [client.model for client in clients],
            "view": "native with named observability ablations", "configurations": settings,
            "runtime_versions": {dep: importlib.metadata.version(dep) for dep in (
                "numpy", "scipy", "scikit-learn", "matplotlib", "pandas")},
        })
        _charts(root, averages)
        _paper_table(root, averages)
    return destination
