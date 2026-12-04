"""Defender-visible projections and account-day feature extraction."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audit import corpus_paths
from .common import rows_csv, rows_jsonl, stable_seed
from .fixtures import ACTIONS, ENTITY_TYPES

BASE_NAMES = ("event_count", "offhours", "denied", "rows", "refund_cents", "edited_cents",
              "foreign_region", "missing_record_region", "distinct_entities", "api_events",
              "source_changes", "device_kinds", "device_novelty")
ACTION_NAMES = tuple(f"action_{action}" for action in ACTIONS)
TYPE_NAMES = tuple(f"type_{kind}" for kind in ENTITY_TYPES)
GRAPH_NAMES = ("edges", "distinct_neighbors", "mean_same_day_record_degree", "mean_neighbor_peer_fraction",
               "new_neighbors", "prior_role_record_access", "foreign_region_edges", "isolated_edges",
               "mean_peer_actions", "mean_peer_types", "same_role_peer_edges")
SEQUENCE_NAMES = ("events", "reads", "edits", "exports", "queries", "refunds", "denials", "rows")
MASKED_COLUMNS = {"device_novelty", "device_kinds", "source_changes", "api_events", "offhours"}


@dataclass
class Data:
    rows: list
    tabular: np.ndarray
    graph: np.ndarray
    sequence: np.ndarray
    incidents: list
    flags: np.ndarray


def project(event, view):
    """Apply the same collection rules to benign and incident observations."""
    if view not in {"native", "extended"}:
        raise ValueError(f"Unknown observability: {view}")
    if view == "extended":
        return event
    projected = event.copy()
    if projected["action"] in {"api_query", "report_export", "login", "delegation"}:
        for key in ("entity_id", "record_region", "request_id"):
            projected[key] = None
    projected["device_class"] = None
    return projected


def _event_summary(events, devices):
    actions = Counter(event["action"] for event in events)
    types = Counter(event["entity_type"] for event in events)
    seen_devices = {event["device_class"] for event in events if event["device_class"]}
    sources = [event["source"] for event in events]
    keys = {event["entity_id"] for event in events if event["entity_id"]}
    data = [
        len(events), sum(not (7 <= event["minute"] // 60 < 19) for event in events),
        sum(event["outcome"] == "denied" for event in events),
        sum(event["row_count"] for event in events if event["action"] in {"api_query", "report_export"}),
        sum(event["amount_cents"] for event in events if event["action"] == "refund"),
        sum(event["amount_cents"] for event in events if event["action"] == "record_edit"),
        sum(event["record_region"] is not None and event["record_region"] != event["actor_region"]
            for event in events),
        sum(event["entity_id"] is None or event["record_region"] is None for event in events),
        len(keys), sources.count("api"), sum(left != right for left, right in zip(sources, sources[1:])),
        len(seen_devices), len(seen_devices - devices) if devices else 0,
    ]
    sequence = np.zeros((6, len(SEQUENCE_NAMES)), dtype=np.float32)
    locations = {key: position for position, key in enumerate(
        ("record_view", "record_edit", "report_export", "api_query", "refund"), start=1)}
    for event in events:
        bucket = min(event["minute"] // 240, 5)
        seq = sequence[bucket]
        seq[0] += 1
        act = locations.get(event["action"])
        if act:
            seq[act] += 1
        seq[6] += event["outcome"] == "denied"
        if event["action"] in {"api_query", "report_export"}:
            seq[7] += event["row_count"]
    return data + [actions[action] for action in ACTIONS] + [types[kind] for kind in ENTITY_TYPES], sequence


def _neighbors(events, actor, rol, record_users, actor_roles, previous, role_previous):
    contacts = [event for event in events if event["entity_id"]]
    keys = {event["entity_id"] for event in contacts}
    if not keys:
        return [0] * len(GRAPH_NAMES)
    degrees, peer_fraction, peer_actions, peer_types = [], [], [], []
    for key in sorted(keys):
        other_actors = record_users[key].keys() - {actor}
        degrees.append(len(other_actors))
        peer_fraction.append(sum(actor_roles[other] == rol for other in other_actors) / max(1, len(other_actors)))
        peer = [annot for other in sorted(other_actors) for annot in record_users[key][other]]
        peer_actions.append(len({annot[0] for annot in peer}))
        peer_types.append(len({annot[1] for annot in peer}))
    n = len(keys)
    return [
        len(contacts), n, sum(degrees) / n, sum(peer_fraction) / n,
        len(keys - previous), sum(role_previous[key] > 0 for key in keys) / n,
        sum(event["record_region"] is not None and event["record_region"] != event["actor_region"]
            for event in contacts), degrees.count(0), sum(peer_actions) / n,
        sum(peer_types) / n, sum(value > 0 for value in peer_fraction),
    ]


def build(corpus, view="native", mask=False):
    table, graph, sequence, metadata, incidents = [], [], [], [], []
    for org, public, truth, descriptor in corpus_paths(corpus):
        people = {row["actor_id"]: row for row in rows_csv(public / "actors.csv")}
        actor_roles = {actor: row["role"] for actor, row in people.items()}
        events_by_day = defaultdict(list)
        for event in rows_jsonl(public / "audit.jsonl"):
            events_by_day[event["day"]].append(project(event, view))
        historical_actors, historical_devices, historical_roles = (
            defaultdict(set), defaultdict(set), defaultdict(Counter))
        expected = {row["incident_id"]: row for row in rows_jsonl(truth / "scenario_manifest.jsonl")}
        for label in rows_jsonl(truth / "event_labels.jsonl"):
            incidents.append({**expected[label["incident_id"]], **label, "dataset": str(Path(corpus).name)})
        for day, observations in sorted(events_by_day.items()):
            members, record_users = defaultdict(list), defaultdict(lambda: defaultdict(list))
            for event in observations:
                principal = event["actor_id"]
                members[principal].append(event)
                if event["entity_id"]:
                    record_users[event["entity_id"]][principal].append((event["action"], event["entity_type"]))
            for principal, events in sorted(members.items()):
                identity = people[principal]
                rol = actor_roles[principal]
                vector, series = _event_summary(events, historical_devices[principal])
                table.append(vector)
                sequence.append(series)
                graph.append(_neighbors(events, principal, rol, record_users, actor_roles,
                                        historical_actors[principal], historical_roles[rol]))
                metadata.append({"org": org, "day": day, "actor": principal, "kind": identity["kind"],
                                 "role": rol, "profile": descriptor["profile"],
                                 "tie_break": stable_seed("review-queue", org, day, principal)})
            # Historical graph features use only prior days at the point of scoring.
            for principal, events in members.items():
                seen = {event["entity_id"] for event in events if event["entity_id"]}
                historical_actors[principal].update(seen)
                historical_roles[actor_roles[principal]].update(seen)
                historical_devices[principal].update(event["device_class"] for event in events
                                                     if event["device_class"])
    keys = {(item["org_id"], item["day"], item["actor_id"]) for item in incidents}
    flags = np.array([(row["org"], row["day"], row["actor"]) in keys for row in metadata])
    tabular = np.asarray(table, dtype=np.float32)
    if np.any(tabular < 0) or not np.isfinite(tabular).all():
        raise ValueError("Invalid account-day measurements. Validate the source audit corpus.")
    if mask:
        labels = BASE_NAMES + ACTION_NAMES + TYPE_NAMES
        tabular[:, [index for index, name in enumerate(labels) if name in MASKED_COLUMNS]] = 0
    return Data(metadata, np.log1p(tabular), np.log1p(np.asarray(graph, dtype=np.float32)),
                np.log1p(np.asarray(sequence, dtype=np.float32)), incidents, flags)


def aggregate(corpus):
    action_counts, hours = Counter(), Counter()
    active, totals, daily = 0, 0, []
    for _, public, _, _ in corpus_paths(corpus):
        groups = Counter()
        for event in rows_jsonl(public / "audit.jsonl"):
            action_counts[event["action"]] += 1
            hours[event["minute"] // 60] += 1
            groups[(event["actor_id"], event["day"])] += 1
        daily.extend(groups.values())
        active += len(groups)
        totals += sum(groups.values())
    return {"events": totals, "active_account_days": active,
            "events_per_active_account_day": totals / max(1, active),
            "events_per_active_account_day_quantiles": {str(q): float(np.quantile(daily, q)) for q in [.1, .5, .9, .99]},
            "action_distribution": {key: val / max(1, totals) for key, val in sorted(action_counts.items())},
            "hour_distribution_utc": {str(hour): hours[hour] / max(1, totals) for hour in range(24)}}
