"""Read-only, independent checks for event, scenario, state, and note artifacts."""

from collections import Counter, defaultdict
from pathlib import Path

from .common import read_json, rows_csv, rows_jsonl
from .fixtures import ACTIONS, TRANSITIONS
from .text import note_valid, pii_hits


def corpus_paths(corpus):
    root = Path(corpus)
    settings = read_json(root / "manifest.json")
    for org in settings["organizations"]:
        name = org["org_id"]
        yield name, root / "public" / name, root / "truth" / name, org


def validate(corpus, *, presidio=False, forbidden_values=(), max_issues=30):
    """Reconstruct final state and locate manifest events independently of labels."""
    analyzer = None
    if presidio:
        from presidio_analyzer import AnalyzerEngine
        analyzer = AnalyzerEngine()
    counts, examples = Counter(), []
    privacy, planted = Counter(), Counter()
    forbidden = {item.strip().casefold() for item in forbidden_values if item.strip()}
    issues = Counter()

    def report(code, identity):
        issues[code] += 1
        if len(examples) < max_issues:
            examples.append({"check": code, "item": identity})

    for org_id, public, truth, desc in corpus_paths(corpus):
        people = {row["actor_id"]: row for row in rows_csv(public / "actors.csv")}
        state = {row["entity_id"]: row for row in rows_jsonl(truth / "initial_records.jsonl")}
        finals = {row["entity_id"]: row for row in rows_csv(public / "records.csv")}
        receipts = {row["event_id"]: row for row in rows_jsonl(truth / "state_receipts.jsonl")}
        batches = {row["incident_id"]: row["records"] for row in rows_jsonl(truth / "batch_receipts.jsonl")}
        facts = {row["event_id"]: row for row in rows_jsonl(truth / "note_facts.jsonl")}
        notes = {row["event_id"]: row["note"] for row in rows_jsonl(public / "notes.jsonl")}
        labels = {}
        label_event_ids = set()
        for label in rows_jsonl(truth / "event_labels.jsonl"):
            incident, event_id = label["incident_id"], label["event_id"]
            if incident in labels or event_id in label_event_ids:
                report("duplicate_label", incident)
            labels[incident] = label
            label_event_ids.add(event_id)
        manifests = list(rows_jsonl(truth / "scenario_manifest.jsonl"))
        lookup = defaultdict(list)
        for item in manifests:
            key = (item["day"], item["minute"], item["actor_id"], item["action"], item["entity_id"])
            lookup[key].append(item)
        recovered, seen = {}, set()
        last_time = (-1, -1)
        counts["entities"] += len(state)
        counts["actors"] += len(people)
        counts["organizations"] += 1
        for row in state.values():
            if row["account_id"] not in state or state[row["account_id"]]["entity_type"] != "account":
                report("invalid_account_reference", row["entity_id"])
            if row["owner_id"] not in people:
                report("unknown_owner", row["entity_id"])
        for link in rows_csv(public / "relationships.csv"):
            parent, child = link["parent_id"], link["child_id"]
            if child not in state or parent not in state:
                report("invalid_relationship", link["child_id"])
        for event in rows_jsonl(public / "audit.jsonl"):
            counts["events"] += 1
            identity = event["event_id"]
            if identity in seen:
                report("duplicate_event", identity)
            seen.add(identity)
            when = (event["day"], event["minute"])
            timestamp_shape = event["timestamp"][11:16] == f"{when[1] // 60:02d}:{when[1] % 60:02d}"
            if when < last_time or not (0 <= when[0] < desc["days"] and 0 <= when[1] < 1440) or not timestamp_shape:
                report("event_time_order", identity)
            last_time = when
            target = state.get(event["entity_id"])
            actor = people.get(event["actor_id"])
            if not actor or event["org_id"] != org_id:
                report("unknown_actor_or_org", identity)
            if event["entity_id"] and (not target or target["entity_type"] != event["entity_type"]):
                report("entity_reference_or_type", identity)
            if event["action"] not in ACTIONS or event["outcome"] not in {"success", "denied"}:
                report("unknown_action_or_outcome", identity)
            if event["row_count"] < 0 or event["amount_cents"] < 0:
                report("negative_event_measurement", identity)
            receipt = receipts.pop(identity, None)
            cash_delta, value_delta = 0, 0
            if receipt:
                if not target or receipt["entity_id"] != event["entity_id"] or event["outcome"] != "success":
                    report("receipt_target_or_outcome", identity)
                else:
                    if receipt["version"] != target["version"] + 1:
                        report("state_version", identity)
                    before, after = receipt["before"], receipt["after"]
                    if set(before) != set(after) or any(target.get(key) != value for key, value in before.items()):
                        report("prior_state_mismatch", identity)
                    for key, new_value in after.items():
                        prior = target.get(key)
                        if key == "status" and new_value not in TRANSITIONS.get(target["entity_type"], {}).get(prior, ()):
                            report("invalid_workflow_transition", identity)
                        if key == "refunded_cents":
                            cash_delta = new_value - prior
                            if not 0 < cash_delta <= target["amount_cents"] - prior or cash_delta != event["amount_cents"]:
                                report("invalid_refund_receipt", identity)
                        if key == "amount_cents":
                            value_delta = abs(new_value - prior)
                        target[key] = new_value
                    target["version"] += 1
            if event["action"] == "refund" and event["amount_cents"] and not receipt:
                report("missing_refund_receipt", identity)
            event_key = (*when, event["actor_id"], event["action"], event["entity_id"])
            for planned in lookup.get(event_key, []):
                incident = planned["incident_id"]
                if incident in recovered:
                    report("ambiguous_incident_event", incident)
                recovered[incident] = identity
                label = labels.get(incident)
                planned_completed = planned["outcome"] == "success"
                expected_records = []
                if planned_completed and planned["action"] == "record_view":
                    expected_records = [planned["entity_id"]]
                if planned_completed and planned["action"] == "report_export":
                    expected_records = batches.get(incident, [])
                    if (len(set(expected_records)) != event["row_count"] or
                            not set(expected_records) <= state.keys() or planned["entity_id"] not in expected_records):
                        report("batch_receipt_mismatch", incident)
                if planned["outcome"] != event["outcome"] or (
                        label and (label["outcome"] != event["outcome"] or label["day"] != event["day"] or
                                   label["actor_id"] != event["actor_id"] or
                                   label["realized_cents"] != cash_delta or label["nominal_value_delta_cents"] != value_delta or
                                   label["state_changed"] != bool(receipt) or
                                   set(label["exposed_records"]) != set(expected_records))):
                    report("outcome_or_impact_mismatch", incident)
            if identity in notes:
                note = notes.pop(identity)
                fact = facts.pop(identity, None)
                counts["notes"] += 1
                if not fact or (target and (fact["entity_id"] != target["entity_id"] or
                                            fact["status"] != target["status"])):
                    report("note_fact_mismatch", identity)
                if not fact or not note_valid(note, fact):
                    report("note_contradiction_or_grammar", identity)
                privacy.update(pii_hits(note))
                if analyzer and fact and fact["language"] == "en":
                    for hit in analyzer.analyze(text=note, language="en"):
                        privacy.update([f"presidio_{hit.entity_type}"])
                if forbidden and any(value in note.casefold() for value in forbidden):
                    planted.update(["reference_note_match"])
        for label in labels.values():
            recovered_id = recovered.get(label["incident_id"])
            if recovered_id == label["event_id"]:
                counts["label_true_positive"] += 1
            else:
                counts["label_false_positive"] += 1
                report("incorrect_or_unmatched_label", label["incident_id"])
        for planned in manifests:
            label = labels.get(planned["incident_id"])
            if not label or recovered.get(planned["incident_id"]) != label["event_id"]:
                counts["label_false_negative"] += 1
                report("missing_label", planned["incident_id"])
        for unresolved in (*receipts, *notes, *facts):
            report("orphan_artifact", unresolved)
        if set(finals) != set(state):
            report("final_record_inventory", org_id)
        for identity in sorted(finals.keys() & state.keys()):
            record = finals[identity]
            if any(str(value) != record.get(key) for key, value in state[identity].items()):
                report("final_state_mismatch", identity)

    tp, fp, fn = (counts[f"label_{kind}"] for kind in ("true_positive", "false_positive", "false_negative"))
    note_hits = issues["note_contradiction_or_grammar"] + issues["note_fact_mismatch"]
    structured = sum(value for key, value in issues.items() if not key.startswith("note_"))
    return {
        "counts": dict(counts), "issues": dict(issues), "examples": examples,
        "structured_findings_per_10000_events": 10000 * structured / max(1, counts["events"]),
        "note_findings_per_10000_notes": 10000 * note_hits / max(1, counts["notes"]),
        "label_precision": tp / (tp + fp) if tp + fp else None,
        "label_recall": tp / (tp + fn) if tp + fn else None,
        "privacy_findings": dict(privacy), "reference_list_findings": dict(planted),
        "privacy_hits_per_million_notes": 1_000_000 * sum(privacy.values()) / max(1, counts["notes"]),
        "passed": not any(issues.values()) and not privacy and not planted,
    }
