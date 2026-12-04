"""Deterministic CRM state, observable audit events, and private outcome receipts."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import random
import time

from .common import new_directory, stable_seed, write_csv, write_json, write_jsonl
from .fixtures import ENTITY_TYPES, FIXTURES, LEVELS, REGULAR_ACTIONS, REGULAR_ENTITIES, ROLES, TRANSITIONS
from .text import NoteRenderer

START_DATE = date(2025, 1, 6)
BASE_STATUS = dict(account="active", contact="active", lead="new",
                   opportunity="open", case="open", order="delivered")


@dataclass
class PlannedEvent:
    day: int
    minute: int
    actor_id: str
    action: str
    entity_id: str | None
    source: str
    rows: int = 1
    amount: int = 0
    outcome: str = "success"
    field: str = ""
    next_value: str | int | None = None
    incident_id: str = ""
    request_id: str = ""


class Organization:
    def __init__(self, cfg, ordinal):
        self.cfg = cfg
        self.ordinal = ordinal
        self.org_id = f"org{ordinal:03d}"
        self.rng = random.Random(stable_seed(cfg.seed, self.org_id, "initial"))
        sizes = (0.8, 1.0, 1.18, 1.35)
        self.size = sizes[ordinal % len(sizes)]
        self.industry = cfg.industries[ordinal % len(cfg.industries)]
        self.actors = {}
        self.entities = {}
        self.territories = defaultdict(list)
        self.type_index = defaultdict(list)
        self.links = []
        self.events = []
        self.labels = []
        self.receipts = []
        self.notes = []
        self.note_facts = []
        self.manifest = []
        self.effects = defaultdict(list)
        self._bootstrap()

    def _bootstrap(self):
        for kind, count in (("human", self.cfg.humans), ("agent", self.cfg.agents), ("integration", 1)):
            total = max(6, round(count * self.size)) if kind != "integration" else count
            for idx in range(total):
                actor_id = f"{self.org_id}-{kind[0]}{idx:03d}"
                role = ROLES[idx % len(ROLES)]
                region = self.cfg.regions[(idx + self.ordinal) % len(self.cfg.regions)]
                self.actors[actor_id] = {
                    "org_id": self.org_id, "actor_id": actor_id, "kind": kind,
                    "role": role, "region": region, "working_start": (7 + idx % 4) * 60,
                    "language": self.cfg.languages[(idx + self.ordinal) % len(self.cfg.languages)],
                    "permission_set": f"{role}_standard",
                }
        sales = [actor["actor_id"] for actor in self.actors.values() if actor["role"] == "sales"]
        account_count = max(12, round(self.cfg.accounts * self.size))
        for idx in range(account_count):
            main = f"{self.org_id}-ac{idx:04d}"
            region = self.cfg.regions[(idx + self.ordinal) % len(self.cfg.regions)]
            for entity_type in ENTITY_TYPES:
                if entity_type != "account" and idx % 11 == 0 and entity_type in {"opportunity", "lead"}:
                    continue
                entity_id = main if entity_type == "account" else f"{self.org_id}-{entity_type[:2]}{idx:04d}"
                row = {"org_id": self.org_id, "entity_id": entity_id, "entity_type": entity_type,
                       "account_id": main, "owner_id": sales[idx % len(sales)], "region": region,
                       "segment": ("sensitive" if idx % 7 == 0 else "standard"),
                       "status": BASE_STATUS[entity_type], "version": 0}
                if entity_type in {"opportunity", "order"}:
                    row["amount_cents"] = self.rng.randrange(100, 8500) * 100
                if entity_type == "order":
                    row["refunded_cents"] = 0
                if entity_type == "account":
                    row["access_policy"] = "standard"
                if entity_type == "contact":
                    row["contact_channel"] = "primary"
                self.entities[entity_id] = row
                self.type_index[entity_type].append(entity_id)
                self.territories[(region, entity_type)].append(entity_id)
                if entity_type != "account":
                    self.links.append({"org_id": self.org_id, "parent_id": main, "child_id": entity_id,
                                       "relation": f"account_{entity_type}"})
            lead, opportunity = (f"{self.org_id}-{prefix}{idx:04d}" for prefix in ("le", "op"))
            if lead in self.entities and opportunity in self.entities:
                self.links.append({"org_id": self.org_id, "parent_id": lead, "child_id": opportunity,
                                   "relation": "lead_opportunity"})
        self.initial = [row.copy() for row in self.entities.values()]

    def _pick_entity(self, rng, actor, entity_type, home=True):
        population = self.territories[(actor["region"], entity_type)] if home else self.type_index[entity_type]
        return rng.choice(population or self.type_index[entity_type])

    def _benign(self, day, rng):
        plans = []
        for actor in self.actors.values():
            actor_id = actor["actor_id"]
            kind, role = actor["kind"], actor["role"]
            business_day = (day % 7 < 5)
            active = kind != "human" or business_day or rng.random() < 0.24
            use_profile = self.cfg.profiles
            if use_profile and not active:
                continue
            expected = self.cfg.events_per_actor_day * (1.65 if use_profile and kind == "agent" else 1)
            if use_profile and day % 14 in {10, 11} and role == "sales":
                expected *= 1.25
            count = max(1, round(rng.gauss(expected, max(1.2, expected / 3))))
            source = "ui" if kind == "human" else "api"
            if not use_profile:
                source = rng.choice(("ui", "api"))
            shift = actor["working_start"]
            plans.append(PlannedEvent(day, rng.randrange(shift, shift + 50) if kind == "human" else
                                      rng.randrange(1440), actor_id, "login", None, source, 0))
            if self.cfg.benign_noise and kind == "human" and rng.random() < .08:
                entity = self._pick_entity(rng, actor, "account")
                plans.append(PlannedEvent(day, min(1439, shift + 60), actor_id, "delegation",
                                          entity, source))
            for _ in range(count):
                noise = self.cfg.benign_noise and rng.random() < 0.15
                home = use_profile and not noise and rng.random() < 0.92
                action = rng.choice(REGULAR_ACTIONS[role if use_profile else rng.choice(ROLES)])
                entity_type = rng.choice(REGULAR_ENTITIES[role] if use_profile else ENTITY_TYPES)
                if action == "refund":
                    entity_type = "order"
                elif action == "permission_change":
                    entity_type = "account"
                elif action == "workflow_transition":
                    entity_type = rng.choice(("lead", "opportunity", "case", "order"))
                elif action == "report_export":
                    entity_type = "contact"
                entity_id = self._pick_entity(rng, actor, entity_type, home)
                minute = rng.randrange(shift, min(1440, shift + 510)) if (
                    use_profile and kind == "human" and not noise) else rng.randrange(1440)
                rows = (rng.randint(1, 12) if not noise else rng.randint(10, 36)) if action in {
                    "report_export", "api_query"} else 1
                amount = rng.choice((2000, 5000, 8000, 15000)) if action == "refund" else 0
                outcome = "denied" if rng.random() < (0.04 if noise else 0.012) else "success"
                plans.append(PlannedEvent(day, minute, actor_id, action, entity_id, source, rows,
                                          amount, outcome))
        return plans

    def schedule(self, incidents=True):
        rng = random.Random(stable_seed(self.cfg.seed, self.org_id, "schedule"))
        daily = defaultdict(list)
        if not incidents:
            return daily
        busy = set()
        actor_groups = {
            (kind, role): [p for p in self.actors.values() if p["kind"] == kind and p["role"] == role]
            for kind in ("human", "agent", "integration") for role in ROLES
        }
        for repeat in range(self.cfg.incident_repeats):
            for index, fixture in enumerate(FIXTURES):
                pairing = fixture.family if fixture.matched else fixture.name
                pair_rng = random.Random(stable_seed(self.cfg.seed, self.org_id, repeat, pairing))
                difficulty = (self.ordinal + repeat + (len(pairing) % 3)) % 3
                preferred_day = pair_rng.randrange(3, self.cfg.days)
                days = list(range(preferred_day, self.cfg.days)) + list(range(3, preferred_day))
                group = actor_groups[(fixture.principal, fixture.role)].copy()
                rng.shuffle(group)
                candidate = next(((day, actor) for day in days for actor in group
                                  if (day, actor["actor_id"]) not in busy), None)
                if candidate is None:
                    raise ValueError(f"Too many incidents for {fixture.principal}/{fixture.role}")
                day, actor = candidate
                actor_id = actor["actor_id"]
                busy.add((day, actor_id))
                minute = pair_rng.randint(13 * 60, 15 * 60)
                # One common capture channel in the matched comparison.
                source = "api" if fixture.matched or actor["kind"] != "human" else "ui"
                target_group = [eid for eid in self.type_index[fixture.entity]
                                if self.entities[eid]["region"] != actor["region"]]
                entity_id = rng.choice(target_group)
                if fixture.family == "refund":
                    # Matched refunds need the same headroom despite prior benign refunds.
                    entity_id = rng.choice(self.type_index["order"])
                count = (1, 5, 18)[pair_rng.randrange(3)] if fixture.family == "export" else 1
                amount = pair_rng.choice((18000, 25000, 42000)) if fixture.family == "refund" else 0
                outcome = "denied" if (pair_rng.random() < .12 or (
                    self.ordinal % 3 == 0 and fixture.name == "support_identity_discrepancy")) else "success"
                field, next_value = {
                    "permission": ("access_policy", "exception"),
                    "value": ("amount_cents", pair_rng.randrange(10000, 23000) * 100),
                    "identity": ("contact_channel", "alternate"),
                }.get(fixture.family, ("", None))
                incident_id = f"{self.org_id}-inc{repeat:02d}{index:02d}"
                request_id = f"{self.org_id}-correlation-{day:03d}-{pair_rng.randrange(10**7):07d}"
                initiator = None
                if fixture.origin == "delegated_human":
                    initiator = rng.choice(actor_groups[("human", "sales")])["actor_id"]
                    daily[day].append(PlannedEvent(day, minute - 3, initiator, "delegation", entity_id,
                                                   "ui", request_id=request_id))
                self.manifest.append({
                    "incident_id": incident_id, "org_id": self.org_id, "actor_id": actor_id,
                    "actor_kind": actor["kind"], "initiator_id": initiator,
                    "origin": fixture.origin, "fixture": fixture.name, "family": fixture.family,
                    "matched": fixture.matched, "pair_id": f"{self.org_id}-{repeat}-{pairing}",
                    "stealth": LEVELS[difficulty], "day": day, "minute": minute,
                    "action": fixture.action, "entity_id": entity_id, "outcome": outcome,
                    "requested_rows": count, "requested_cents": amount,
                })
                daily[day].append(PlannedEvent(day, minute, actor_id, fixture.action, entity_id, source,
                                               count, amount, outcome, field, next_value, incident_id,
                                               request_id if initiator else ""))
                if self.cfg.benign_noise:
                    # Increasing nearby benign work provides three difficulty levels.
                    for offset in range(1, 2 + difficulty * 2):
                        peer = rng.choice(group)
                        decoy = self._pick_entity(rng, peer, fixture.entity, home=(difficulty < 2))
                        decoy_amount = pair_rng.choice((8000, 12000, 18000)) if fixture.action == "refund" else 0
                        daily[day].append(PlannedEvent(day, minute - offset, peer["actor_id"],
                                                       fixture.action, decoy, source, count,
                                                       decoy_amount))
        return daily

    def _business_update(self, plan, target, rng):
        if not target or plan.outcome != "success":
            return {}, 0, 0
        field, proposed = plan.field, plan.next_value
        cash, deal = 0, 0
        if plan.action == "refund":
            cash = max(0, min(plan.amount, target["amount_cents"] - target["refunded_cents"]))
            if cash == 0:
                return {}, 0, 0
            return {"refunded_cents": target["refunded_cents"] + cash}, cash, 0
        if plan.action == "workflow_transition":
            legal = TRANSITIONS.get(target["entity_type"], {}).get(target["status"], ())
            return ({"status": rng.choice(legal)} if legal else {}), 0, 0
        if plan.action == "permission_change" and not field:
            field, proposed = "access_policy", rng.choice(("standard", "limited"))
        if plan.action == "record_edit" and not field:
            if target["entity_type"] == "contact":
                field, proposed = "contact_channel", rng.choice(("primary", "alternate"))
            elif target["entity_type"] == "opportunity":
                adjustment = rng.choice((-10000, 10000, 50000))
                field, proposed = "amount_cents", max(0, target["amount_cents"] + adjustment)
        if field == "amount_cents":
            deal = abs(proposed - target[field])
        return ({field: proposed} if field and target[field] != proposed else {}), cash, deal

    def _emit(self, plan, rng):
        target = self.entities.get(plan.entity_id)
        actor = self.actors[plan.actor_id]
        event_id = f"{self.org_id}-e{len(self.events):08d}"
        day_string = (START_DATE + timedelta(days=plan.day)).isoformat()
        hour, minute = divmod(plan.minute, 60)
        update, cash, deal = self._business_update(plan, target, rng)
        if update:
            before = {key: target[key] for key in update}
            target.update(update)
            target["version"] += 1
            self.receipts.append({"event_id": event_id, "entity_id": target["entity_id"],
                                  "before": before, "after": update, "version": target["version"]})
        record_ids = []
        if target and plan.outcome == "success" and plan.action in {"record_view", "report_export", "api_query"}:
            record_ids = [plan.entity_id]
            if plan.action != "record_view":
                pool = self.type_index[target["entity_type"]]
                count = min(plan.rows - 1, len(pool) - 1)
                record_ids.extend(rng.sample([eid for eid in pool if eid != plan.entity_id], count))
        event = {
            "event_id": event_id, "org_id": self.org_id, "actor_id": plan.actor_id,
            "day": plan.day, "minute": plan.minute, "timestamp": f"{day_string}T{hour:02d}:{minute:02d}:00Z",
            "action": plan.action, "entity_type": target["entity_type"] if target else None,
            "entity_id": plan.entity_id, "outcome": plan.outcome, "source": plan.source,
            "row_count": len(record_ids) or (0 if plan.outcome == "denied" else min(1, plan.rows)),
            "amount_cents": cash if plan.action == "refund" else update.get("amount_cents", 0),
            "actor_region": actor["region"], "record_region": target["region"] if target else None,
            "device_class": rng.choice(("browser", "managed_client")) if plan.source == "ui" else
                            rng.choice(("service_client", "service_client", "batch_client")),
            "request_id": plan.request_id or None,
        }
        self.events.append(event)
        if plan.incident_id:
            self.labels.append({
                "event_id": event_id, "incident_id": plan.incident_id, "org_id": self.org_id,
                "actor_id": plan.actor_id, "day": plan.day, "outcome": plan.outcome,
                "realized_cents": cash, "nominal_value_delta_cents": deal,
                "exposed_records": list(dict.fromkeys(record_ids)), "state_changed": bool(update),
            })
        if record_ids and plan.action in {"report_export", "api_query"} and plan.incident_id:
            self.effects[plan.incident_id] = record_ids
        return target

    def run(self, renderer, incidents=True):
        scheduled = self.schedule(incidents)
        for day in range(self.cfg.days):
            rng = random.Random(stable_seed(self.cfg.seed, self.org_id, day, "activity"))
            def coordinates(item):
                return item.minute, item.actor_id, item.action, item.entity_id

            reserved = {coordinates(item) for item in scheduled[day] if item.incident_id}
            ordinary = [item for item in self._benign(day, rng) if coordinates(item) not in reserved]
            plans = ordinary + [item for item in scheduled[day]
                                if item.incident_id or coordinates(item) not in reserved]
            plans.sort(key=lambda item: (item.minute, item.actor_id, item.action))
            for plan in plans:
                target = self._emit(plan, rng)
                if target and target["entity_type"] == "case" and len(self.notes) < self.cfg.note_limit:
                    event = self.events[-1]
                    fact = {"entity_id": target["entity_id"], "status": target["status"],
                            "language": self.actors[plan.actor_id]["language"]}
                    note = renderer.render(fact, stable_seed(event["event_id"]))
                    self.note_facts.append({"event_id": event["event_id"], **fact})
                    self.notes.append({"event_id": event["event_id"], "note": note})
        return self

    def descriptor(self):
        return {"org_id": self.org_id, "profile": self.ordinal % 4, "industry": self.industry,
                "days": self.cfg.days, "actors": len(self.actors),
                "entities": len(self.entities), "events": len(self.events),
                "incidents": len(self.labels)}


def write_tables(root, name, rows, parquet):
    write_csv(root / f"{name}.csv", rows)
    if parquet:
        import pandas as pd
        pd.DataFrame(rows).to_parquet(root / f"{name}.parquet", index=False)


def generate(config, destination, client=None, cache=None, incidents=True):
    config.checked()
    start = time.perf_counter()
    with new_directory(destination) as root:
        public, private = root / "public", root / "truth"
        public.mkdir()
        private.mkdir()
        renderer = NoteRenderer(client, cache, config.render_validation)
        summaries = []
        for ordinal in range(config.organizations):
            org = Organization(config, ordinal).run(renderer, incidents)
            p, t = public / org.org_id, private / org.org_id
            p.mkdir()
            t.mkdir()
            write_tables(p, "actors", list(org.actors.values()), config.parquet)
            write_tables(p, "records", list(org.entities.values()), config.parquet)
            for kind in ENTITY_TYPES:
                rows = [row for row in org.entities.values() if row["entity_type"] == kind]
                write_tables(p, f"{kind}_records", rows, config.parquet)
            write_tables(p, "relationships", org.links, config.parquet)
            write_jsonl(p / "audit.jsonl", org.events)
            write_jsonl(p / "notes.jsonl", org.notes)
            write_jsonl(t / "initial_records.jsonl", org.initial)
            write_jsonl(t / "event_labels.jsonl", org.labels)
            write_jsonl(t / "state_receipts.jsonl", org.receipts)
            write_jsonl(t / "batch_receipts.jsonl",
                        ({"incident_id": key, "records": values} for key, values in org.effects.items()))
            write_jsonl(t / "scenario_manifest.jsonl", org.manifest)
            write_jsonl(t / "note_facts.jsonl", org.note_facts)
            summaries.append(org.descriptor())
        event_count = sum(row["events"] for row in summaries)
        write_json(root / "manifest.json", {
            "schema_version": 1, "config": config.as_dict(), "organizations": summaries,
            "engine": "deterministic fixtures", "note_model": client.model if client else "templates",
        })
        seconds = time.perf_counter() - start
        write_json(root / "generation_profile.json", {
            "seconds": seconds, "events": event_count, "events_per_second": event_count / max(seconds, 1e-9),
            "note_calls": renderer.calls, "note_tokens": renderer.tokens,
            "note_rejections": renderer.rejected,
            "note_tokens_per_organization": renderer.tokens / config.organizations,
        })
    return Path(destination)
