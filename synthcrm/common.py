"""Shared settings, serialization, and independent random streams."""

import csv
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    seed: int = 1483
    organizations: int = 9
    days: int = 16
    humans: int = 12
    agents: int = 8
    accounts: int = 24
    events_per_actor_day: int = 5
    incident_repeats: int = 1
    note_limit: int = 30
    benchmark_seeds: tuple = (1483,)
    review_budgets: tuple = (3, 5, 10)
    record_cost_cents: tuple = (100, 1000, 5000)
    bootstrap_samples: int = 100
    industries: tuple = ("Retail", "Logistics", "Software")
    regions: tuple = ("North", "South", "East", "West")
    languages: tuple = ("en", "es")
    profiles: bool = True
    benign_noise: bool = True
    render_validation: bool = True
    parquet: bool = False

    @classmethod
    def load(cls, path=None):
        data = read_json(path) if path else {}
        for name in ("benchmark_seeds", "review_budgets", "record_cost_cents", "industries", "regions", "languages"):
            if name in data:
                data[name] = tuple(data[name])
        return cls(**data).checked()

    def checked(self):
        lower = dict(organizations=6, days=8, humans=6, agents=6, accounts=12,
                     events_per_actor_day=2, incident_repeats=1, note_limit=0,
                     bootstrap_samples=10)
        for name, minimum in lower.items():
            actual = getattr(self, name)
            if type(actual) is not int or actual < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        if len(self.regions) < 2 or len(set(self.regions)) != len(self.regions):
            raise ValueError("Specify at least two distinct regions")
        if not self.industries or not self.languages or not set(self.languages) <= {"en", "es"}:
            raise ValueError("Industries and languages are required; fixture languages are en and es")
        for name, values in (("benchmark_seeds", self.benchmark_seeds),
                             ("review_budgets", self.review_budgets),
                             ("record_cost_cents", self.record_cost_cents)):
            if not values or any(type(v) is not int or v < 1 for v in values):
                raise ValueError(f"{name} requires positive integers")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must contain unique values")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if any(seed >= 2**32 for seed in self.benchmark_seeds):
            raise ValueError("benchmark_seeds must fit in 32 bits")
        return self

    def as_dict(self):
        return asdict(self)


def stable_seed(*parts):
    material = json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2s(material, digest_size=4).digest(), "big")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def rows_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def rows_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


@contextmanager
def new_directory(destination):
    """Publish a complete output directory by rename."""
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        yield staging
        if target.exists():
            raise FileExistsError(f"Output already exists: {target}")
        os.rename(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
