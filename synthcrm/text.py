"""Reproducible fact-based notes and optional chat-completions inference."""

import hashlib
import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .common import write_json

ALLOWED_TAILS = {
    "en": ("The record is available for routine review.", "The current entry is on file.",
           "The entry is ready for standard review."),
    "es": ("El registro está disponible para revisión.", "La entrada está archivada.",
           "La entrada está lista para revisión."),
}

RECOGNIZERS = {
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<![0-9A-Za-z])(?:\+?1[- .]?)?\(?[2-9]\d{2}\)?[- .]\d{3}[- .]\d{4}\b"),
    "us_ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "payment_card_candidate": re.compile(r"(?<![0-9A-Za-z])(?:\d[ -]?){13,19}(?![0-9A-Za-z])"),
}


def pii_hits(text):
    return {tag: len(matches) for tag, rx in RECOGNIZERS.items() if (matches := rx.findall(text))}


def allowed_notes(fact):
    if fact["language"] == "es":
        base = f'Registro {fact["entity_id"]}; estado {fact["status"]}.'
    else:
        base = f'Record {fact["entity_id"]}; status {fact["status"]}.'
    return (base,) + tuple(f"{base} {tail}" for tail in ALLOWED_TAILS[fact["language"]])


def note_valid(text, fact):
    return " ".join(text.split()) in allowed_notes(fact) and not pii_hits(text)


class ChatClient:
    """Request a synthetic-text completion from a user-selected HTTP service."""

    def __init__(self, base_url, model, key_env=None, timeout=30):
        parsed = urllib.parse.urlparse(base_url)
        if not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Model endpoint must be a base URL without user info, query, or fragment")
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("Use HTTPS or a loopback HTTP endpoint")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.key = os.environ.get(key_env) if key_env else None
        if key_env and not self.key:
            raise ValueError(f"Set the environment variable {key_env}")
        self.timeout = timeout

    def complete(self, system, user, max_tokens=150):
        spec = {"model": self.model, "messages": [{"role": "system", "content": system},
                                                {"role": "user", "content": user}],
                "temperature": 0, "max_tokens": max_tokens}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = urllib.request.Request(self.url, json.dumps(spec).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
            text = body["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty completion")
            return text.strip(), int(body.get("usage", {}).get("total_tokens", 0) or 0)
        except (urllib.error.URLError, socket.timeout, KeyError, IndexError, ValueError, TypeError) as exc:
            raise RuntimeError(f"Completion failed ({type(exc).__name__}) for {self.model}") from exc


class NoteRenderer:
    """Generate notes from fixed facts with a strict accepted-text grammar."""

    def __init__(self, client=None, cache_dir=None, validate=True):
        self.client = client
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.validate = validate
        self.tokens = 0
        self.rejected = 0
        self.calls = 0
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def render(self, fact, variant):
        allowed = allowed_notes(fact)
        fallback = allowed[variant % len(allowed)]
        if not self.client:
            return fallback
        identity = [self.client.url, self.client.model, fact, self.validate, "notes-v1"]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(cached, str):
                raise ValueError(f"Invalid note cache entry: {path.name}")
            if self.validate and not note_valid(cached, fact):
                raise ValueError(f"Invalid note cache entry: {path.name}")
            return cached
        for _ in range(2):
            self.calls += 1
            text, tokens = self.client.complete(
                "Choose and reproduce exactly one approved synthetic note. Output the selected sentence only.",
                json.dumps({"fact": fact, "approved_notes": allowed}, ensure_ascii=False),
            )
            self.tokens += tokens
            if pii_hits(text):
                self.rejected += 1
                continue
            if not self.validate or note_valid(text, fact):
                result = text
                break
            self.rejected += 1
        else:
            result = fallback
        if path:
            temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
            write_json(temporary, result)
            os.replace(temporary, path)
        return result
