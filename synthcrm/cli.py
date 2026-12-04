"""Command line entry points for the reproducible SynthCRM pipeline."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

from .audit import validate
from .benchmark import benchmark
from .common import Config, new_directory, read_json, write_csv, write_json
from .features import aggregate
from .models import DEFAULT_MODELS
from .sim import generate
from .study import compare_real, pack, score_study
from .text import ChatClient
from .transfer import matrix, normalize_events, normalized_synth


def _client(url, model, key_env=None):
    if bool(url) != bool(model):
        raise ValueError("Provide both a model URL and model name.")
    return ChatClient(url, model, key_env) if url else None


def _note_client(args):
    return _client(args.note_url, args.note_model, args.note_key_env)


def _llm_clients(args):
    clients = []
    for settings in args.llm_detector:
        url, model, *tail = settings
        if len(tail) > 1:
            raise ValueError("Use --llm-detector URL MODEL [KEY_ENV].")
        clients.append(_client(url, model, tail[0] if tail else None))
    if len({client.model for client in clients}) != len(clients):
        raise ValueError("Specify distinct names for optional LLM detectors.")
    return clients


def _config_args(parser):
    parser.add_argument("--config", type=Path, help="JSON path, defaults to quick settings")
    parser.add_argument("--parquet", action="store_true", help="Also export Parquet, requires the parquet extra")


def _render_args(parser):
    parser.add_argument("--note-url", help="Base URL of an approved chat-completions model")
    parser.add_argument("--note-model", help="Pinned completion model name")
    parser.add_argument("--note-key-env", help="Name of the environment variable holding an optional API key")
    parser.add_argument("--note-cache", type=Path, help="Persistent synthetic note cache")


def _evaluate_args(parser):
    parser.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--core-only", action="store_true", help="Skip observability and profile sensitivity runs")
    parser.add_argument("--llm-detector", nargs="+", action="append", default=[],
                        metavar="VALUE", help="Optional URL MODEL [KEY_ENV], repeat for more models")


def parser():
    command = argparse.ArgumentParser(prog="synthcrm", description=__doc__)
    sub = command.add_subparsers(dest="command", required=True)

    generate_cmd = sub.add_parser("generate", help="Generate a seeded fictional CRM corpus")
    _config_args(generate_cmd)
    _render_args(generate_cmd)
    generate_cmd.add_argument("--out", required=True, type=Path)
    generate_cmd.add_argument("--benign-only", action="store_true")
    generate_cmd.add_argument("--no-profiles", action="store_true")
    generate_cmd.add_argument("--no-benign-noise", action="store_true")
    generate_cmd.add_argument("--disable-note-validation", action="store_true")

    verify = sub.add_parser("validate", help="Audit CRM state, event labels, rendered text, and PII")
    verify.add_argument("--corpus", required=True, type=Path)
    verify.add_argument("--out", type=Path)
    verify.add_argument("--presidio", action="store_true")
    verify.add_argument("--reference-list", type=Path, help="Optional one-value-per-line reference list")

    bench = sub.add_parser("benchmark", help="Train and score detectors on existing corpora")
    bench.add_argument("--corpora", nargs="+", type=Path, required=True)
    bench.add_argument("--out", type=Path, required=True)
    _evaluate_args(bench)

    run = sub.add_parser("run", help="Generate, validate, and evaluate every configured seed")
    _config_args(run)
    _render_args(run)
    _evaluate_args(run)
    run.add_argument("--out", type=Path, required=True)

    prof = sub.add_parser("profile", help="Compute aggregate workflow and audit statistics")
    prof.add_argument("--corpus", required=True, type=Path)
    prof.add_argument("--out", required=True, type=Path)
    prof.add_argument("--usd-per-million-tokens", type=float, help="Optional blended model pricing")

    ablation = sub.add_parser("note-ablation", help="Compare the default note gate against ungated rendering")
    _config_args(ablation)
    _render_args(ablation)
    ablation.add_argument("--out", required=True, type=Path)

    study = sub.add_parser("study-pack", help="Generate paired blinded sessions and a separate key")
    _config_args(study)
    study.add_argument("--full", type=Path, help="Existing full corpus, supply with --ablated")
    study.add_argument("--ablated", type=Path, help="Existing ablation corpus, supply with --full")
    study.add_argument("--pairs", type=int, default=24)
    study.add_argument("--out", type=Path, required=True)
    study.add_argument("--seed", type=int, default=3141)

    analyze = sub.add_parser("study-score", help="Summarize completed blinded practitioner ratings")
    analyze.add_argument("--key", type=Path, required=True)
    analyze.add_argument("--responses", type=Path, required=True, nargs="+")
    analyze.add_argument("--out", type=Path, required=True)

    reference = sub.add_parser("compare-real", help="Compare with approved aggregate statistics")
    reference.add_argument("--corpus", required=True, type=Path)
    reference.add_argument("--approved-aggregates", required=True, type=Path)
    reference.add_argument("--out", required=True, type=Path)

    convert = sub.add_parser("normalize", help="Export shared account-day features for transfer")
    source = convert.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", type=Path)
    source.add_argument("--events", type=Path)
    convert.add_argument("--mapping", type=Path)
    convert.add_argument("--labels", type=Path)
    convert.add_argument("--out", required=True, type=Path)

    transfer_cmd = sub.add_parser("transfer", help="Score a matrix of normalized synthetic datasets")
    transfer_cmd.add_argument("--input", action="append", required=True, metavar="NAME=CSV")
    transfer_cmd.add_argument("--kind", choices=("human", "agent", "integration"))
    transfer_cmd.add_argument("--budget", type=int, default=10)
    transfer_cmd.add_argument("--out", required=True, type=Path)
    return command


def _configured(args):
    config = Config.load(args.config)
    return replace(config, parquet=True) if args.parquet else config


def _run(args):
    config = _configured(args)
    client = _note_client(args)
    clients = _llm_clients(args)
    with new_directory(args.out) as staging:
        corpus_dir = staging / "corpora"
        audit_dir = staging / "validation"
        corpus_dir.mkdir()
        audit_dir.mkdir()
        corpora = []
        for seed in config.benchmark_seeds:
            path = corpus_dir / f"seed-{seed}"
            generate(replace(config, seed=seed), path, client, args.note_cache)
            findings = validate(path)
            if not findings["passed"]:
                raise ValueError(f"Corpus validation failed for seed {seed}: {findings['examples'][:3]}")
            write_json(audit_dir / f"seed-{seed}.json", findings)
            write_json(audit_dir / f"profile-{seed}.json", aggregate(path))
            corpora.append(path)
        benchmark(corpora, staging / "results", args.models, not args.core_only, clients)


def _note_ablation(args):
    config = _configured(args)
    client = _note_client(args)
    if not client:
        raise ValueError("The note ablation needs a completion model. Template notes use the same grammar in both arms.")
    with tempfile.TemporaryDirectory(prefix="synthcrm-notes-") as tmp:
        work = Path(tmp)
        rows = []
        for name, validate_notes in (("grammar_gate", True), ("ungated", False)):
            path = work / name
            generate(replace(config, render_validation=validate_notes), path, client, args.note_cache)
            result = validate(path)
            rows.append({"arm": name, "notes": result["counts"].get("notes", 0),
                         "findings_per_10000_notes": result["note_findings_per_10000_notes"],
                         "privacy_findings": sum(result["privacy_findings"].values())})
        write_csv(args.out, rows)


def main(argv=None):
    argparser = parser()
    args = argparser.parse_args(argv)
    command = args.command
    try:
        if command == "generate":
            config = replace(_configured(args), profiles=not args.no_profiles,
                             benign_noise=not args.no_benign_noise,
                             render_validation=not args.disable_note_validation)
            generate(config, args.out, _note_client(args), args.note_cache, not args.benign_only)
        elif command == "validate":
            references = args.reference_list.read_text(encoding="utf-8").splitlines() if args.reference_list else ()
            result = validate(args.corpus, presidio=args.presidio, forbidden_values=references)
            if args.out:
                write_json(args.out, result)
            else:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            if not result["passed"]:
                raise SystemExit(1)
        elif command == "benchmark":
            benchmark(args.corpora, args.out, args.models, not args.core_only, _llm_clients(args))
        elif command == "run":
            _run(args)
        elif command == "profile":
            result = aggregate(args.corpus)
            usage = read_json(args.corpus / "generation_profile.json")
            if args.usd_per_million_tokens is not None:
                price = args.usd_per_million_tokens
                if not 0 <= price < float("inf"):
                    raise ValueError("Pricing must be finite and nonnegative.")
                usage["estimated_usd"] = usage["note_tokens"] * price / 1_000_000
                usage["estimated_usd_per_organization"] = usage["note_tokens_per_organization"] * price / 1_000_000
            write_json(args.out, {**result, "generation": usage})
        elif command == "note-ablation":
            _note_ablation(args)
        elif command == "study-pack":
            if bool(args.full) != bool(args.ablated):
                raise ValueError("Supply both existing corpora or generate both from --config.")
            if args.full:
                pack(args.full, args.ablated, args.out, args.pairs, args.seed)
            else:
                config = _configured(args)
                with tempfile.TemporaryDirectory(prefix="synthcrm-study-") as tmp:
                    full, ablated = Path(tmp) / "full", Path(tmp) / "ablated"
                    generate(config, full, incidents=False)
                    generate(replace(config, profiles=False, benign_noise=False), ablated, incidents=False)
                    pack(full, ablated, args.out, args.pairs, args.seed)
        elif command == "study-score":
            score_study(args.key, args.responses, args.out)
        elif command == "compare-real":
            compare_real(args.corpus, args.approved_aggregates, args.out)
        elif command == "normalize":
            if args.corpus:
                normalized_synth(args.corpus, args.out)
            elif args.mapping and args.labels:
                normalize_events(args.events, args.mapping, args.labels, args.out)
            else:
                raise ValueError("External events require --mapping and --labels.")
        elif command == "transfer":
            entries = [item.split("=", maxsplit=1) for item in args.input]
            if any(len(item) != 2 or not all(item) for item in entries):
                raise ValueError("Use --input NAME=CSV.")
            if len({item[0] for item in entries}) != len(entries):
                raise ValueError("Transfer input names must be unique.")
            matrix(dict(entries), args.out, args.kind, args.budget)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        argparser.exit(2, f"synthcrm: {exc}\n")
    output = getattr(args, "out", None)
    if output:
        print(f"Wrote {output}", file=sys.stdout)
