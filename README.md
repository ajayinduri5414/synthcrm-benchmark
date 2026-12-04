# SynthCRM

SynthCRM generates a fictional CRM with employees, AI-agent service accounts,
a connected integration, linked records, observable audit events, and incident
ground truth. It evaluates account-day ranking under a fixed analyst review
budget. All activity is generated locally from synthetic fixtures.

## Run the benchmark

With Python 3.11 or later, run the following from the extracted project directory.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -e .
    synthcrm run --config configs/quick.json --out outputs/quick

On Windows PowerShell, activate the environment with '.venv\Scripts\Activate.ps1'.
You can use 'python -m synthcrm' in place of 'synthcrm'. The quick profile uses
one seed and verifies the implementation. The paper profile runs five seeds and
writes substantially more local data.

    synthcrm run --config configs/paper.json --out outputs/paper
    python -m unittest discover -s tests -v

Use a fresh output path for each run. The default needs no API key, GPU, CRM
access, or external data.

## Run outputs

| Output | Contents |
| --- | --- |
| corpora/seed-N/manifest.json | Configuration, seed, profiles, and organization counts |
| corpora/seed-N/public/orgNNN/ | Actor roster, linked records, audit events, and notes |
| corpora/seed-N/truth/orgNNN/ | Initial records, state receipts, scenario schedules, synthetic impact labels, and note facts |
| validation/seed-N.json | State replay, label checks, contradiction counts, and privacy screening |
| validation/profile-N.json | Event volumes, action mix, and hour-of-day distribution |
| results/metrics_by_seed.csv | Measures by detector, family, difficulty, actor type, and budget |
| results/metrics_means.csv | Means across generator seeds |
| results/recall_ci.csv | Organization and generator seed cluster recall intervals |
| results/matched_agent_contrasts.csv | Paired mixed-minus-human recall differences for matched agent incidents |
| results/pr_curves.csv | Curve points for primary runs |
| results/splits.json | Train, development, and test organization assignments |
| results/run_cost.csv | Fit and score times and optional model token usage |
| results/weights/ | Reloadable native AccessGraph weights, normalization, and calibration |
| results/paper_tables.md and .tex | Computed paper tables |
| results/*.png and *.pdf | Review-budget, difficulty, and matched-agent figures |

For archival reproducibility, retain the configuration, manifests, dependency
versions, and any model cache. Timing depends on hardware.

## Experimental protocol

| Paper question | Implementation |
| --- | --- |
| RQ1. Are artifacts consistent? | Replay structured writes and validate workflows, relationships, and notes against event-time facts. |
| RQ2. Do labels agree with observed activity? | Locate planned events by independently predeclared coordinates and reconcile effects and receipts. |
| RQ3. Do practitioners find activity plausible? | Export blind paired sessions and analyze supplied ratings. Compare approved real-log aggregates where available. |
| RQ4. How well do detectors rank incidents? | Fit on benign data and evaluate fixed-budget rankings, average precision, and measured impact. |
| RQ5. Does detection transfer to agents? | Compare equal-sized clean training regimes with a common set of test organizations and one review queue. |
| RQ6. How sensitive are results to observability? | Compare visibility modes, refit with selected timing and channel attributes masked, and test a held-out size profile. |
| RQ7. Does learning transfer across corpora? | Normalize supplied datasets to shared features and compare within-corpus and directional transfer results. |
| RQ8. What is the generation cost? | Report throughput, optional tokens, syntactic PII findings, and optional reference-list matches. |

### Detection and ground truth

The corpus has ten named fictional misuse scenarios. Six additional fixtures pair
three comparable workflows across human and agent principals. Matched workflows
share intended case conditions, action, request size, and capture channel.
Actor workload, target record, state-dependent outcome, and exact day can vary.
The generator schedules observations and resulting state changes. It does not
measure how deployed agents respond to malicious input.

An analyst ticket is an active account-day. One fixed budget is applied
per organization per day. Every detector shares the same candidate queue.
Equal scores use a reproducible account-day hash as the tie-breaker.
An incident contributes to recall when its designated event produces a labeled
effect. The CSV includes diagnostic alert counts for attempts and no-effect cases.
Benign-agent false-alert rates exclude known incident account-days. Cash impact
counts modeled refunds applied to CRM state. Changes in recorded deal value
are tracked separately as nominal impact. Optional combined scores in the CSV
weight unique exposed records using the configured per-record costs. Treat
those costs as sensitivity assumptions. Exposed records are set-deduplicated
within a reported slice. The benchmark reports detected impact. It does not
model interventions or estimate prevented loss.

The default native view coarsens batch attribution and hides device class. The
extended view exposes those fields for observability comparisons. The evaluation
has retrospective visibility into the complete account-day. Historical graph
features use previous days. Peer graph observations use the current closed day.

AccessGraph builds an account–record graph and performs fixed mean neighborhood
aggregation before a learned reconstruction network. It uses role and actor-type
normalization fit only on clean training data, with role and population fallback
for unseen groups. Pooled and no-edge variants test these choices. Role
Isolation Forest uses the same observable event stream and roster represented as
account-day features. The sequence baseline is an LSTM trained to predict
activity in four-hour bins. Other baselines are unconditioned Isolation Forest,
a tabular autoencoder, and a threshold-style UEBA score. Use
'replay_accessgraph(data, weights_path)' after 'build(corpus, view="native")'
to replay saved AccessGraph inference.

Intervals resample organizations within generator seeds and resample seeds in
multi-seed runs. They quantify variation within the chosen simulator
distribution. Freeze the experiment settings before a paper run and report
results as measured, including inconclusive transfer gaps.

## Individual commands

    synthcrm generate --config configs/quick.json --out outputs/example-corpus
    synthcrm validate --corpus outputs/example-corpus --out outputs/audit.json
    synthcrm profile --corpus outputs/example-corpus --out outputs/aggregate.json
    synthcrm profile --corpus outputs/example-corpus --usd-per-million-tokens 1.00 --out outputs/cost.json
    synthcrm benchmark --corpora outputs/example-corpus --out outputs/detectors

For Parquet output, install '.[parquet]' and pass '--parquet'. For optional
additional English PII screening, install '.[privacy]' and the English model
required by Presidio and pass '--presidio' to 'validate'. The offline recognizers
search selected identifier patterns. Reference-list matches are screening results
and do not establish model memorization.

### Practitioner and aggregate validation

    synthcrm study-pack --config configs/quick.json --pairs 24 --out outputs/study
    synthcrm study-score --key outputs/study/private/key.csv \
      --responses outputs/rater_1.csv outputs/rater_2.csv --out outputs/study_results.json
    synthcrm compare-real --corpus outputs/example-corpus \
      --approved-aggregates approved_aggregate.json --out outputs/reference_comparison.json

Share the 'share/' directory with reviewers and keep the assignment key private.
Use study-assigned pseudonymous names in completed rating CSV files. The
aggregate comparison accepts an events-per-active-account-day number, normalized
action frequencies, and normalized UTC hourly frequencies keyed by 0–23.
'configs/example_aggregates.json' illustrates the format with artificial
values. Supply approved real summary statistics for an actual comparison.

### Transfer across corpora

    synthcrm normalize --corpus outputs/example-corpus --out outputs/synth_shared.csv
    synthcrm normalize --events external_events.jsonl --mapping external_fields.json \
      --labels external_account_day_labels.csv --out outputs/external_shared.csv
    synthcrm transfer --input SynthCRM=outputs/synth_shared.csv \
      --input External=outputs/external_shared.csv --kind human --out outputs/transfer

A source map translates 'org', 'day', 'actor', 'kind', 'offhours', and 'volume'
to source event fields. Use numeric days, off-hours values of 0 or 1, and a
common volume unit. Label CSVs use 'org,day,actor,kind,label' with 0 for verified
benign rows and 1 for positive rows. Unlabeled rows are excluded from transfer
scoring. Harmonize events and labels for each external corpus before running
the matrix. No external dataset or answer key files are bundled.

### Optional inference

Deterministic English and Spanish note templates are the default. An optional
chat-completions endpoint selects a surface note constrained to an accepted
grammar. Pin the model name and supply a note cache for reproduction.

    synthcrm generate --config configs/quick.json --out outputs/model_notes \
      --note-url http://127.0.0.1:8080/v1 --note-model my-pinned-model \
      --note-cache outputs/note-cache
    synthcrm note-ablation --config configs/quick.json --out outputs/note_ablation.csv \
      --note-url http://127.0.0.1:8080/v1 --note-model my-pinned-model \
      --note-cache outputs/note-cache

Describe the optional LLM as a constrained surface renderer. Both ablation
arms retain the PII pattern screen. Add '--llm-detector URL MODEL [KEY_ENV]'
to 'run' or 'benchmark' for each configured zero-shot comparator. The requests
carry only the supplied synthetic feature summaries. Run hosted model arms
only when you have access to the endpoint and have configured its credential.

## Manuscript

'paper/main.tex' is an IEEEtran starter. From 'paper/', compile it with your
LaTeX installation after generating 'outputs/paper' to include the computed
table. Replace the author placeholder and add interpretation from your
measured results before preparing a submission. Quick-run figures verify the
implementation and are not paper-ready evidence. The project license uses a
generic contributor line for review before a public release.
