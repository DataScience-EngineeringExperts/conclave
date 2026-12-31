# conclave

Last updated: 2026-11-06

A bring-your-own-keys **multi-model council** — a CLI and Python library that
fans a prompt out to several foundation models concurrently (each via *your own*
API keys) and merges their answers into one consolidated response.

Built on conclave's own **provider highway** — an `httpx` async transport behind a
per-provider adapter registry, so there is **no LLM-SDK dependency** — plus `asyncio` for
concurrent fan-out, `rich` for output, and `pydantic` for config.

It is **library-first** (the CLI is a thin shell over the same `Council` you import),
returns **structured results** (per-model latency, token usage, and error capture), and is
**partial-failure resilient** — one provider erroring never aborts the run. Keys are
**bring-your-own**, referenced by environment-variable *name* only — never stored or
logged. Published v1.2 ships six modes: **synthesize** (merge answers into one), **raw** (no merge),
**debate** (multi-round, members revise after seeing peers' anonymized answers), and
**adversarial** (propose → refute → verdict), **vote** (fixed-choice tally), and **elite**
(quality-first independent answers → claim audits → revisions → verdict).
conclave is intentionally lightweight — a small council primitive, not an agent framework.

`conclave-cli` is owned by the [TheDataExperts PyPI organization](https://pypi.org/org/TheDataExperts/).
The existing company-repository Trusted Publisher was preserved on 2026-11-06;
no upload occurred and PyPI remains at 1.3.0. The next normal release must still
prove OIDC upload and provenance; see [publishing status](RELEASING.md#ownership-and-publishing-status--2026-11-06).

**The v1.1 wedge — the execution-traceable council.** Decision/review synthesis runs can yield
**a multi-model council verdict you can inspect — structured, scored for agreement, and
execution-traceable**: a
`CouncilVerdict` exposing agreement, `conflicts`, `minority_reports`, and `provider_votes`;
a deterministic `consensus_score` (arithmetic over the model's clustering, *never* an
LLM-emitted number); and a redacted `ModelHarnessManifest` recording how the run executed and
which model produced the disagreement analysis. The verdict is **default-on**, and the manifest
rides on **every** mode result, including Elite. A constrained-choice **`vote` mode** (`--mode vote --choices ...`) also
shipped in v1.2 (CAC-09 / #3) — distinct from the verdict's `provider_votes`, which score
free-form agreement rather than tally a fixed ballot.

See the canonical spec and design docs:

- [`docs/PRODUCT_DESIGN_DOCUMENT.md`](docs/PRODUCT_DESIGN_DOCUMENT.md) — canonical product
  spec, council modes, security model, roadmap, positioning (the authority doc).
- [`SYSTEM_CONTEXT_DIAGRAM.md`](SYSTEM_CONTEXT_DIAGRAM.md) — system context diagram.
- [`DOCUMENTATION_INDEX.md`](DOCUMENTATION_INDEX.md) — master index of all docs + source.

## Install

```bash
pip install conclave-cli
```

> **Name split (read this once).** The PyPI **distribution** name is
> `conclave-cli` — the name `conclave` on PyPI is an *unrelated* project (a
> blockchain client, not this one). Everything else stays `conclave`: the CLI
> command you type is `conclave`, the package you import is `conclave`, and the
> repo is `conclave`. So:
> `pip install conclave-cli` → run `conclave ...` / `from conclave import Council`.

From a source checkout (for development), install it editable instead:

```bash
# from the repo root
pip install -e .
# or with dev/test extras
pip install -e ".[dev]"
```

Requires Python 3.11+.

## Bring your own keys

`conclave` never stores or hardcodes keys. It reads them from the environment
using each provider's standard variable name:

| Provider   | Friendly name | Default model id            | Env var(s)                       |
|------------|---------------|-----------------------------|----------------------------------|
| xAI        | `grok`        | `xai/grok-4.3`              | `XAI_API_KEY`                    |
| Google     | `gemini`      | `gemini/gemini-2.5-pro`     | `GEMINI_API_KEY` / `GOOGLE_API_KEY` |
| Anthropic  | `claude`      | `anthropic/claude-sonnet-4-6` | `ANTHROPIC_API_KEY`            |
| Perplexity | `perplexity`  | `perplexity/sonar-pro`      | `PERPLEXITY_API_KEY`             |
| OpenAI     | `openai`      | `openai/gpt-4.1`            | `OPENAI_API_KEY`                 |
| Groq       | `groq`        | `groq/llama-3.3-70b-versatile` | `GROQ_API_KEY`                |
| DeepSeek   | `deepseek`    | `deepseek/deepseek-chat`    | `DEEPSEEK_API_KEY`               |
| Mistral    | `mistral`     | `mistral/mistral-large-latest` | `MISTRAL_API_KEY`             |
| Together   | `together`    | `together/meta-llama/Llama-3.3-70B-Instruct-Turbo` | `TOGETHER_API_KEY` |

Every first-class provider above is a **direct vendor key to a direct vendor
endpoint** — conclave never routes through an aggregator. Any other
OpenAI-compatible vendor (including aggregators/routers, which are deliberately
*not* first-class) remains usable config-only via an `endpoints:` entry.

Set whichever you have:

```bash
export XAI_API_KEY=...
export PERPLEXITY_API_KEY=...
```

Any requested provider whose key is absent is **skipped with a warning** — the
council runs with whoever is available. One provider erroring (network/auth)
never kills the run; you still get partial results plus a synthesis of the
survivors.

## Quickstart (CLI)

```bash
# Which providers have a key right now? (never prints key values)
conclave providers

# Fan out to a council and synthesize
conclave ask "Explain CRDTs in two sentences." \
  --council grok,gemini,claude,perplexity --mode synthesize

# Pick the synthesizer explicitly
conclave ask "Compare gRPC vs REST." -c grok,perplexity -s claude

# Raw answers only, no synthesis
conclave ask "Name three sorting algorithms." -c grok,perplexity --mode raw

# Debate: members revise over N rounds after seeing peers' anonymized answers
conclave ask "Is a service mesh worth it for 8 services?" \
  -c grok,gemini,claude --mode debate --rounds 3

# Debate with early-stop: stop before --rounds once answers stop changing
conclave ask "Is a service mesh worth it for 8 services?" \
  -c grok,gemini,claude --mode debate --rounds 5 --converge-threshold 0.95

# Adversarial: one model proposes, the rest refute, the synthesizer judges
conclave ask "Defend event sourcing for this ledger." \
  -c grok,gemini,perplexity --mode adversarial --proposer grok

# Vote: each member picks one labelled choice; plurality winner (or split) is tallied
conclave ask "Which datastore for this workload?" \
  -c grok,gemini,claude --mode vote --choices "Postgres,DynamoDB,MongoDB"

# Elite: independent answers -> claim audits -> revisions -> verdict
conclave ask "Should we adopt a service mesh for 8 services?" \
  -c grok,gemini,claude --mode elite

# Machine-readable output (works for every mode; carries elite phase artifacts too)
conclave ask "..." -c grok,perplexity --mode debate --json

# Durable buffered output for supervisors that may detach before a long run finishes
conclave ask "..." -c grok,gemini,claude --mode adversarial \
  --json --json-output /secure/local/run-result.json
```

`--json-output PATH` is opt-in and available for buffered runs. It atomically
persists the complete result with user-private temporary-file semantics (`0600` on
POSIX) while leaving stdout and exit codes unchanged. The parent directory must
already exist, existing files are replaced atomically, and `--stream` cannot be
combined with durable output. Result files contain the prompt and model answers, so
choose a secure local path. A persistence error still renders normal stdout, then
exits 1.

Published v1.2 mode flags are `--mode synthesize|raw|debate|adversarial|vote|elite`. `--rounds N`
(default 2) is the *maximum* round count for `debate`; `--converge-threshold FLOAT`
(or `--converge`/`--no-converge`) optionally stops a debate early once answers
stabilize round-over-round (off by default — `--rounds` runs in full). `--proposer
NAME` (default: first member) applies to `adversarial`. `--choices "A,B,C"` (two or
more) is required for `vote`. `--synthesizer/-s` overrides the synthesizer *and* the
adversarial judge and Elite's final synthesizer. Every mode's result carries the auditable
`ModelHarnessManifest`.

`--council` accepts either a comma-separated list of friendly names or the name
of a council defined in your config (see below). The built-in `default` council
is all known providers.

### Experimental evaluation (DSE-708)

Offline `conclave eval run` validates a frozen replay and never calls a provider. The live lane
is **paid exploratory only**. Dry-run is the default; execution also requires `--execute`, exact
`--approve-spend-usd 10.00`, and an owner-only `--checkpoint-seal-key-file` containing at least
32 random bytes. Checkpoints use a versioned HMAC-SHA256 seal; the key is never serialized.
Each frozen price entry attests `max_output_bytes_per_token`, so estimates bound inserted UTF-8 bytes. One provider call is in flight, a reservation is persisted before each call, and resume never repeats an
interrupted cell. Smoke checks correctness only, not efficiency or decision quality; outputs
remain paid exploratory, not decision eligible, and separate from the offline 24-task fixture.

```bash
conclave eval plan path/tasks.json path/manifest.json --study-id qa --replicates 2 --seed 19 --roster-size 3
conclave eval run path/manifest.json path/run.json --replay-artifact path/replay.json
conclave eval live path/manifest.json path/tasks.json path/prices.json path/run.json path/checkpoint.json path/receipts.json
conclave eval live path/manifest.json path/tasks.json path/prices.json path/run.json path/checkpoint.json path/receipts.json \
  --execute --approve-spend-usd 10.00 --checkpoint-seal-key-file path/checkpoint-seal.key
```

Add `--stream` to render member (and synthesizer) tokens live as they arrive
(`synthesize`/`raw` modes only):

```bash
conclave ask "Explain CRDTs in two paragraphs." -c grok,gemini,claude --stream
```

Streaming and the non-streaming default produce the **same** final
`CouncilResult`; `--stream` only changes how output is rendered. It is ignored
with `--json` (which always emits the full structured payload), and on a cache
hit the cached text is rendered in one shot rather than as a fake token stream.
`--stream` is rejected for `elite` before any provider call; Elite runs are buffered only.

## Quickstart (library)

```python
from conclave import Council

council = Council(models=["grok", "perplexity"], synthesizer="claude")

# sync
result = council.ask_sync("What is the capital of France?")

# or async
# result = await council.ask("What is the capital of France?")

for answer in result.answers:
    print(answer.name, answer.latency_s, answer.error or answer.answer[:80])

print("SYNTHESIS:\n", result.synthesis)
```

### Elite Decision Protocol

Elite is the quality-first path for consequential decisions. It trades latency and provider
spend for a stronger answer: three concurrent member phases, followed by conclave's existing
synthesis and canonical structured verdict.

1. **Initial:** members answer independently.
2. **Claim audit:** every surviving member audits the anonymized panel for supported,
   conflicting, and externally unverified claims. This compares answers; it does not check sources.
3. **Revision:** survivors revise their own answer using the full anonymized panel and audits.
4. **Final:** conclave synthesizes successful revisions, then applies the existing structured
   verdict and deterministic consensus calculation.

Each member phase has a fixed gate of **three successful responders**. A council larger than
three may lose members and continue while at least three remain. If any gate falls below three,
the protocol stops immediately: `result.elite.completed` is `False`, `failure_reason` names the
failed phase, later phases are not called, and synthesis/verdict extraction do not run. Attempted
answers and failures remain in `initial_answers`, `critiques`, or `revisions`; the CLI exits 1
(and `--json` still emits the full result). This is stricter than the ordinary modes' best-effort
partial-failure behavior by design.

```python
from conclave import Council

council = Council(
    models=["grok", "gemini", "claude", "perplexity"],
    synthesizer="claude",
)

result = council.elite_sync("Should we adopt a service mesh for 8 services?")
# or: result = await council.elite("Should we adopt a service mesh for 8 services?")

if result.elite.completed and result.elite.decision_readiness == "ready":
    print(result.synthesis)
    print(result.verdict)
else:
    print(result.elite.decision_readiness, result.elite.readiness_reasons)

for receipt in result.manifest.receipts:
    print(receipt.phase, receipt.name, receipt.outcome)
```

Elite normally makes up to `3N + 2` calls for `N` members: three concurrent member phases,
one synthesis call, and one verdict-extraction call; a schema repair can raise that to `3N + 3`.
`Council(extract_verdict=False)` removes extraction and leaves readiness `indeterminate`. The
secret-scanned manifest records every attempted member, synthesis, extraction, and repair call
and aggregates reported latency/usage; unknown cost remains `None`. Elite does **not** stream.

`completed` means the three member phases ran successfully; it does not mean the output is ready
to use. `decision_readiness` is separately `ready`, `not_ready`, or `indeterminate`, with
machine-readable `readiness_reasons`; the CLI exits 1 unless readiness is `ready`.

## Execution-traceable verdict

On a decision- or review-style prompt with at least two responding members, conclave
adjudicates the answers into a structured, agreement-scored, execution-traceable **verdict**. It is
**default-on** — no flag needed.

From the CLI, a decision prompt renders a green `VERDICT` panel:

```text
$ conclave ask "Should we adopt a service mesh for 8 services?" -c grok,gemini,claude

╭─ VERDICT (decision) ─────────────────────────────────────────────────────────╮
│ A service mesh is not yet justified for 8 services.                            │
│                                                                                │
│ Start with library-level retries/timeouts and centralized metrics; revisit a   │
│ mesh past ~20 services or when mTLS/traffic-splitting become hard requirements. │
│                                                                                │
│ consensus: strong (0.75) — heuristic: position_cluster_ratio_v1                │
╰────────────────────────────────────────────────────────────────────────────────╯
Conflicts
  • operational cost: not-yet-worth-it (grok, claude) vs worth-it (gemini)
Minority reports
  • gemini: mesh pays off early if you need mTLS everywhere
```

The consensus line is framed as a **heuristic**, never authoritative: the number is plain
arithmetic over the model's clustering of the answers, never a value the model emitted.

The same structure is on the result object:

```python
from conclave import Council

council = Council(models=["grok", "gemini", "claude"])  # verdict is default-on
result = council.ask_sync("Should we adopt a service mesh for 8 services?")

if result.verdict is not None:
    print(result.verdict.verdict_type)  # "decision"
    print(result.verdict.headline)
    print(result.verdict.recommendation)
    print(result.consensus_label, result.consensus_score)  # e.g. "strong" 0.75

    for conflict in result.conflicts:
        print("conflict:", conflict.topic, conflict.position_labels)
    for position in result.verdict.positions:
        print(position.label, "backed by answers:", position.evidence_answer_ids)
    for vote in result.provider_votes:
        print(vote.provider, "->", vote.position_label)  # who voted for what
    for mr in result.minority_reports:
        print("minority:", mr.providers, mr.claim)
else:
    # open-ended / fewer-than-2 members / extraction failure: synthesis is still returned
    print("no verdict:", result.manifest.verdict_absent_reason)
    print(result.synthesis)

# the execution manifest rides on every result — first-class, secret-free
print(result.manifest.verdict_extraction.model_id)  # which model produced the clustering
print(result.manifest.secret_safety)  # "verified_no_secrets"
```

To opt out (e.g. for cost-sensitive runs — the verdict adds one initial synthesizer call and,
when schema repair is needed, one retry), construct with `Council(extract_verdict=False)`;
then `result.verdict` stays `None`.
`conclave ask ... --json` already carries the full structured `verdict` and `manifest`.

**How Conclave counts votes.** The judge groups answers by position. Conclave checks
that every respondent appears exactly once in the votes, and that each position
contains exactly the members who voted for it. Give each council member a distinct
alias, even when several members use the same provider. Repeated or empty aliases
stop the run before any provider call. Conclave fills empty evidence
lists from the corresponding answer IDs and rejects conflicting references. An
explicit `abstain` keeps the judgment visible, withholds the overall score and
leaves Elite marked `not_ready`.

With a complete ballot, the score is the largest group divided by the number of
respondents. A failed or empty reply is excluded. Check the manifest for failures
before interpreting a unanimous score. Agreement reflects the judge's grouping.
It cannot establish whether the judge correctly understood each answer or whether
a research claim is true.

**When a verdict is absent.** Open-ended prompts and panels with fewer than two
respondents can return synthesis alone. An inconsistent ballot gets one repair
attempt. If that attempt fails, `result.verdict` is `None` and the manifest records
the reason. The original answers and available synthesis remain accessible.

### Streaming (synthesize/raw)

`Council.ask_stream` is an async generator that yields incremental `StreamEvent`s
as member (and synthesizer) tokens arrive, then a terminal `done` event carrying
the full `CouncilResult` — the same shape `ask()` returns, so downstream code is
unaffected:

```python
async for event in council.ask_stream("What is the capital of France?"):
    if event.type in ("member_delta", "synthesis_delta"):
        print(event.text, end="", flush=True)  # live token
    elif event.type == "done":
        result = event.result  # full CouncilResult
```

Event types: `member_delta` / `member_done` (per member, interleaved),
`synthesis_delta` / `synthesis_done` (when synthesizing), and the final `done`.
A member that cannot stream, or any mid-stream failure, degrades gracefully —
partial text is preserved and the error lands on that member's `ModelAnswer`,
never raising (the same never-raises contract as `ask`). Streaming applies to
`synthesize`/`raw` only; `debate`/`adversarial`/`vote`/`elite` are not streamed.

### Debate and adversarial modes

```python
council = Council(models=["grok", "gemini", "claude"], synthesizer="claude")

# debate: multi-round, anonymized peers, partial-failure resilient
debate = council.debate_sync("Is P=NP likely false?", rounds=3)  # or: await council.debate(...)
for rnd in debate.rounds:
    print("round", rnd.round_number, [a.name for a in rnd.successful_answers])
print("FINAL:\n", debate.synthesis)

# debate with optional early-stop: stop before `rounds` once answers converge
quick = council.debate_sync("Is P=NP likely false?", rounds=5, converge_threshold=0.95)
print("ran", len(quick.rounds), "rounds; converged:", quick.converged, quick.convergence_score)

# adversarial: propose -> refute -> verdict
adv = council.adversarial_sync("Defend CRDTs for offline-first apps.", proposer="grok")
review = adv.adversarial
if review and review.review_complete:
    print(review.independent_critique_count, "independent critiques")
    print(review.verdict)
else:
    print(adv.synthesis_error or "No usable proposal")
```

`CouncilResult` exposes `mode`, `answers` (per-model `ModelAnswer` with `model_id`,
`latency_s`, `usage`, `error`), `synthesis`, `synthesizer`, `skipped`, plus
`successful_answers` / `failed_answers` helpers. For `debate` it also carries
`rounds` (a list of `DebateRound`, each with per-member `answers`) plus
`converged`/`convergence_score` (set when an early-stop fired); for
`adversarial` it carries `adversarial` (an `AdversarialResult` with `proposer`,
`proposal`, `critiques`, `verdict`). For debate the final round is mirrored into
`answers` and the synthesis into `synthesis`; for adversarial the proposal +
critiques populate `answers` and the verdict mirrors into `synthesis` — so code
written against the v0.1 surface keeps working across every mode.

### Independent criticism in adversarial mode

As of 1.4.2, the judge runs only after a different model returns a nonblank
critique of the actual proposal. A failed proposer may be replaced. The
replacement needs its own critic. A different judge alone cannot fill that role.

* Check `adversarial.review_complete` before acting on a verdict.
  `independent_critique_count` counts distinct usable critics.
  `judge_is_proposer` reports whether the responding judge used the proposal
  model and is null without a judgment. The judge may also be a panel member.
* Aliases and routes with the same model name after the first provider slash
  count once, ignoring case and surrounding whitespace. Different model names
  can still point to the same underlying weights. This check cannot establish
  model lineage or the quality of the critique.
* A proposal with no independent critique retains the attempts in `answers`,
  leaves `adversarial.verdict` and `synthesis` null, and sets `degraded` to true.
  The CLI emits the result and exits **3**. No usable proposal still exits **1**.
  An incomplete review cannot populate the cache. Earlier adversarial cache
  entries are invalidated. Saved reports remain unchanged.

## Synthesizer behavior

The synthesizer is the single model that merges the council's answers (and is the
**judge** in `adversarial` mode and the final consolidator in `debate`). It is
chosen by this precedence, highest first:

1. the `synthesizer=` argument to `Council` (CLI: `--synthesizer/-s`);
2. the `synthesizer:` key in `~/.conclave/config.yml`;
3. the built-in default — **`claude`** (`anthropic/claude-sonnet-4-6`).

```bash
conclave ask "..." --council grok,gemini --synthesizer openai   # override per run
```

**Degradation is observable, never silent.** Synthesis is skipped — and the
reason is always surfaced on the result — in three cases:

| Situation | What happens |
|---|---|
| No usable member answers (all errored/skipped) | `synthesis = None`, `synthesis_error = "no successful member answers…"` |
| Synthesizer has no API key | `synthesis = None`, `synthesis_error = "…has no API key; returning raw answers only"`; member answers preserved |
| Synthesizer call fails | `synthesis = None`, `synthesis_error =` the provider error |

In every case the member answers are returned intact and a warning is logged, so
a caller can reliably detect a non-synthesis with
`result.synthesis is None and result.synthesis_error is not None`. There is **no
path** where concatenated or partial output is silently returned as if it were a
synthesis. In `adversarial` mode the same signal lands on
`adversarial.verdict_error` (mirrored to `synthesis_error`).

**The synthesis prompt is a versioned constant.** The synthesize-mode system
prompt is fixed in code (not built per call); the debate/judge prompts live in
`conclave.prompts`. The whole prompt set carries a version tag,
`conclave.prompts.SYNTHESIS_PROMPT_VERSION`, stamped onto **every**
`CouncilResult` as `result.prompt_version`. A downstream eval or regression suite
can compare it across runs to detect that the synthesis wording changed, instead
of silently attributing the shift to model drift. The test suite pins both the
prompt text and the version, so changing one without the other fails CI.

### Synthesizer failover

One vendor's outage should not strip a run of its synthesis, judge verdict, or structured
verdict. Declare an ordered ladder and conclave tries the next candidate **only when the
previous one failed for an infrastructure reason**:

```bash
conclave ask "Is a service mesh worth it for 8 services?" \
  -c grok,gemini,claude,perplexity --synthesizer "claude>grok>gemini"
```

```yaml
# ~/.conclave/config.yml
synthesizer: claude
synthesizer_chain: [claude, grok, gemini]   # optional; empty means just `synthesizer`
```

| Failure category | Trigger | Next candidate tried? |
|---|---|---|
| `unkeyed` / `unresolved` | no API key in the environment / unknown provider | yes (no network request is made) |
| `auth` | HTTP 401 / 403 | yes |
| `quota` | HTTP 402 / 429 | yes |
| `unavailable` | HTTP 5xx | yes |
| `timeout` / `transport` | deadline, DNS, connection | yes |
| `bad_request` | other HTTP 4xx | **no** — the request was wrong, not the vendor |
| `malformed_response` | 2xx with unusable content | **no** — the model answered |

The rule is deliberately narrow: a model that answered is never second-guessed by another
vendor, so a ladder cannot be used to shop for a verdict. The order is yours; conclave adds
no scoring or health tracking. With `--stream`, failover happens only before the first token
is shown.

Verdict extraction attempts every candidate rather than pre-skipping unkeyed ones (those
attempts fail before any network request), so its receipts stay complete; a candidate that
produced any response — even unusable JSON — is terminal for that role.

**Confidentiality.** A chain widens which vendors receive your prompt: on an infrastructure
failure the same prompt and council answers are sent to the next declared candidate. Declare
only vendors you are willing to have see the prompt.

Every attempt is recorded on the manifest so the receipt answers *who adjudicated, and why
not the primary?*:

```json
"adjudication_succession": [
  {"role": "synthesis", "candidate": "claude", "model_id": "anthropic/claude-sonnet-4-6",
   "attempt_index": 1, "outcome": "failed_over", "failure_category": "quota", "http_status": 429},
  {"role": "synthesis", "candidate": "grok", "model_id": "xai/grok-4.3",
   "attempt_index": 2, "outcome": "success", "failure_category": null, "http_status": null}
]
```

`result.synthesizer` names the candidate that actually adjudicated. A run adjudicated by a
successor can exit `0`. A failed ladder or missing independent critique with a usable
proposal exits `3` (`degraded`). A run
whose primary adjudicator did not adjudicate for an infrastructure reason — no key, auth,
quota, 5xx, timeout, network — or whose ladder was exhausted, is never written to the result
cache (buffered or `--stream`) — a cache hit must never pin a result the primary did not
produce, nor replay an outage after it ends.

## Config (optional)

Create `~/.conclave/config.yml` to add models, define named councils, and set a
default synthesizer. It references providers by **name only** — never keys.

```yaml
models:
  grok: xai/grok-4.3
  claude: anthropic/claude-sonnet-4-6
councils:
  default: [grok, gemini, claude, perplexity]
  fast: [grok, perplexity]
synthesizer: claude
synthesizer_chain: [claude, grok]   # optional: ordered failover ladder
```

Then: `conclave ask "..." --council fast`.

## Result cache (optional, off by default)

Repeated or eval runs can be served from an on-disk cache instead of re-calling
the providers. It is **off by default** and **never persists API keys** — the
cache key is a SHA-256 over a canonical identity covering prompt, mode, ordered resolved
models, synthesizer/judge, generation/mode settings, verdict-extraction behavior, sanitized
custom-endpoint fingerprints, source-bundle digest, and cache/protocol/prompt/schema versions.
No key value or raw endpoint URL reaches the identity or stored payload; incompatible older
cache envelopes are misses, not migrated results.

Enable it per run with `--cache` (or disable a config default with `--no-cache`):

```bash
conclave ask "..." --council fast --cache
```

or set a default in `~/.conclave/config.yml`:

```yaml
cache: true
```

A cache hit returns the prior `CouncilResult` with `cached: true` set and does
not touch the network. Entries live under `$XDG_CACHE_HOME/conclave` (else
`~/.cache/conclave`); a corrupt or unreadable entry is treated as a miss and
never crashes a run.

## Test

```bash
pytest
```

The suite mocks the httpx transport, so it needs no network and no API keys.

## Scientific review and API changes

Generate a separate review profile, compare model catalogs and detect changes to API methods and usage fields. These commands leave your normal council unchanged.

```bash
conclave science profile > science.yml
CONCLAVE_CONFIG="$PWD/science.yml" conclave providers
conclave science discover --provider openai > current.json
conclave science watch previous.json current.json
```

The profile command is offline. Discovery requests model metadata using the provider's configured environment variable. The watcher compares two local catalogs or two OpenAPI 3 JSON documents. Keep the last known good snapshot until you have reviewed the report. See the [science guide](docs/science.md) for exit codes, provider settings, Bedrock Converse and evaluation budgets.

## Extending: custom OpenAI-compatible providers

conclave's provider layer is an adapter registry over a single `httpx` transport
(`resolve_adapter` in `src/conclave/adapters/`). The first-class providers are
adapters; adding a *new* provider family is one registration. Adding any
**OpenAI-compatible** endpoint (a local server, a gateway, another vendor's
`/chat/completions`, or an aggregator/router you choose to use) needs **no code** —
just an `endpoints:` entry in your config that names the base URL and the env-var
that holds its key:

```yaml
endpoints:
  myllm:
    completions_url: https://my-gateway.internal/v1/chat/completions
    env_var: MYLLM_API_KEY
models:
  mymodel: myllm/some-model-id
```

The endpoint is referenced by **name only**; the key value is read from `MYLLM_API_KEY`
at call time and never stored in config or results.
