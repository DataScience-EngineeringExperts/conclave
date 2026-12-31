# Scientific review and API compatibility

## Choose a panel

Generate a separate configuration in a fresh directory. Keep it separate from your existing settings.

```bash
conclave science profile > science.yml
export CONCLAVE_CONFIG="$PWD/science.yml"
conclave providers
```

| Council | Reviewers |
|---|---|
| `science_core` and the generated profile's default | GPT-6.3 Astra, Claude Fable 5.2, GLM-5.4 |
| `science_challenge` | Core plus Grok 4.7 and Kimi K3.1 Pro |
| `science_comparison` | DeepSeek V4 Pro, Qwen3.8 Max, MiniMax M4 |

The profile references `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `FIREWORKS_API_KEY`, `XAI_API_KEY` and `DEEPSEEK_API_KEY`. The first three serve the core panel. Existing settings still apply outside the profile. The listed models are candidates for comparison. Check availability and permitted use first.

The following command **makes paid provider calls**. Use only material you can send to every selected service.

```bash
conclave ask "The second paper reanalyzed the first dataset. Do these papers describe two independent collections? Cite the decisive fact." --council science_core --mode elite
```

Astra also synthesizes answers in this example. Use a separate blinded reviewer to assess accuracy. A council member's vote and a later summary of the same answer are dependent observations. Compare single-model revision and repeated sampling on the same evidence before crediting collaboration. Keep search and evidence collection outside the blinded trial.

The generated profile disables caching and sets `max_output_tokens` to 8192 **per call**. Explicit stage limits take precedence. Ordinary `ask` has no study-level spending ceiling. Elite needs at least three successful responses per required phase. Treat failures as part of the result.

## Check for changes

```bash
conclave science discover --provider fireworks > first.json
# On a later run, keep the old snapshot and write a new one.
conclave science discover --provider fireworks > second.json
conclave science watch first.json second.json
conclave science watch api-before.json api-after.json
```

Discovery reads model lists from the selected provider, or all five by default. It reports pinned, missing and other listed IDs. A listing does not establish successful inference, price or suitability. An unconfigured or failed source is marked separately. Exit 1 means a source could not be read or an expected ID was absent. No paid inference is attempted. Review provider-specific or private IDs before sharing a catalog.

The offline watcher compares two discovery outputs or two OpenAPI 3 JSON exports, up to 16 MiB each. It checks methods, paths, request parameters, nested fields including usage, media, status codes, required fields and types. It follows local references only. It cannot certify behavioral compatibility, pricing, undocumented changes, enum semantics or arbitrary schema compositions.

| Exit | Interpretation |
|---|---|
| 0 | No material warning. Review any additions. |
| 1 | Possible breaking change or incomplete observation. Inspect `changes` and the relevant provider documentation. |
| 2 | Invalid or unreadable input. Keep the last good baseline. |

Compare the report with the previous report to avoid repeating unresolved warnings. Do not infer deletion from a catalog outage. Schedule these commands externally if desired. Never let a listing change a live panel automatically.

## Provider behavior

- GPT-6 uses [Responses](https://developers.openai.com/api/docs/guides/migrate-to-responses) with `store: false`. Older OpenAI aliases retain their existing Chat Completions path.
- [Claude Fable 5.2](https://platform.claude.com/docs/en/models/fable-5-2/migration-guide), Opus 5.6 and Sonnet 5.6 omit sampling parameters and use native JSON formatting for structured answers.
- [Fireworks](https://docs.fireworks.ai/api-reference/post-chatcompletions) uses a custom Chat Completions endpoint. Preserve the full account-qualified model ID.
- [Bedrock Converse](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html) is an optional buffered text route. Configure one alias per endpoint. This example uses an existing Bedrock bearer key environment variable. No AWS SDK, SigV4 signing, new access agreement or automatic region selection is involved.

```yaml
endpoints:
  awsreview:
    protocol: bedrock-converse
    completions_url: https://bedrock-runtime.us-east-1.amazonaws.com/model/mistral.mistral-large-3-675b-instruct/converse
    env_var: AWS_BEARER_TOKEN_BEDROCK
models:
  mistralreview: awsreview/mistral.mistral-large-3-675b-instruct
```

Use the same region and model or inference-profile ID for which you have access. Both Responses and Converse use the buffered fallback when streaming is requested.

## Plan a comparison

```bash
conclave eval plan tasks.json manifest.json --study-id science --roster-size 3
```

This produces an offline plan. The optional panel size sets a budget floor for the six modes. Three members need at least 4,736 output tokens across the full Elite cell, five need 6,528. An explicitly smaller value fails before writing. Without a panel size, legacy replay budgets remain available. The offline plan does not bind a live roster or authorize spending. Freeze the exact roster, revisions, prices, evidence and spending ceiling separately before any live study.
