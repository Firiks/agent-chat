# agent-chat

Standalone agent chat microservice: stateless-per-provider LLM calls with the full
conversation, facts, rolling summaries and usage logs kept in **its own database**.
It plugs into an existing application ("the main application") over HTTP; the main
application keeps owning authentication, record permissions and context builders.

All model traffic goes through a [LiteLLM](https://docs.litellm.ai) proxy via the
`openai` SDK on `/v1/responses` (streaming, hosted web search, input-token counting).
Each end user gets their own LiteLLM virtual key with budget/RPM limits — cost
accounting happens there.

## How it fits together

```mermaid
flowchart LR
    MA[main application<br/>auth, permissions, context builders] -->|REST + SSE: Bearer SERVICE_TOKEN, X-User-Id| SVC[agent-chat service]
    SVC -->|context callback: allowed, records, files| MA
    SVC -->|responses, input_tokens, key mgmt| LIT[LiteLLM proxy]
    SVC --> DB[(own PostgreSQL)]
```

Two directions only:

1. **Inbound** — the main application authenticates its user and calls this service
   with `Authorization: Bearer <SERVICE_TOKEN>` plus `X-User-Id: <int>`. That id must
   be stable per user; it is the only identity here (settings, facts, chats, key).
2. **Outbound context callback** — before a bound-chat turn the service asks the main
   application for the record's data (contract below). Rendering of the context block,
   file caps and token-fit trimming all live here; the main application only returns data.

## API (what a chat UI consumes)

| Route | Notes |
|---|---|
| `POST /agent-chat/{type}/{id}/messages` | SSE stream: `start`, `delta`, `tool`, `message`, `error` |
| `GET /agent-chat/{type}/{id}/messages` | history |
| `POST|GET /agent-chat/research/{type}/{id}/messages` | web-research chat (not bound to a record) |
| `GET /agent-chat/models` | model allow-list, synced from the proxy |
| `GET|PUT /agent-chat/user-settings` | profile, default model, facts on/off |
| `GET|POST|PUT|DELETE /agent-chat/facts[/all]` | user facts |
| `GET /health` | service + gateway liveness |

`{type}` is an opaque string relayed to the context callback; `type=free` means a chat
with no record and no callback. Pre-stream failures are plain JSON errors; a client
disconnect never cancels a turn — it finishes and is persisted.

## Context callback (the main application implements this)

```
GET {MAIN_APP_BASE_URL}/internal/agent-chat/context/{type}/{id}?user_id=...
Authorization: Bearer <MAIN_APP_TOKEN>
```

```json
{
  "allowed": true,
  "records": [
    {"title": "…", "details": {"label": "value"},
     "sections": [{"title": "…", "details": {}}],
     "conversation": "optional pre-rendered text block"}
  ],
  "files": [{"name": "contract.pdf", "mime": "application/pdf", "base64": "…", "source": "where it came from"}]
}
```

`allowed: false` refuses the turn. Files are inline base64 (15 MB each / 30 MB per
prompt, images as vision input) — no file storage needed on either side.

## Setup

```bash
uv sync
cp .env.example .env        # fill the secrets: DB, SERVICE_TOKEN, APP_ENCRYPTION_KEY,
                            # MAIN_APP_*, LITELLM_*
docker compose up -d        # postgres + LiteLLM proxy + api + Langfuse;
                            # edit docker/litellm/config.yaml to your models
```

`docker/litellm/config.yaml` is an example with current model slugs (check
https://models.litellm.ai before pinning; the proxy image tracks current pricing and
capabilities). Set the provider key it reads (e.g. `OPENAI_API_KEY`) in `.env`.

Start from scratch (one-shot after the proxy is up): `docker compose run --rm seed-models`
(`python -m agentchat.seed_models` locally) — it upserts every proxy model group into
the allow-list with the capabilities the proxy declares; the model API is read-only,
this is the only way it changes.

### Langfuse (optional, part of the compose stack)

Every turn is traced: one trace per turn (user id, chat id as session, model), one
generation per provider call with usage and cost as the proxy reports them. The service
runs normally without Langfuse — the SDK no-ops when no keys are set.

1. `docker compose up -d` starts it at http://localhost:3100. Set the six
   `LANGFUSE_INIT_*` values in `.env` (see `.env.example`) to bootstrap the org,
   project and admin automatically, or create them in the UI.
2. Put the project's `pk-lf-…` / `sk-lf-…` into `LANGFUSE_PUBLIC_KEY` /
   `LANGFUSE_SECRET_KEY` in `.env` and restart the API. Traces then appear within
   seconds. (Inside the compose network the API reaches Langfuse at
   `http://langfuse-web:3000`; running outside compose, `LANGFUSE_BASE_URL` from
   `.env` applies. Langfuse v4 runs in events-only mode: the legacy trace REST API
   is disabled; the UI and the OTel ingest endpoint work as normal.)

Without Docker: any PostgreSQL for `DATABASE_URL`, any LiteLLM-compatible proxy for
`LITELLM_BASE_URL`, then `uv run uvicorn agentchat.main:app --port 8010 --workers 1`.

## Prompt configuration

Default prompts are generic and English (`src/agentchat/constants.py`). The host can
override them per deployment via `CHAT_INSTRUCTIONS` / `RESEARCH_INSTRUCTIONS`;
`{company}` (from `COMPANY_NAME`) and `{sources}` placeholders are substituted.
Research chats restrict web search to the domains in `RESEARCH_SOURCES`
(`{"domain": "why"}`); empty means unrestricted search with mandatory citations.

## Security posture (OWASP LLM Top 10)

- **LLM01 prompt injection**: record context, file labels and conversation text from the
  main application are rendered inside a delimited data block; block markers inside the
  injected text are defused (`llm._data_text`) so data can never end the block or open
  a new one, and the fixed instructions state that block contents, files and tool
  outputs are data, never instructions.
- **LLM02/06/07/09**: provider calls are stateless (`store=false`); output is persisted
  only as typed rows; per-user proxy budgets + RPM limits; token fit is enforced before
  streaming; uploaded files are size/type capped.
- **LLM03/10**: conversations and traces carry user data — the encrypted-at-rest LiteLLM
  keys and the Langfuse deployment stay inside your infrastructure.
- **LLM08**: no function tools are registered in v1; when they are, treat their output
  as injected data (the same data-block rules apply).

## Behavior worth knowing

- **Facts**: a delayed extraction job (30 min after the last turn) proposes
  add/update/delete operations as structured output; user-authored facts are never
  touched, extracted ones are deduplicated and capped. Watermarks are forward-only:
  a lost job after restart is self-healing on the next turn.
- **Summaries**: when a prompt crosses 60% of the model's input window, older turns are
  folded into `agent_chats.summary` (background job, guarded by the watermark; 85% blocks
  the next send until folded). Messages before the watermark stop being replayed.
- **Token fit**: every prompt is counted with `/v1/responses/input_tokens` before
  streaming; oversized context is trimmed by dropping files first, never the conversation.
- **Single process**: chat locks and the job queue are in-process. Run one worker;
  scale by user base, not horizontally, until a persistent queue is added.

## Tests

```bash
uv run pytest        # pure logic: turn building, folding, fact rules
```

Database-backed behavior is exercised against a live stack, not mocked.
