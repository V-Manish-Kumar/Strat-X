# STRAT-X API Reference (`/api/v1`)

The [OpenAPI 3.1 contract](contracts/openapi.v1.json) covers 120 paths, 131 operations and 21 component schemas with legacy routes disabled. Interactive Swagger UI (`/docs`) and ReDoc (`/redoc`) are enabled by configuration (`STRATX_API_DOCS_ENABLED=true` in development).

## Standardized Error Envelope

All error responses (`400`, `401`, `403`, `404`, `409`, `413`, `422`, `429`, `500`, `503`) return a machine-readable JSON object instead of HTTP `200`:

```json
{
  "error": {
    "code": "AUTHORIZATION_DENIED",
    "message": "Missing required permission `workflows:review`.",
    "request_id": "req_01ba43d56943",
    "details": {}
  }
}
```

Unsupported corpus capabilities (e.g., STL `site-preferences`, `rotations`, `retakes`, projectile `landing`/`effect` coordinates, `FIRE`/`PURCHASE`/`EQUIP` events, `site`/`strategy`/`IN_ROUND` predictions) fail closed deterministically with explicit HTTP `422` (`UNSUPPORTED_CAPABILITY` / `DATA_VALIDATION_ERROR`) rather than returning fabricated values.

## Endpoint Groups

### 1. System Health & Capabilities
- `GET /health/live` — Liveness probe (`{"status": "alive"}`, unauthenticated).
- `GET /health/ready` — Infrastructure readiness (`database`, `historical_corpus`, `approved_ml_models`, `knowledge_documents`, `optional_llm_configured`, `worker_running`, `redis_configured`; remains `ready` when optional LLM API keys are unset).
- `GET /api/v1/system/capabilities` — Live feature availability matrix across `11` domains (`AVAILABLE`, `PARTIALLY_AVAILABLE`, `BLOCKED_BY_MISSING_DATA`, `REQUIRES_CONFIGURATION`, etc.).
- `GET /api/v1/system/version` — Package version, schema version (`4.2.0`), Alembic head target (`20261216_0005`), and dataset commit SHA.
- `GET /api/v1/system/metrics` — Process uptime, request counts, error counts, active SSE streams, cache hit/miss stats, and rate-limit summary.

### 2. Authentication & Account Management (`/api/v1/auth`)
- `POST /api/v1/auth/register` — Self-registration (`201`, lowest non-admin `analyst` role; gated by `auth_registration_enabled`).
- `POST /api/v1/auth/login` — Issues short-lived HS256 JWT + rotating opaque refresh token + `HttpOnly` cookies + `csrf_token`.
- `POST /api/v1/auth/refresh` — Atomic token rotation (reuse of an already-rotated token revokes the entire session family).
- `POST /api/v1/auth/logout` — Revokes active session/refresh token, clears session BYOK AI keys, and clears auth cookies.
- `GET /api/v1/auth/me` — Current `AuthenticatedPrincipal` identity, roles, resolved permission set, and masked session BYOK `ai_key` status.
- `GET /api/v1/auth/ai-key`, `PUT /api/v1/auth/ai-key`, `DELETE /api/v1/auth/ai-key` — Session-only in-memory BYOK LLM key management (`openrouter`, `gemini`, `openai`, `anthropic`, `grok`, `openai_compatible`, `ollama`); required to unlock `POST /conversations`, `POST /conversations/{id}/messages`, `POST /workflows`, and `POST /knowledge/ask` (`403 AI_API_KEY_REQUIRED` when absent).
- `POST /api/v1/auth/admin/users` (`admin:users`), `POST /api/v1/auth/admin/users/{user_id}/disable` (`admin:users`) — Administrative user provisioning & deactivation.

### 3. Discovery, Metadata, Round Replay & Dashboard (`/api/v1`)
- Tournaments & Series: `GET /tournaments`, `/tournaments/{tournament_id}`, `/tournaments/{tournament_id}/series`, `GET /series`, `/series/{series_id}`.
- Teams & Players: `GET /teams`, `/teams/search`, `/teams/{team_id}`, `/teams/{team_id}/roster`, `/teams/{team_id}/matches`, `/teams/{team_id}/overview`, `/teams/{team_id}/map-performance`, `/teams/{team_id}/historical-performance`, `GET /players`, `/players/search`, `/players/{player_id}`, `/players/{player_id}/overview`, `/players/{player_id}/matches`, `/players/{player_id}/agent-performance`, `/players/{player_id}/weapon-performance`, `/players/{player_id}/historical-performance`, plus unified `GET /search`.
- Matches, Games & Replays: `GET /matches`, `/matches/{series_id}`, `/matches/{series_id}/games`, `GET /games/{game_id}`, `/games/{game_id}/rounds`, `GET /rounds/{round_id}`, `/rounds/{round_id}/timeline`, `/rounds/{round_id}/events`, `/rounds/{round_id}/replay` (`timeline_type: "DISCRETE_EVENT_TIMELINE"`, `continuous_trajectories_available: false`).
- Maps & Game Metadata: `GET /maps`, `/maps/{map_id}`, `/maps/{map_id}/regions`, `/maps/{map_id}/coordinate-system`, `GET /game/agents`, `/game/abilities`, `/game/weapons`.
- Dashboard Aggregations: `GET /dashboard/overview`, `/dashboard/teams/{team_id}`, `/dashboard/players/{player_id}`, `/dashboard/maps/{map_id}`, `/dashboard/activity`.

### 4. Tactical, Utility & Operator Intelligence (`/api/v1/{tactical,utility,operator}`)
- Tactical (`CorpusTacticalEngine`): `GET /tactical/teams/{team_id}/{overview,attack,defence,site-preferences,opening-engagements,rotations,round-pacing,economy,post-plant,retakes}`, `POST /tactical/compare`.
- Utility (`CorpusUtilityEngine`): `GET /utility/teams/{team_id}/{overview,usage,timing,sequences,coordination,outcomes}`, `GET /utility/players/{player_id}`, `GET /utility/placements`, `GET /utility/heatmap` (strictly `activation_origin`).
- Operator (`CorpusOperatorEngine` & `CorpusInteractionEngine`): `GET /operator/teams/{team_id}/overview`, `GET /operator/players/{player_id}/{profile,engagements,positions,economy,opening-kills}`, `GET /operator/heatmap` (strictly `POSSESSION` freeze-time origin), `GET /operator/utility-interactions`, `POST /operator/compare`.

### 5. Machine Learning, Knowledge RAG & Agent Metadata (`/api/v1/{ml,knowledge,agents}`)
- ML: `GET /ml/tasks`, `GET /ml/models`, `GET /ml/models/{model_id}`, `GET /ml/models/{model_id}/evaluation`, `POST /ml/predict`, `POST /ml/explain`.
- Knowledge/RAG: `GET /knowledge/sources`, `POST /knowledge/search`, `POST /knowledge/ask` (`external_llm_blocked` respected automatically), `GET /knowledge/documents/{document_id}`, `GET /knowledge/evidence/{evidence_id}`.
- Agent Catalog: `GET /agents`, `/agents/{agent_id}`, `/agents/tools`, `/agents/workflows`.

### 6. Workflows, SSE, Jobs, Conversations, Reports & Evidence
- Workflows & Jobs: `POST /workflows` (`202` + `Idempotency-Key` support), `GET /workflows`, `GET /workflows/{workflow_id}`, `GET /workflows/{workflow_id}/result`, `POST /workflows/{workflow_id}/cancel`, `POST /workflows/{workflow_id}/resume`, `POST /workflows/{workflow_id}/review`, `GET /workflows/{workflow_id}/events` (`text/event-stream`), `GET /workflows/{workflow_id}/trace`, `GET /jobs`, `GET /jobs/{job_id}`.
- Conversations: `POST/GET /conversations`, `GET/PATCH/DELETE /conversations/{conversation_id}`, `GET/POST /conversations/{conversation_id}/messages` (`append_and_run` queues follow-up workflow with prior team/map context).
- `DELETE /conversations` deletes the caller's conversations and their messages in one transaction across all pages. Even for admins, the operation only targets the current account. The response contains `deleted_count`, the number of conversations removed, which is zero for empty history. Both deletion routes require `conversations:manage` and the CSRF header for cookie sessions. Neither requires an AI key. Workflow records, reports and independent agent state retain their own lifecycles.
- Reports & Evidence: `POST/GET /reports`, `GET/PATCH/DELETE /reports/{report_id}`, `GET /reports/{report_id}/evidence`, `GET /reports/{report_id}/export?fmt=json|markdown|csv` (`Content-Disposition` sanitized), `GET /evidence/{evidence_id}`, `POST /evidence/batch`.

### 7. Preserved Legacy Compatibility Routes
All pre-Phase-9 `/api/v1/health`, `/api/v1/teams/{team_id}/*`, `/api/v1/players/{player_id}/*`, `/api/v1/maps/{intelligence,matchup}`, `/api/v1/predictions/match`, and `/api/v1/stl/*` loopback routes remain intact via `register_legacy_loopback_routes()` in `main.py` before parameterized v1 wildcards.
