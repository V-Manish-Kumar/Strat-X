// Generated from FastAPI. Run npm run contracts. SHA-256 2b26692f1737b85eec33c0176eafc07b2fbecb25ce2747afb6719c322e87ff70
export type Schemas = {
"AdminUserCreateRequest": {"username": string; "password": string; "email"?: string | null; "display_name"?: string | null; "roles"?: Array<"viewer" | "analyst" | "coach" | "admin">}
"AiKeyConfigRequest": {"provider"?: "openrouter" | "gemini" | "openai" | "anthropic" | "grok" | "openai_compatible" | "ollama"; "api_key"?: string | null; "model"?: string | null; "endpoint"?: string | null}
"BatchEvidenceRequest": {"evidence_ids": Array<string>}
"ConversationCreateRequest": {"title": string; "selected_team_id"?: string | null; "selected_player_id"?: string | null; "selected_map_id"?: string | null}
"ConversationMessageCreateRequest": {"content": string; "mode"?: "auto" | "direct" | "workflow"; "team_id"?: string | null; "player_id"?: string | null; "map_id"?: string | null}
"ConversationPatchRequest": {"title"?: string | null; "selected_team_id"?: string | null; "selected_map_id"?: string | null}
"HTTPValidationError": {"detail"?: Array<Schemas["ValidationError"]>}
"KnowledgeAskV1Request": {"query": string; "top_k"?: number; "mode"?: "hybrid" | "semantic" | "keyword"; "team_id"?: string | null; "map_id"?: string | null}
"KnowledgeSearchV1Request": {"query": string; "mode"?: "hybrid" | "semantic" | "keyword" | "hybrid_reranked"; "top_k"?: number; "team_id"?: string | null; "player_id"?: string | null; "map_id"?: string | null; "as_of_date"?: string | null}
"LoginRequest": {"username": string; "password": string}
"MlPredictV1Request": {"task": string; "model_id"?: string | null; "target_id"?: string | null; "feature_payload"?: Record<string, unknown> | null}
"OperatorCompareRequest": {"player_a_id": string; "player_b_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}
"PaginatedResponse": {"items": Array<Record<string, unknown>>; "total": number; "limit": number; "offset": number; "dataset_version": string; "limitations"?: Array<string>}
"RefreshRequest": {"refresh_token"?: string | null}
"RegisterRequest": {"username": string; "password": string; "email"?: string | null; "display_name"?: string | null}
"ReportCreateRequest": {"title": string; "report_type"?: string; "team_id": string; "map_id"?: string | null}
"ReportPatchRequest": {"title": string}
"TacticalCompareRequest": {"team_a_id": string; "team_b_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "last_series"?: number | null}
"ValidationError": {"loc": Array<string | number>; "msg": string; "type": string; "input"?: unknown; "ctx"?: Record<string, unknown>}
"WorkflowCreateV1Request": {"query": string; "workflow_type"?: string | null; "team_id"?: string | null; "opponent_id"?: string | null; "player_id"?: string | null; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "game_patch"?: string | null; "as_of_date"?: string | null; "user_composition"?: Array<string>; "require_human_review"?: boolean; "short_report"?: boolean}
"WorkflowReviewV1Request": {"decision": "APPROVED" | "REJECTED" | "REVISION_REQUESTED" | "ACKNOWLEDGED"; "note"?: string | null; "acknowledged_limitations"?: boolean}
}
export type Operations = {
"GET /health/live": {params:{}; body:unknown; result:Record<string, string>}
"GET /health/ready": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /system/capabilities": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /system/version": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /system/metrics": {params:{}; body:unknown; result:Record<string, unknown>}
"POST /auth/register": {params:{}; body:Schemas["RegisterRequest"]; result:Record<string, unknown>}
"POST /auth/login": {params:{}; body:Schemas["LoginRequest"]; result:Record<string, unknown>}
"POST /auth/refresh": {params:{}; body:Schemas["RefreshRequest"] | null; result:Record<string, unknown>}
"POST /auth/logout": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /auth/me": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /auth/ai-key": {params:{}; body:unknown; result:Record<string, unknown>}
"PUT /auth/ai-key": {params:{}; body:Schemas["AiKeyConfigRequest"]; result:Record<string, unknown>}
"DELETE /auth/ai-key": {params:{}; body:unknown; result:Record<string, unknown>}
"POST /auth/admin/users": {params:{}; body:Schemas["AdminUserCreateRequest"]; result:Record<string, unknown>}
"POST /auth/admin/users/{user_id}/disable": {params:{"user_id": string}; body:unknown; result:Record<string, unknown>}
"GET /tournaments": {params:{"q"?: string | null; "limit"?: number; "offset"?: number; "sort_by"?: "series_count" | "first_scheduled" | "tournament_name"; "sort_order"?: "asc" | "desc"}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /tournaments/{tournament_id}": {params:{"tournament_id": string}; body:unknown; result:Record<string, unknown>}
"GET /tournaments/{tournament_id}/series": {params:{"tournament_id": string; "limit"?: number; "offset"?: number}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /matches": {params:{"tournament_id"?: string | null; "team_id"?: string | null; "completed"?: boolean | null; "starts_after"?: string | null; "starts_before"?: string | null; "limit"?: number; "offset"?: number; "sort_by"?: "scheduled_start" | "series_id" | "tournament_name" | "best_of"; "sort_order"?: "asc" | "desc"}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /series": {params:{"tournament_id"?: string | null; "team_id"?: string | null; "completed"?: boolean | null; "starts_after"?: string | null; "starts_before"?: string | null; "limit"?: number; "offset"?: number; "sort_by"?: "scheduled_start" | "series_id" | "tournament_name" | "best_of"; "sort_order"?: "asc" | "desc"}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /matches/{series_id}": {params:{"series_id": string}; body:unknown; result:Record<string, unknown>}
"GET /series/{series_id}": {params:{"series_id": string}; body:unknown; result:Record<string, unknown>}
"GET /matches/{series_id}/games": {params:{"series_id": string}; body:unknown; result:Record<string, unknown>}
"GET /games/{game_id}": {params:{"game_id": string}; body:unknown; result:Record<string, unknown>}
"GET /games/{game_id}/rounds": {params:{"game_id": string}; body:unknown; result:Record<string, unknown>}
"GET /rounds/{round_id}": {params:{"round_id": string}; body:unknown; result:Record<string, unknown>}
"GET /rounds/{round_id}/replay": {params:{"round_id": string; "limit"?: number; "offset"?: number}; body:unknown; result:Record<string, unknown>}
"GET /rounds/{round_id}/events": {params:{"round_id": string; "limit"?: number; "offset"?: number}; body:unknown; result:Record<string, unknown>}
"GET /rounds/{round_id}/timeline": {params:{"round_id": string; "limit"?: number; "offset"?: number}; body:unknown; result:Record<string, unknown>}
"GET /teams": {params:{"q"?: string | null; "limit"?: number; "offset"?: number; "sort_by"?: "series_count" | "name" | "team_id"; "sort_order"?: "asc" | "desc"}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /teams/search": {params:{"q"?: string | null; "limit"?: number; "offset"?: number; "sort_by"?: "series_count" | "name" | "team_id"; "sort_order"?: "asc" | "desc"}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /teams/{team_id}": {params:{"team_id": string}; body:unknown; result:Record<string, unknown>}
"GET /teams/{team_id}/roster": {params:{"team_id": string}; body:unknown; result:Record<string, unknown>}
"GET /teams/{team_id}/matches": {params:{"team_id": string; "limit"?: number; "offset"?: number}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /teams/{team_id}/historical-performance": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "patch"?: string | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /teams/{team_id}/overview": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "patch"?: string | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /teams/{team_id}/map-performance": {params:{"team_id": string; "side"?: "ATTACK" | "DEFENCE" | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /players": {params:{"q"?: string | null; "team_id"?: string | null; "limit"?: number; "offset"?: number; "sort_by"?: "series_count" | "name" | "player_id"; "sort_order"?: "asc" | "desc"}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /players/search": {params:{"q"?: string | null; "team_id"?: string | null; "limit"?: number; "offset"?: number; "sort_by"?: "series_count" | "name" | "player_id"; "sort_order"?: "asc" | "desc"}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /players/{player_id}": {params:{"player_id": string}; body:unknown; result:Record<string, unknown>}
"GET /players/{player_id}/matches": {params:{"player_id": string; "limit"?: number; "offset"?: number}; body:unknown; result:Schemas["PaginatedResponse"]}
"GET /players/{player_id}/historical-performance": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /players/{player_id}/agent-performance": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /players/{player_id}/overview": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /players/{player_id}/weapon-performance": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /maps": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /maps/{map_id}/coordinate-system": {params:{"map_id": string}; body:unknown; result:Record<string, unknown>}
"GET /maps/{map_id}/regions": {params:{"map_id": string}; body:unknown; result:Record<string, unknown>}
"GET /maps/{map_id}": {params:{"map_id": string}; body:unknown; result:Record<string, unknown>}
"GET /game/agents": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /game/abilities": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /game/weapons": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /search": {params:{"q": string; "limit"?: number}; body:unknown; result:Record<string, unknown>}
"GET /dashboard/overview": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /dashboard/teams/{team_id}": {params:{"team_id": string}; body:unknown; result:Record<string, unknown>}
"GET /dashboard/players/{player_id}": {params:{"player_id": string}; body:unknown; result:Record<string, unknown>}
"GET /dashboard/maps/{map_id}": {params:{"map_id": string}; body:unknown; result:Record<string, unknown>}
"GET /dashboard/activity": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/overview": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "patch"?: string | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/attack": {params:{"team_id": string; "map_id"?: string | null; "patch"?: string | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/defence": {params:{"team_id": string; "map_id"?: string | null; "patch"?: string | null; "last_series"?: number | null}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/site-preferences": {params:{"team_id": string}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/rotations": {params:{"team_id": string}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/retakes": {params:{"team_id": string}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/opening-engagements": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/round-pacing": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/economy": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /tactical/teams/{team_id}/post-plant": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"POST /tactical/compare": {params:{}; body:Schemas["TacticalCompareRequest"]; result:Record<string, unknown>}
"GET /utility/teams/{team_id}/outcomes": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "agent_id"?: string | null; "ability_id"?: string | null}; body:unknown; result:Record<string, unknown>}
"GET /utility/teams/{team_id}/timing": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "agent_id"?: string | null; "ability_id"?: string | null}; body:unknown; result:Record<string, unknown>}
"GET /utility/teams/{team_id}/usage": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "agent_id"?: string | null; "ability_id"?: string | null}; body:unknown; result:Record<string, unknown>}
"GET /utility/teams/{team_id}/overview": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "agent_id"?: string | null; "ability_id"?: string | null}; body:unknown; result:Record<string, unknown>}
"GET /utility/teams/{team_id}/coordination": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "window_seconds"?: number}; body:unknown; result:Record<string, unknown>}
"GET /utility/teams/{team_id}/sequences": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "window_seconds"?: number}; body:unknown; result:Record<string, unknown>}
"GET /utility/players/{player_id}": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /utility/placements": {params:{"map_id": string; "team_id"?: string | null; "ability_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null; "observation_category"?: "ACTIVATION_ORIGIN" | "LANDING" | "EFFECT"; "limit"?: number}; body:unknown; result:Record<string, unknown>}
"GET /utility/heatmap": {params:{"map_id": string; "team_id"?: string | null; "cell_size_cm"?: number; "layer"?: "cast_origin" | "landing" | "effect"}; body:unknown; result:Record<string, unknown>}
"GET /operator/teams/{team_id}/overview": {params:{"team_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /operator/players/{player_id}/opening-kills": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /operator/players/{player_id}/economy": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /operator/players/{player_id}/positions": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /operator/players/{player_id}/engagements": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /operator/players/{player_id}/profile": {params:{"player_id": string; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"GET /operator/heatmap": {params:{"map_id": string; "team_id"?: string | null; "cell_size_cm"?: number; "layer"?: "weapon_possession" | "firing" | "kill"}; body:unknown; result:Record<string, unknown>}
"GET /operator/utility-interactions": {params:{"team_id"?: string | null; "map_id"?: string | null; "side"?: "ATTACK" | "DEFENCE" | null}; body:unknown; result:Record<string, unknown>}
"POST /operator/compare": {params:{}; body:Schemas["OperatorCompareRequest"]; result:Record<string, unknown>}
"GET /ml/tasks": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /ml/models": {params:{"approved_only"?: boolean}; body:unknown; result:Record<string, unknown>}
"GET /ml/models/{model_id}": {params:{"model_id": string}; body:unknown; result:Record<string, unknown>}
"GET /ml/models/{model_id}/evaluation": {params:{"model_id": string}; body:unknown; result:Record<string, unknown>}
"POST /ml/predict": {params:{}; body:Schemas["MlPredictV1Request"]; result:Record<string, unknown>}
"POST /ml/explain": {params:{}; body:Schemas["MlPredictV1Request"]; result:Record<string, unknown>}
"POST /knowledge/search": {params:{}; body:Schemas["KnowledgeSearchV1Request"]; result:Record<string, unknown>}
"POST /knowledge/ask": {params:{}; body:Schemas["KnowledgeAskV1Request"]; result:Record<string, unknown>}
"GET /knowledge/sources": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /knowledge/documents/{document_id}": {params:{"document_id": string}; body:unknown; result:Record<string, unknown>}
"GET /knowledge/evidence/{evidence_id}": {params:{"evidence_id": string}; body:unknown; result:Record<string, unknown>}
"GET /agents/tools": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /agents/workflows": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /agents": {params:{}; body:unknown; result:Record<string, unknown>}
"GET /agents/{agent_id}": {params:{"agent_id": string}; body:unknown; result:Record<string, unknown>}
"POST /workflows": {params:{"Idempotency-Key"?: string | null}; body:Schemas["WorkflowCreateV1Request"]; result:Record<string, unknown>}
"GET /workflows": {params:{"limit"?: number}; body:unknown; result:Record<string, unknown>}
"GET /workflows/{workflow_id}": {params:{"workflow_id": string}; body:unknown; result:Record<string, unknown>}
"GET /workflows/{workflow_id}/result": {params:{"workflow_id": string}; body:unknown; result:Record<string, unknown>}
"GET /workflows/{workflow_id}/trace": {params:{"workflow_id": string; "after_seq"?: number}; body:unknown; result:Record<string, unknown>}
"POST /workflows/{workflow_id}/cancel": {params:{"workflow_id": string}; body:unknown; result:Record<string, unknown>}
"POST /workflows/{workflow_id}/resume": {params:{"workflow_id": string}; body:unknown; result:Record<string, unknown>}
"POST /workflows/{workflow_id}/review": {params:{"workflow_id": string}; body:Schemas["WorkflowReviewV1Request"]; result:Record<string, unknown>}
"GET /workflows/{workflow_id}/events": {params:{"workflow_id": string; "max_wait_seconds"?: number; "Last-Event-ID"?: string | null}; body:unknown; result:unknown}
"GET /jobs": {params:{"limit"?: number}; body:unknown; result:Record<string, unknown>}
"GET /jobs/{job_id}": {params:{"job_id": string}; body:unknown; result:Record<string, unknown>}
"POST /conversations": {params:{}; body:Schemas["ConversationCreateRequest"]; result:Record<string, unknown>}
"GET /conversations": {params:{"limit"?: number}; body:unknown; result:Record<string, unknown>}
"DELETE /conversations": {params:{}; body:unknown; result:Record<string, number>}
"GET /conversations/{conversation_id}": {params:{"conversation_id": string}; body:unknown; result:Record<string, unknown>}
"PATCH /conversations/{conversation_id}": {params:{"conversation_id": string}; body:Schemas["ConversationPatchRequest"]; result:Record<string, unknown>}
"DELETE /conversations/{conversation_id}": {params:{"conversation_id": string}; body:unknown; result:Record<string, unknown>}
"GET /conversations/{conversation_id}/messages": {params:{"conversation_id": string}; body:unknown; result:Record<string, unknown>}
"POST /conversations/{conversation_id}/messages": {params:{"conversation_id": string}; body:Schemas["ConversationMessageCreateRequest"]; result:Record<string, unknown>}
"POST /reports": {params:{}; body:Schemas["ReportCreateRequest"]; result:Record<string, unknown>}
"GET /reports": {params:{"q"?: string | null; "limit"?: number}; body:unknown; result:Record<string, unknown>}
"GET /reports/{report_id}": {params:{"report_id": string}; body:unknown; result:Record<string, unknown>}
"PATCH /reports/{report_id}": {params:{"report_id": string}; body:Schemas["ReportPatchRequest"]; result:Record<string, unknown>}
"DELETE /reports/{report_id}": {params:{"report_id": string}; body:unknown; result:Record<string, unknown>}
"GET /reports/{report_id}/evidence": {params:{"report_id": string}; body:unknown; result:Record<string, unknown>}
"GET /reports/{report_id}/export": {params:{"report_id": string; "fmt"?: "json" | "markdown" | "csv"; "filename"?: string | null}; body:unknown; result:unknown}
"GET /evidence/{evidence_id}": {params:{"evidence_id": string}; body:unknown; result:Record<string, unknown>}
"POST /evidence/batch": {params:{}; body:Schemas["BatchEvidenceRequest"]; result:Record<string, unknown>}
"GET /metrics/{metric_id}": {params:{"metric_id": string}; body:unknown; result:Record<string, unknown>}
}
export type Route = `/health/live`
 | `/health/ready`
 | `/system/capabilities`
 | `/system/version`
 | `/system/metrics`
 | `/auth/register`
 | `/auth/login`
 | `/auth/refresh`
 | `/auth/logout`
 | `/auth/me`
 | `/auth/ai-key`
 | `/auth/admin/users`
 | `/auth/admin/users/${string}/disable`
 | `/tournaments`
 | `/tournaments/${string}`
 | `/tournaments/${string}/series`
 | `/matches`
 | `/series`
 | `/matches/${string}`
 | `/series/${string}`
 | `/matches/${string}/games`
 | `/games/${string}`
 | `/games/${string}/rounds`
 | `/rounds/${string}`
 | `/rounds/${string}/replay`
 | `/rounds/${string}/events`
 | `/rounds/${string}/timeline`
 | `/teams`
 | `/teams/search`
 | `/teams/${string}`
 | `/teams/${string}/roster`
 | `/teams/${string}/matches`
 | `/teams/${string}/historical-performance`
 | `/teams/${string}/overview`
 | `/teams/${string}/map-performance`
 | `/players`
 | `/players/search`
 | `/players/${string}`
 | `/players/${string}/matches`
 | `/players/${string}/historical-performance`
 | `/players/${string}/agent-performance`
 | `/players/${string}/overview`
 | `/players/${string}/weapon-performance`
 | `/maps`
 | `/maps/${string}/coordinate-system`
 | `/maps/${string}/regions`
 | `/maps/${string}`
 | `/game/agents`
 | `/game/abilities`
 | `/game/weapons`
 | `/search`
 | `/dashboard/overview`
 | `/dashboard/teams/${string}`
 | `/dashboard/players/${string}`
 | `/dashboard/maps/${string}`
 | `/dashboard/activity`
 | `/tactical/teams/${string}/overview`
 | `/tactical/teams/${string}/attack`
 | `/tactical/teams/${string}/defence`
 | `/tactical/teams/${string}/site-preferences`
 | `/tactical/teams/${string}/rotations`
 | `/tactical/teams/${string}/retakes`
 | `/tactical/teams/${string}/opening-engagements`
 | `/tactical/teams/${string}/round-pacing`
 | `/tactical/teams/${string}/economy`
 | `/tactical/teams/${string}/post-plant`
 | `/tactical/compare`
 | `/utility/teams/${string}/outcomes`
 | `/utility/teams/${string}/timing`
 | `/utility/teams/${string}/usage`
 | `/utility/teams/${string}/overview`
 | `/utility/teams/${string}/coordination`
 | `/utility/teams/${string}/sequences`
 | `/utility/players/${string}`
 | `/utility/placements`
 | `/utility/heatmap`
 | `/operator/teams/${string}/overview`
 | `/operator/players/${string}/opening-kills`
 | `/operator/players/${string}/economy`
 | `/operator/players/${string}/positions`
 | `/operator/players/${string}/engagements`
 | `/operator/players/${string}/profile`
 | `/operator/heatmap`
 | `/operator/utility-interactions`
 | `/operator/compare`
 | `/ml/tasks`
 | `/ml/models`
 | `/ml/models/${string}`
 | `/ml/models/${string}/evaluation`
 | `/ml/predict`
 | `/ml/explain`
 | `/knowledge/search`
 | `/knowledge/ask`
 | `/knowledge/sources`
 | `/knowledge/documents/${string}`
 | `/knowledge/evidence/${string}`
 | `/agents/tools`
 | `/agents/workflows`
 | `/agents`
 | `/agents/${string}`
 | `/workflows`
 | `/workflows/${string}`
 | `/workflows/${string}/result`
 | `/workflows/${string}/trace`
 | `/workflows/${string}/cancel`
 | `/workflows/${string}/resume`
 | `/workflows/${string}/review`
 | `/workflows/${string}/events`
 | `/jobs`
 | `/jobs/${string}`
 | `/conversations`
 | `/conversations/${string}`
 | `/conversations/${string}/messages`
 | `/reports`
 | `/reports/${string}`
 | `/reports/${string}/evidence`
 | `/reports/${string}/export`
 | `/evidence/${string}`
 | `/evidence/batch`
 | `/metrics/${string}`
