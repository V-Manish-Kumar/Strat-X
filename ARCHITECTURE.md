# STRAT-X Architecture

## Current implementation boundary

The Phase 10 client in `frontend/` consumes the versioned FastAPI service. React renders protected views, TanStack Query Core coordinates reads and Chart.js and SVG visualize strictly bounded server results. The client never accesses the corpus or model registry directly. The server enforces authentication, ownership and restricted-data policy. An optional embedded worker runs historical analyses and publishes a replayable event history.

The browser uses the server's existing cookies and CSRF header. Workflow submission returns an identifier. The monitor uses that identifier to read events, reconcile the trace and open the saved report. Generated TypeScript types follow [OpenAPI v1](docs/contracts/openapi.v1.json). See [the client architecture](docs/FRONTEND_ARCHITECTURE.md) and [visualization rules](docs/TACTICAL_VISUALIZATION.md).

## Earlier implementation milestones

Phase 1 provides validated settings, standard-library logging, shared exceptions, diagnostics, and tests. Phase 2 adds bounded GRID ingestion (Central Data & Series State verified live; File Download `403`). Phase 2.1 integrates the local official Cloud9 STL starter dataset under `GRID_STL_OFFICIAL`. **Phase 2.2 adds DuckDB + season-partitioned Apache Parquet analytical storage under `data/restricted/grid_stl/`, a SQLite WAL checkpointed full-corpus processing engine with cast-accounting invariants and six-dimension quality checks, a point-in-time Parquet feature store (`series`, `map`, `round`, `utility`, `operator`), automated leakage validation, and train/validation baseline sanity checks.** Phases 3.1–6 provide internal domain contracts, deterministic tactical/utility/operator analytics, FastAPI endpoints, and synthetic-mode ML pipelines. The later milestones add retrieval, agent workflows, optional PostgreSQL storage and the web client. The existing top-level `main.py` remains an independent legacy prototype and is not imported by the package.

## Application data flow

```mermaid
flowchart TD
    A[GRID Data Sources] --> B[Data Ingestion Pipeline]
    B --> C[Validation and Normalization]
    C --> D[Structured Data Storage]
    D --> E[Tactical Analytics + ML Models]
    E --> F[Evidence Retrieval]
    F --> G[Agentic AI Orchestration]
    G --> H[FastAPI Backend]
    H --> I[Interactive Coaching Dashboard]
```

The configured data source determines which modules are available. FastAPI also exposes direct read routes for historical analysis without launching an agent workflow.

The currently implemented local foundation follows this separate path:

```mermaid
flowchart LR
    A[Synthetic provider] --> C[Validated internal Dataset]
    B[Canonical local fixture] --> C
    S[Official Cloud9 STL .zst + meta CSV + supplement] --> C
    S --> P[Phase 2.2 Resumable Corpus Processor + Quality Gates]
    P --> PQ[Season-Partitioned Parquet + DuckDB Views]
    PQ --> FS[Point-in-Time Feature Store + Chronological Splits]
    FS --> BL[Train/Val ML Baseline Sanity Check; Test Split Frozen]
    PQ --> M
    FS --> M
    X[Live GRID File Download: fail closed 403] --> C
    C --> D[Content-addressed JSON store]
    D --> E[Deterministic descriptive analytics]
    D --> F[Pre-match historical features]
    F --> G[Grouped chronological train / validation / final test]
    G --> H[Validation selection; final-test evaluation]
    H --> I[Experimental validated numeric JSON registry]
    D --> J[Evidence-linked tactical screening]
    D --> K[Specialist observations + STL cast telemetry]
    K --> L[Utility cast-origin clusters and Operator profiler]
    E --> M[Typed loopback FastAPI]
    I --> M
    J --> M
    L --> M
```

The GRID adapter does not produce a dataset until a verified mapping is approved; the diagram shows the future seam, not a functioning GRID normalizer.

## Current module responsibilities

- `stratx.core.config`: typed settings, environment handling, secret wrappers, and portable path resolution.
- `stratx.core.logging`: one configurable standard-library logger handler with human-readable or JSON output.
- `stratx.core.exceptions`: common domain exception types; no external-service behavior.
- `stratx.cli`: offline project/version/configuration/directory checks; it does not make network requests.
- `stratx.ingestion.grid`: authenticated Central Data/Series State operations, File Download listing and streamed download, transport, retry, throttling, and response envelopes.
- `stratx.ingestion.pipeline`: bounded single-series/tournament collection and collection summaries; no analytical transformation.
- `stratx.ingestion.storage`: immutable JSON/file snapshots, SQLite provenance manifest, safe ZIP handling, and atomic checkpoints.
- `stratx.ingestion.cli`: explicit online GRID commands and local inventory/validation/inspection commands.
- `stratx.preprocessing.profile`: read-only SQLite manifest access, SHA-256/path verification, bounded JSON/JSONL/NDJSON and safe ZIP-member profiling; reports paths/types/counts only.
- `stratx.preprocessing.pipeline`: atomic versioned structural profile artifacts with source checksum, series/file identifiers, and transformation version; raw files and the collection manifest remain untouched.
- `stratx.domain.models`: provider-independent Pydantic contracts and referential-integrity/source-label validation; the models are not GRID response schemas.
- `stratx.synthetic.generator`: seeded, deterministic fictional best-of-three datasets labelled `SYNTHETIC` at record, provenance, and dataset levels.
- `stratx.providers`: common provider protocol, synthetic provider, strict `LOCAL_FIXTURE` JSON loader, and fail-closed GRID adapter; provider mapping stays outside domain contracts.
- `stratx.analytics.engine`: deterministic player/team/map/side/agent/first-engagement/economy/pistol/round summaries with explicit formulas and unavailable denominators.
- `stratx.analytics.storage`: content-addressed normalized dataset versions and source-labelled analytics/feature artifacts; no server database is required.
- `stratx.preprocessing.features`: preserves the temporal availability guard and builds only `PRE_MATCH` features from completed history ending strictly before the target series start.
- `stratx.preprocessing.cli`: offline `stratx data` commands; profile generation uses ignored interim storage and does not access GRID or a database server.
- `stratx.analytics.cli`: local `synthetic`, `dataset`, `analytics`, and `features` commands; never calls GRID.
- `stratx.ml`: Preserves pure-JSON synthetic `SYNTHETIC`/`LOCAL_FIXTURE` pairwise modeling (`dataset`, `training`, `registry`, `prediction`) alongside **Phase 4.2 Full-Corpus Real-Data ML** (`corpus_contexts`, `corpus_models`, `corpus_registry`, `corpus_explain`, `corpus_spatial_ml`, `corpus_reports`, `corpus_service`, `corpus_baseline`): context-isolated modeling (`PRE_SERIES`, `PRE_MAP`, `PRE_ROUND`, `FREEZE_END`; `IN_ROUND` blocked), Optuna 4-fold series expanding-window CV, train-OOF `sigmoid` calibration, TreeSHAP/log-odds/permutation/ablation explainability, train/dev `HDBSCAN` cast-origin clusters, train-only `IsolationForest` anomalies, SHA-256 `joblib`+JSON `CorpusModelRegistry`, `23` evaluation PNGs, `stratx ml` CLI, and `/api/v1/stl/ml/*` endpoints.
- `stratx.intelligence`: source-labelled team/player/map summaries, map historical-rate contrasts, sample-bounded rule screens, scouting reports, and recommendations linked to metric denominators and evidence IDs.
- `stratx.intelligence.tactical`: deterministic internal-contract filters, team/map/side/opening/spend/composition summaries, Wilson intervals, bounded evidence IDs, partial round timelines, comparisons, explicit capability blockers, and JSON/Markdown/CSV renderers.
- `stratx.intelligence.tactical.cli`: offline `stratx scout` commands; unsupported site, rotation, and heatmap requests return an explicit unavailable status and exit code `3`.
- `stratx.intelligence.specialized`: versioned companion observations, dataset/reference validation, bounded evidence, unified `--source {auto,stl,json}` CLI (`specialized/cli.py`), Markdown/JSON rendering, and `CorpusInteractionEngine` (`interactions.py`, `TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT`).
- `stratx.intelligence.utility` / `stratx.intelligence.operator`: deterministic full-corpus `CorpusUtilityEngine` (`ability_registry.py`, `1,450,242` casts, `activation_origin` grids, `500 cm × 15 s` `reference_library`, sequences, coordination candidates, `DEFF`-FDR associations, 14-section report + 4 PNGs) and `CorpusOperatorEngine` (`weapon_registry.py`, `28,703` STL Operator rows, freeze-time `POSSESSION` heatmaps, `KILL`/`DAMAGE`, setup shifts, economy tiers, `DEFF`-FDR vulnerabilities, 14-section report + 3 PNGs), plus preserved `--source json` companion `UtilityEngine`/`OperatorEngine`. See [Utility Intelligence](docs/UTILITY_INTELLIGENCE.md) and [Operator Profiler](docs/OPERATOR_PROFILER.md).
- `stratx.api`: typed FastAPI routes composed from the same local dataset/model/intelligence services as the CLI; the unauthenticated development server binds only to loopback.
- `stratx.storage.analytical`: schema-validated PyArrow/Parquet batch writer (`season=YYYY/batch_NNNNNN.parquet`), DuckDB connection/view catalog (`stratx.duckdb`), parameterized `AnalyticalQueryService`, and integrity/duplicate/orphan validation (`docs/ANALYTICAL_STORAGE.md`).
- `stratx.processing`: SQLite WAL manifest (`processing.sqlite`), atomic run checkpoints (`latest_run.json`), six-dimension per-series data quality evaluator (`quality.py`), and `CorpusProcessor` bounded multi-worker ingestion + reconciliation.
- `stratx.preprocessing.historical_features` / `feature_store` / `temporal_validation`: strictly chronological point-in-time feature builder (team/player/Elo/map/round/utility/operator), Parquet feature store, series-grouped 70/15/15 split manager, and automated leakage audits.
- `stratx.preprocessing.quarantine` / `normalization` / `profile`: safe invalid-series quarantine (`quarantine.jsonl`), `cm`/bounds & weapon-category normalization, and bounded `.jsonl.zst` structural profiling.
- `stratx.schemas.lineage`: secret-free `EvidenceReference` and `CanonicalEventRecord` provenance models.
- `stratx.database` & `stratx.repositories`: SQLAlchemy 2.0 canonical relational schema (`DatasetSnapshotORM`, `TournamentORM`, `TeamORM`, `PlayerORM`, `AgentORM`, `MapORM`, `SeriesORM`, `GameORM`, `FeedSessionORM`, `HistoricalRosterORM`, `RoundORM`, `QualityReportORM`), Alembic migration (`20261215_0001`), idempotent `sync_snapshot_metadata_to_db()`, `infrastructure/docker-compose.yml`, and `stratx db status|migrate`.
- `stratx.analytics.exploratory`: DuckDB-backed corpus EDA (`eda_summary.json`) and 11 Matplotlib visualizations (`stratx data eda --charts`).
- `stratx.ml.corpus_baseline`: Phase 2.2 baseline ML sanity evaluation running strictly on `train` and `validation` partitions while leaving `test` frozen.
- `backend/tests`: deterministic offline unit tests with clearly synthetic fixtures; no real GRID response fixture is committed.

## Dependency direction

Core configuration and exceptions are low-level primitives. Logging may consume settings; the CLI composes settings and filesystem checks. Future analytics, storage, API, and AI layers should depend inward on stable interfaces and must not make core modules depend on service-specific frameworks. Avoid importing secrets into logs, API responses, or error strings.

## Future data flow and storage strategy

The Phase 2 ingestion boundary stores raw metadata/state JSON below `data/raw/grid/valorant/series/{id}/` and downloaded provider files under its `files/` child. A SQLite manifest at `data/raw/grid/manifests/collection.sqlite` records provenance/status/checksum, not signed URLs or credentials; checkpoints under `data/cache/grid/` make collection resumable. Files are streamed to `.part` paths, size-limited, checksummed, and atomically finalized. Changed content is retained as a versioned snapshot rather than overwriting prior raw data. ZIP metadata is checked for traversal, symlinks, duplicate member paths, entry count, and expansion limits. Storage retention and redistribution still depend on verified GRID terms.

Phase 3 reads only `download_status=downloaded` and `validation_status=valid` manifest rows. It resolves every local path below the configured raw root, checks recorded size/checksum, and processes bounded source bytes, records, nested observations, JSON depth, archive entries, and expansion size. JSON/JSONL/NDJSON and ZIP members with these formats are profiled without extraction; output contains structural metadata only. Artifacts are stored under ignored `data/interim/profiles/schema-v1/`, keyed by source relative path/checksum/version, and are atomically written; no raw values are retained. The currently inspected project has no collection manifest or downloaded files, so these tools have only synthetic-fixture test coverage and no GRID schema has been observed.

PostgreSQL `16.16` runs via `infrastructure/docker-compose.yml` (`postgres:16-alpine`, `stratx-postgres`, bound to `127.0.0.1:5433` with named volume `infrastructure_stratx_pgdata`). Alembic revisions `20261215_0001` and `20261215_0002` (`stratx db migrate`) manage all `12` canonical relational tables, and `stratx db sync` idempotently synchronizes catalog metadata, match structure, rounds, and quality summaries from Parquet without duplicating multi-million-row event streams out of Parquet/DuckDB (`data/restricted/grid_stl/`).

### Canonical Relational Entity-Relationship Diagram

```mermaid
erDiagram
    TOURNAMENTS ||--o{ SERIES : stage_when_unique
    TEAMS ||--o{ SERIES : team1
    TEAMS ||--o{ SERIES : team2
    SERIES ||--o{ GAMES : includes
    MAPS ||--o{ GAMES : played_on
    GAMES ||--o{ ROUNDS : has
    SERIES ||--o{ ROUNDS : includes
    SERIES ||--|| QUALITY_REPORTS : evaluated_by
```

`CentralDataClient` uses documented and schema-verified `titles`, `tournament`, paginated/filtered `tournaments`, `allSeries` (with optional team and `startTimeScheduled` filters), and `series` selections; `SeriesStateClient` uses the documented `seriesState` selection. GraphQL HTTP 200 responses with errors are not considered success; partial data is available only through an explicit option. File Download is a separate permission-gated service. Redirects for signed URLs are followed without forwarding API-key headers; URLs are hidden from repr/logging and omitted from manifests.

## Phase 6 experimental ML boundary

Feature construction, training, evaluation, and inference are separate. Model candidates include the training-prefix prevalence baseline, logistic regression, and random forest; selection uses validation-period log loss over whole-series partitions, then the selected pipeline is refit on train plus validation before one final-test evaluation. The model cutoff is the latest outcome used by that final fit. The final test is a single chronological period, not cross-validation or proof of generalization. Candidate evaluation and final-fit preprocessing are fitted on their respective allowed periods; source labels, every partition's series IDs, feature schema, hyperparameters, finite-number state, and checksums are persisted. Every artifact is `EXPERIMENTAL`; the local registry is not a production model promotion system. Logistic coefficient contributions and random-forest one-feature sensitivity are model explanations, not causal findings. Output probabilities are not calibrated confidence. GRID training is disabled pending confirmed usage rights and source semantics; synthetic training is a functional demonstration only, not professional evaluation. `stratx ml readiness` reports local coverage without asserting completeness. Round/site/strategy/utility/Operator/anomaly model tasks remain blocked by missing verified feature/label contracts. Future work requires authorized representative data, time-aware roster/catalog/patch metadata, broader grouped chronological testing, calibration assessment, and domain review.

## Phase 4 & 4.1 tactical analysis boundary

- `HistoricalTeamResolver` (`stratx.domain.attribution`) enforces match-specific historical team attribution (`EXPLICIT_EVENT -> PLAYER_PERFORMANCE -> HISTORICAL_ROSTER -> UNAMBIGUOUS_MATCH_CONTEXT -> CONFLICT/UNRESOLVED`) across all tactical, specialist, intelligence, and pre-match feature modules.
- `TacticalEngine` remains intact for in-memory content-addressed `Dataset` contracts (`SYNTHETIC`, `LOCAL_FIXTURE`, JSON exports).
- `CorpusTacticalEngine` + `TacticalQueryRepository` (`stratx.repositories.tactical_queries`) query season-partitioned Apache Parquet + DuckDB views (`817` series, `1,983` games, `40,595` rounds, `1.4M+` combat events) with dataset-commit-versioned LRU caching, optional live PostgreSQL `16.16` metadata queries (`127.0.0.1:5433` with DuckDB offline fallback), series-clustered bootstrap CIs, Benjamini-Hochberg FDR weakness screening, `6` gitignored Matplotlib PNG scouting charts (`visualizations.py`), unified `stratx scout --source {auto,stl,json}` CLI, and `10` `/api/v1/stl/scout/*` FastAPI routes (`include_charts=False` over HTTP). Site preference (`sites`), continuous trajectories (`rotations`), map control, and confirmed projectile landings remain fail-closed (`exit 3`).


- **Phase 4.2 Real-Data ML & Explainable AI Boundary:** `CorpusMLService` consumes Point-in-Time Feature Store `4.2.0` (`series_features`, `map_features`, `round_features`, `freeze_end_features`, `utility_features`, `operator_features`) under `14/14` automated leakage checks (`temporal_validation.py`) and the frozen `571 / 123 / 123` chronological `split_manifest.json`. `CorpusModelRegistry` stores SHA-256-verified bundles under gitignored `data/restricted/grid_stl/ml_registry/` (plus `models/restricted/` policy) and locks single-pass independent test evaluation (`independent_test_evaluations.json`) without subsequent tuning. `IN_ROUND`, bombsite prediction, and utility-landing prediction fail closed cleanly (`DataValidationError`). See [`docs/ML_ARCHITECTURE.md`](docs/ML_ARCHITECTURE.md).
- **Phase 4.3 Unified Tactical & Predictive Intelligence Boundary:** `stratx.intelligence.unified` (`UnifiedIntelligenceService`, `context_adapters.py`, `recommendations.py`, `contradictions.py`, `uncertainty.py`, `scenarios.py`, `narratives.py`, `evaluation.py`) unifies `CorpusTacticalEngine`, `HistoricalTeamResolver`, Taylor-clustered `DEFF` significance (`confidence.py` / `corpus_patterns.py`), and causal as-of `PRE_SERIES`/`PRE_MAP` Phase 4.2 ML predictions with SHA-256 verification and `TreeSHAP` explanations. Runs 100% offline with bounded LRU caching (`maxsize=64`), graceful PostgreSQL/DuckDB fallback, `11` `stratx intelligence` CLI commands, and `11` `/api/v1/stl/intelligence/*` FastAPI routes without external LLM APIs or frontend changes. See [`docs/TACTICAL_INTELLIGENCE.md`](docs/TACTICAL_INTELLIGENCE.md).
- **Phase 6 ML & Predictive Intelligence Platform (`stratx.ml.*`):** Extends the Phase 4.2 real-data ML stack (`corpus_{contexts,models,registry,explain,spatial_ml,reports,service}`) with formal task specs (`config.py`), standardized prediction/explanation/drift Pydantic contracts (`contracts.py`), corpus readiness verification (`readiness.py`), versioned Parquet datasets & manifests (`datasets.py`), multi-algorithm player/team/strategy clustering (`clustering.py`), dev-only specialized `utility_pattern`, separated `operator_possession` / `operator_kill`, enhanced anomaly detection, and 4-fold walk-forward backtests (`specialized_models.py`), auditable 7-check model promotion (`promotion.py`), fail-closed standardized inference (`inference.py`), PSI/KS offline model health & drift checks without auto-retraining (`monitoring.py`), automated Markdown model cards (`docs/MODEL_CARDS/`, `model_cards.py`), and optional scouting report predictive integration (`--include-predictions`). `site-prediction`, `strategy-classification` (supervised), `IN_ROUND`, and utility landing predictions remain strictly fail-closed; RAG/LLMs/production APIs/React remain out of scope until Phases 7–10. See [`docs/ML_ARCHITECTURE.md`](docs/ML_ARCHITECTURE.md).
- **Phase 7 Knowledge Base & Hybrid RAG (`stratx.knowledge.*`):** Adds centralized 7-source permission governance (`sources/registry.py`), verified 48-doc domain knowledge (`sources/domain_source.py`), deterministic Phase 4/5/6 document builders (`sources/analytical_sources.py`), table-preserving sanitizing chunker (`ingestion/chunker.py`), idempotent checksum pipeline (`ingestion/pipeline.py`), local CPU quantized ONNX embeddings (`BAAI/bge-small-en-v1.5`, `384`-d) with SQLite disk cache (`embeddings/providers.py`), 9 SQLAlchemy `pgvector` tables (`storage/orm.py`, migration `20261216_0003`) backed offline by `SQLite WAL + FTS5 + Okapi BM25 + float32 chunk_vectors.npy` (`storage/store.py`), entity resolution + bounded multi-step hybrid RRF (`k=60`) & structured engine retrieval (`retrieval/`), deterministic citation/numerical verification (`grounding/verifier.py`), permission-gated LLM provider + extractive fallback (`generation/`), measured benchmark suite (`evaluation/benchmark.py`), `stratx knowledge` CLI, and `15` typed Phase 8 `AgentKnowledgeToolkit` operations (`tools.py`). Autonomous agent planning remains deferred to Phase 8. See [`docs/KNOWLEDGE_ARCHITECTURE.md`](docs/KNOWLEDGE_ARCHITECTURE.md) and [`docs/RAG_ARCHITECTURE.md`](docs/RAG_ARCHITECTURE.md).

## Phase 8 Agentic AI & Multi-Agent Architecture (`stratx.agents.*`)

Phase 8 connects deterministic tactical, utility, Operator, ML, and Hybrid RAG capabilities through a bounded **LangGraph (`langgraph==1.3.3`)** multi-agent supervisor workflow (`CoachingLangGraph`) without exposing arbitrary shell, filesystem, or SQL access:

- `SupervisorPlanner` + `validate_plan_dag()` resolve canonical entities, check capability/governance boundaries, choose a single-tool fast path for simple lookups vs. parallel Stage-1 execution for multi-domain scouting, and validate DAG edges via Kahn's topological sort.
- `AgentToolRegistry` + `SafeToolExecutor` expose `24` Pydantic-typed, permission-gated tools (`AGENT_PROMPT_VERSION = "8.0.0"`) with per-agent allowlists, execution budgets, timeouts, DuckDB `stl_lock` view-registration synchronization, secret redaction, and prompt-injection sanitization.
- `verify_evidence_and_conflicts()` + `critic_revise()` verify cited numbers/evidence contracts, surface resolved cross-signal conflicts (e.g., side asymmetry), remove zero-evidence claims, and qualify overconfident causal phrasing before `build_coaching_report()` assembles up to `20` sections (`JSON`/`Markdown`/plain text).
- `AgentStateRepository` (`memory/orm.py`, Alembic `20261216_0004`, SQLite WAL local store) persists TTL-bounded multi-turn sessions (`ON CONFLICT DO UPDATE` preserving checkpoints cleanly), workflow checkpoints (`dataset_version` guarded), human-review gates, and execution traces. Frontend React UI and deployment remain deferred to Phases 10–12. See [`docs/AGENT_ARCHITECTURE.md`](docs/AGENT_ARCHITECTURE.md) and [`docs/AGENT_WORKFLOWS.md`](docs/AGENT_WORKFLOWS.md).

## Phase 9 Unified FastAPI Backend & Security Architecture (`stratx.main`)

Phase 9 exposes Phases 1–8 through a modular-monolith FastAPI backend (`173` endpoints, `97` Pydantic schemas exported to [`docs/contracts/openapi.v1.json`](docs/contracts/openapi.v1.json)) while keeping legacy loopback compatibility routes intact:

- `BackendContainer` (`services/platform.py`) manages PostgreSQL `16.16` (`20261216_0005`, offline SQLite WAL fallback), `VersionedTTLCache` (`cache/store.py`), `SlidingWindowRateLimiter` (`core/security.py`), lazy `CorpusMLService`, `DiscoveryRepository` (`repositories/discovery.py`), and `PersistentPlatformService` (`jobs/service.py`).
- `AuthService` (`auth/{orm,service}.py`) enforces Argon2id hashing, HS256 JWTs (`iss`/`aud`/`exp`/`jti`), keyed HMAC-SHA256 rotating refresh tokens with reuse-triggered session revocation, `HttpOnly` + double-submit CSRF cookies, RBAC (`viewer`, `analyst`, `coach`, `admin`), and strict `owner_user_id` BOLA checks.
- `PersistentPlatformService` executes LangGraph workflows asynchronously via lease-claimed `background_jobs` (`FOR UPDATE SKIP LOCKED` on PostgreSQL, stale-lease crash recovery, `Idempotency-Key` deduplication), ordered `text/event-stream` SSE (`Last-Event-ID`), multi-turn conversations, versioned reports, and sanitized exports. See [`docs/BACKEND_ARCHITECTURE.md`](docs/BACKEND_ARCHITECTURE.md) and [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md).

## Security and operations

- Keep `.env`, real credentials, restricted datasets, generated models, logs, and local IDE state out of new commits.
- `SecretStr` protects configuration representations; diagnostic output reports configured/not configured only.
- Validate external credentials only when the corresponding integration is invoked in its approved phase.
- Check GRID access, retention, and redistribution rights before collecting or sharing any data.
- Treat profile reports and derived artifacts as potentially restricted until GRID terms explicitly confirm whether derived outputs may be retained or shared; current retention and derived-data rights remain unverified.
- Keep `models/registry/` local and ignored. The Phase 4 API is unauthenticated and is a loopback-only development service, not a production endpoint.
- CI is offline and does not require databases, API keys, or paid services.
