# STRAT-X

**AI-Powered VALORANT Tactical Scouting, Utility Placement & Operator Profiler**

STRAT-X is a historical VALORANT scouting workspace for professional coaches and analysts, developed for the Cloud9 × JetBrains Sky's The Limit hackathon. It connects a React client to the FastAPI analytics, knowledge, prediction and workflow services. Phase 10 is ready for review. [Read the implementation report](docs/PHASE_10_REPORT.md) or [follow the coach's guide](docs/USER_GUIDE.md).

## Phase 10 workspace

Use the project Python environment and a current Node release with npm. The checks used Python 3.13 and Node 26.10.0 on Windows. The commands below assume the existing project virtual environment. For a new checkout, complete the Python setup later in this guide first.

In one PowerShell terminal at the repository root, start the unified API.

```powershell
.\.venv\Scripts\stratx.exe api serve --host 127.0.0.1 --port 8000
```

In a second terminal at the same root, install the web dependencies once and start Vite.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

If the project already has the installed modules, `npm.cmd run dev` is enough. Open [STRAT-X locally](http://127.0.0.1:5173/). Register an account or sign in. See **Settings** for permissions, dataset coverage and available services. The default Vite proxy forwards `/api` and `/health` to `127.0.0.1:8000`. Set the shell variable `STRATX_PROXY_TARGET` before starting Vite to change the upstream. Leave `VITE_API_BASE_URL` blank for same-origin access. Never put secrets in client configuration. The API loads its own settings.

The historical screens require authorized, already processed local data. The index and approved ML registry are needed for their respective modules. Local analytics can run without external LLM credentials. The live file-download API remains restricted. Unsupported telemetry stays unavailable. Real corpus aggregates may take tens of seconds. The demonstration screenshots below use isolated synthetic fixtures. The application never falls back to them on a backend failure.

From `frontend/`, validate and build the client.

```powershell
npm.cmd run lint
npm.cmd run format:check
npm.cmd test
npm.cmd run build
npm.cmd run test:e2e
npm.cmd run test:polish
npm.cmd run test:analytics
```

The build checks the generated client contract and TypeScript. The browser test needs installed Chrome. `npm.cmd run test:real` is an opt-in integration check for an authorized processed workspace. See [testing and installation limits](docs/FRONTEND_TESTING.md), [performance observations](docs/FRONTEND_PERFORMANCE.md) and [API integration](docs/FRONTEND_INTEGRATION.md).

![STRAT-X Command Center with synthetic interface test data](docs/screenshots/enhancement/after/dashboard.png)

[Landing page](docs/screenshots/enhancement/after/landing.png) · [Scouting](docs/screenshots/enhancement/after/scouting.png) · [Tactical Maps](docs/screenshots/enhancement/after/maps.png) · [Enhancement report and screen comparisons](docs/FRONTEND_ENHANCEMENT.md)

## Problem and intended users

Coaches need evidence-based ways to scout opponents, recognize historical tactical patterns, and prepare counter-strategies. STRAT-X is intended for professional coaches and analysts to explore historical match evidence and produce explainable preparation materials. It is not intended to provide unauthorized real-time competitive assistance.

## Earlier milestones and local fixture capabilities

These sections describe the original implementation stages. For the current historical corpus, approved models and UI scope, use the [capability matrix](docs/CAPABILITY_MATRIX.md) and the later phase commands below.

### Implemented in Phase 1

- Installable Python package with centralized, validated environment configuration.
- Secret-safe offline diagnostics, standard-library logging, and shared exception types.
- Data-directory initialization, deterministic unit tests, quality tooling, CI, and architecture documentation.

### Implemented in Phase 2

- HTTPX-based Central Data, Series State, and permission-gated File Download clients using documented GRID operations.
- Bounded retry/rate controls, pagination, streamed checksummed downloads, immutable raw snapshots, SQLite provenance, and resumable collection checkpoints.
- `stratx grid` discovery, collection, inventory, validation, and local structure-inspection commands.
- Offline synthetic tests only; live access and actual dataset capabilities are reported separately and are not inferred from mocks.

### Implemented in Phase 3 (bounded by available evidence)

- Read-only local manifest inspection, SHA-256/path verification, and bounded structural profiling for JSON, JSONL/NDJSON, and safe ZIP members containing those formats.
- Atomic, versioned JSON profile artifacts with source checksum and series/file provenance; unchanged files are not rewritten.
- Offline `stratx data` commands for inventory, profile, validation, processing, quality status, feature status, EDA status, and capability status.
- No GRID records, raw source values, canonical VALORANT event schema, Parquet entity table, PostgreSQL schema, or empirical findings have been created or claimed.

### Implemented in Phase 3.1 (synthetic/internal only)

- Provider-independent Pydantic contracts for tournaments, series, teams, players, agents, maps, matches, rounds, player performance, combat/economy events, and match outcomes; all records carry an explicit `SYNTHETIC`, `LOCAL_FIXTURE`, or `GRID_VERIFIED` label.
- Seeded synthetic best-of-three series with fictional teams/players, multiple maps, round sides/results, combat events, economy, equipment, and timestamps; dataset-level referential validation rejects mixed source labels and broken references.
- Provider boundary for synthetic/local fixtures and a fail-closed GRID adapter; no GRID field mapping has been invented.
- Deterministic descriptive metrics and content-addressed local JSON persistence. Features summarize only completed history ending strictly before each target series start.
- Synthetic outputs and analytics are always visibly labelled; no real-world performance claim is made.

### Implemented in Phase 4 (synthetic/local-fixture only)

- Chronological, series-grouped model evaluation comparing a training-prevalence baseline, logistic regression, and random forest. Only stable pre-match team-history differences are used; static-roster-derived player features are excluded from prediction.
- Match probabilities with a predicted winner, model/data provenance, feature availability, missing-feature disclosure, global importance, and model-specific individual explanations. Outputs are explicitly not calibrated confidence.
- Checksum-validated model registry stored as bounded JSON numeric parameters; Python pickle/joblib artifacts are not loaded.
- Deterministic team/player/map intelligence, side and map comparisons, agent-presence summaries, bounded rule-based patterns, structured scouting reports, and evidence-linked practice/review prompts.
- Typed FastAPI local development endpoints and `stratx ml`, `stratx intelligence`, and `stratx api` CLI workflows. API serving is restricted to loopback because authentication is not implemented.
- Synthetic training and evaluation are functional demonstrations only. GRID model training is disabled until training/derived-data rights and source semantics are verified.

### Implemented in Phase 6 (experimental; synthetic/local only)

- Chronological dataset-readiness reporting for local series coverage, outcome classes, feature missingness, and task blockers.
- Separate series-level selection-training, validation, and final-test partitions; candidates are selected on validation and the selected estimator is refit on train plus validation before one final-test evaluation.
- Model cards record each partition, the final-fit outcome cutoff, validation and final-test metrics, source classification, and an `EXPERIMENTAL` lifecycle stage.
- No new GRID field mapping or data-dependent target was added. Professional validation remains blocked by absent local GRID match files and unverified training/derived-data permissions.

### Phase 5: partial specialist intelligence (internal/local only)

- `SpecialistObservations` is a source-labelled JSON companion bound to a stored dataset's content hash. It holds explicitly supplied ability/weapon observations and declared coverage; the synthetic generator does not generate these records.
- `UtilityEngine` summarizes recorded activations, relative timing, ordered temporal pairs and coordinate-observation categories. `OperatorEngine` counts explicit weapon observations and linked combat events using exact caller-supplied metadata. `HUMAN_VERIFIED` is a caller assertion, not independent verification.
- `stratx utility` and `stratx operator` operate offline. Examples, schemas, formulas and limitations are in [Utility Intelligence](docs/UTILITY_INTELLIGENCE.md) and [Operator Profiler](docs/OPERATOR_PROFILER.md). No GRID mapping, data, or professional conclusion is established; no dependency was added.
- Heatmaps, movement transitions, tactical intent, attribution of utility effects, and comprehensive engagements remain unavailable. Raw coordinate categories are not spatial maps; coverage is caller-declared and not independently audited.

### Current limitations

Live GRID file downloads remain restricted. Continuous trajectories, ability landing and effect locations, verified site geometry and unapproved inference targets are unavailable. Historical observations require authorized local data. See [the roadmap](ROADMAP.md) for phase boundaries.

## Technology direction

The current package uses Python 3.12–3.14 (tested on 3.13.15), Pydantic Settings, HTTPX, Zstandard, DuckDB, PyArrow, SQLAlchemy 2.0, Alembic, psycopg, Matplotlib, NumPy, Pandas, SciPy, scikit-learn (including native `HDBSCAN` & `IsolationForest`), XGBoost, LightGBM, CatBoost, Optuna, SHAP, FastAPI/Uvicorn, pytest, Ruff, and Mypy. GRID API File Download remains `403 Forbidden`, while the local Cloud9 STL starter dataset is processed into DuckDB/Parquet analytical storage under gitignored `data/restricted/grid_stl/`. Real-data ML artifacts reside under gitignored `models/restricted/phase4_2/`. An optional local PostgreSQL container specification (`infrastructure/docker-compose.yml`) and Alembic migrations are provided for relational metadata sync; all unit tests and Parquet/DuckDB analytics run without Docker or a database server.

## Repository structure

```text
.
├── backend/src/stratx/       # Installable package; ML, intelligence, API, domain, analytics, ingestion
├── backend/tests/            # Offline checks and opt-in integrations
├── data/                     # raw, interim, processed, external (restricted data ignored)
├── docs/                     # Data engineering, quality, EDA, capability, and decision records
├── frontend/                 # React, TypeScript, Vite and browser tests
├── infrastructure/           # Reserved for later phases
├── models/                   # Reserved; generated model artifacts are ignored
├── notebooks/                # Exploratory work, subject to data permissions
├── scripts/                  # Reserved for project utilities
├── main.py                   # Preserved pre-existing GRID prototype; not the Phase 1 CLI
├── pyproject.toml            # Primary Python package and tool configuration
└── .env.example              # Safe configuration template
```

## Local setup (Windows PowerShell)

Use a supported Python installation (3.12, 3.13, or 3.14). From the repository root, create a virtual environment only if one does not already exist:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If the repository already has a suitable `.venv`, activate and reuse it rather than replacing it. The legacy `requirements.txt` is retained for the pre-existing prototype; `pyproject.toml` is the package and development dependency source of truth for STRAT-X.

## Environment configuration

Copy the safe template only when no `.env` already exists, then edit only settings needed for local work:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

`STRATX_`-prefixed values configure the application; supported legacy names include `GRID_API_KEY` and `GRID_API_ENDPOINT`. Set `STRATX_GRID_API_KEY` only when GRID has issued an authorized key. `SecretStr` is used for the key; diagnostics never print its value. Do not copy credentials into tickets, logs, notebooks, or commits.

## GRID access and collection

The documented endpoints, operations, rate controls, File Download access restriction, and references are in [docs/GRID_INTEGRATION.md](docs/GRID_INTEGRATION.md). Open Access does **not** include the File Download API; having a key does not prove that the account can list or download files. Check current usage terms and access grants before collection.

```powershell
stratx grid verify --json
stratx grid titles
stratx grid tournaments --search "VCT Americas" --limit 20
stratx grid series --tournament-id TOURNAMENT_ID --limit 1
stratx grid series --team-id TEAM_ID --start-after 2024-01-01T00:00:00Z --limit 5
stratx grid teams --tournament-id TOURNAMENT_ID --limit 1
stratx grid collect --series-id SERIES_ID --dry-run
stratx grid collect --tournament-id TOURNAMENT_ID --limit 1 --dry-run
stratx grid collect --team-id TEAM_ID --start-after 2024-01-01T00:00:00Z --limit 1 --dry-run
stratx grid collect --series-id SERIES_ID
stratx grid inventory
stratx grid validate
stratx grid inspect --series-id SERIES_ID --json
```

`grid verify` performs authenticated Central Data title/schema-name requests and Series State schema-name introspection; File Download remains `not_probed` until an authorized series is supplied (and live `GET /file-download/list/{seriesId}` probes on `2648624` and `2565698` returned HTTP `403` under the current Open Access key). Collection dry-run still performs metadata and file-list requests but writes no files and downloads nothing. Collection defaults to one series and is capped by `STRATX_GRID_MAX_COLLECTION_LIMIT` (default five). Paginated `tournaments` supports `--search` and `--limit` (default `50`), and `series` / `collect` support `--team-id`, `--start-after`, and `--start-before` filters.

Useful configuration includes `STRATX_GRID_CONNECT_TIMEOUT_SECONDS`, `STRATX_GRID_READ_TIMEOUT_SECONDS`, `STRATX_GRID_MAX_RETRY_ATTEMPTS`, `STRATX_GRID_RETRY_BACKOFF_SECONDS`, `STRATX_GRID_MAX_CONCURRENT_REQUESTS`, per-service `STRATX_GRID_*_REQUESTS_PER_MINUTE`, `STRATX_GRID_CACHE_DIR`, `STRATX_GRID_RAW_DATA_DIR`, and download/JSON-validation/archive size limits. See `.env.example` and [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md).

### Official Cloud9 STL Starter Dataset (Phase 2.1)

To resolve the live File Download API `403` blocker during the hackathon, clone the official starter repository **outside** this repository as a sibling directory:

```powershell
git clone --filter=blob:none --sparse https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git ..\stl-hackathon-2026-grid-starter
git -C ..\stl-hackathon-2026-grid-starter sparse-checkout set val val-ability-supplements meta
```

Run bounded offline verification and ingestion (`GRID_STL_OFFICIAL`, stored under ignored `data/processed/stl/`):

```powershell
stratx stl verify --json
stratx stl inventory --size --json
stratx stl series --team Cloud9 --require-supplement --limit 5 --json
stratx stl inspect --series-id 2748746 --json
stratx stl ingest --team Cloud9 --require-supplement --limit 5 --json
stratx stl capabilities --json
```

See [docs/STL_DATASET_INTEGRATION.md](docs/STL_DATASET_INTEGRATION.md) and [docs/HACKATHON_DATA_COMPLIANCE.md](docs/HACKATHON_DATA_COMPLIANCE.md). Never commit `.zst`, `.jsonl`, `meta/*.csv`, or derived restricted artifacts.

## Diagnostics and data directories

After editable installation, from the repository root:

```powershell
stratx --version
stratx --init-data
stratx --json
```

The base diagnostic reports application/Python versions, configuration, directories, and credential presence only; it makes no network request. `stratx grid` commands except `inventory`, `validate`, and `inspect` make authenticated GRID requests. Collected files and SQLite manifests are kept under the ignored `data/raw/grid/`; checkpoints are under ignored `data/cache/grid/`.

## Local data profiling (Phase 3)

All `stratx data` commands are offline. They read only completed/valid entries from the existing `data/raw/grid/manifests/collection.sqlite`, verify path containment, recorded size, and SHA-256, and never modify the manifest or raw files. Profiling defaults to at most five files and 100,000 records per file; `--limit` is capped at 1,000 files and `--record-limit` at 1,000,000 records.

```powershell
stratx data inventory --json
stratx data profile --json
stratx data validate --limit 1
stratx data process --limit 1 --dry-run --json
stratx data process --limit 1 --json
stratx data quality --json
stratx data features --json
stratx data eda --json
stratx data capabilities --json
```

Profiles contain structure only (field paths, JSON types, presence/null counts, record counts, and issue codes); they do not contain raw values. Processed profile artifacts are written atomically to ignored `data/interim/profiles/schema-v1/`, keyed by source path, checksum, and profile version. `--dry-run` performs local manifest/checksum/profile reads but creates no output. Missing manifests or eligible records produce a blocked status and exit code `3`; commands do not call GRID, PostgreSQL, or external services. `data eda` intentionally reports that empirical analysis is blocked until permitted real files exist. The current repository has no collection manifest or downloaded GRID files, so real-data profiling, match reconstruction, Parquet/relational schemas, and EDA remain unverified/unimplemented.

## Synthetic data, analytics, and features (Phase 3.1)

All commands below are local/offline. The generator is deterministic for a given seed and creates fictional `SYNTHETIC` records only. Use the returned content-addressed `dataset_id` in later commands; the default store is under ignored `data/processed/analytics/`, or select a separate `--store-dir`.

```powershell
stratx synthetic generate --seed 7 --series 6 --teams 4 --maps 3 --json
stratx dataset inventory --json
stratx dataset normalize --input PATH_TO_GENERATED_DATASET_JSON --source synthetic --json
stratx dataset validate --dataset-id DATASET_ID --json
stratx analytics compute --dataset-id DATASET_ID --json
stratx analytics team --dataset-id DATASET_ID --team-id syn-team-01 --json
stratx analytics player --dataset-id DATASET_ID --player-id syn-player-01-01 --json
stratx analytics compare --dataset-id DATASET_ID --team-ids syn-team-01 syn-team-02 --json
stratx features export --dataset-id DATASET_ID --json
stratx analytics result --dataset-id DATASET_ID --kind analytics --artifact-id ARTIFACT_ID --json
```

`stratx dataset normalize --input PATH --json` accepts a canonical `LOCAL_FIXTURE` dataset envelope by default; `--source synthetic` explicitly selects a canonical `SYNTHETIC` envelope and preserves its labels. Neither option infers a GRID mapping. Dataset versions and analytics/feature results are content-addressed JSON, each retaining the source label and lineage to its dataset version. Metrics, formulas, and null/unavailable behavior are documented in [docs/ANALYTICS_METRICS.md](docs/ANALYTICS_METRICS.md); internal contracts are in [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md), and exported feature fields/cutoffs are in [docs/FEATURE_REGISTRY.md](docs/FEATURE_REGISTRY.md). Synthetic statistics are not evidence about real players, real GRID data, or model performance. The GRID provider intentionally fails closed until an authorized source mapping is verified.

## Machine learning foundation (Phase 6)

The Phase 6 increment keeps model development functional with explicitly labelled local data while preserving the GRID governance blocker. `stratx ml readiness` gives local inventory, eligible examples, date coverage, class counts, feature missingness, and task blockers; it does not assert that a dataset is complete.

Generate separate training and later inference datasets. The later series is a retrospective synthetic simulation, not an actual prediction made at the series start:

```powershell
$train = stratx synthetic generate --seed 31 --series 16 --teams 4 --maps 3 --json | ConvertFrom-Json
$future = stratx synthetic generate --seed 31 --series 20 --teams 4 --maps 3 --json | ConvertFrom-Json
stratx ml readiness --json
$model = stratx ml train --dataset-id $train.dataset_id --seed 17 --test-fraction 0.25 --validation-fraction 0.2 --json | ConvertFrom-Json
stratx ml evaluate --model-id $model.model.model_id --json
stratx ml models list --json
stratx ml predict --dataset-id $future.dataset_id --series-id syn-series-0020 --model-id $model.model.model_id --json
stratx intelligence team --dataset-id $future.dataset_id --team-id syn-team-01 --json
stratx intelligence player --dataset-id $future.dataset_id --player-id syn-player-01-01 --json
stratx intelligence map --dataset-id $future.dataset_id --json
stratx intelligence map-matchup --dataset-id $future.dataset_id --team-a-id syn-team-01 --team-b-id syn-team-02 --json
stratx intelligence patterns --dataset-id $future.dataset_id --team-id syn-team-01 --json
stratx intelligence scouting --dataset-id $future.dataset_id --team-id syn-team-01 --json
stratx intelligence recommendations --dataset-id $future.dataset_id --team-id syn-team-01 --json
stratx api serve
```

`stratx ml train` compares a prevalence baseline, logistic regression, and random forest across series-grouped chronological selection-training, validation, and final-test periods. Candidate preprocessing is fitted on selection-training rows; the selected model is refit on training plus validation rows, then evaluated once on the final test period, which does not affect selection or fitted state. Model artifacts explicitly carry `EXPERIMENTAL` lifecycle status. Inference requires a target starting strictly after the final-fit cutoff. Historical targets are identified as retrospective when the actual training time is later. Evaluation reports accuracy, precision, recall, F1, ROC-AUC when both classes exist, log loss, Brier score, and descriptive calibration bins. Probabilities are not calibrated confidence. Registry artifacts contain bounded JSON numeric parameters and checksums, never executable pickle data. Only existing pre-match features are implemented; no site, round-level, strategy, utility, Operator, or anomaly model is claimed. See [docs/FEATURE_ENGINEERING.md](docs/FEATURE_ENGINEERING.md), [docs/ML_ARCHITECTURE.md](docs/ML_ARCHITECTURE.md), and [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md).

`stratx intelligence` reports are descriptive and retain sample counts, source labels, and series/match/round references. Rule thresholds are screening heuristics. Recommendations are coach-review prompts, not causal claims or guaranteed improvements. Map matchup output is a historical win-rate contrast only, and is marked insufficient unless each team has at least three completed appearances on that map. See [docs/TACTICAL_INTELLIGENCE.md](docs/TACTICAL_INTELLIGENCE.md).

### Tactical scouting engine (Phase 4 & Phase 4.1 Full-Corpus Modernization)

`stratx scout` now unifies full-corpus `GRID_STL_OFFICIAL` DuckDB/Parquet analytics (`--source stl`, auto-detected via `--source auto`) alongside JSON snapshots (`--source json`), resolving per-match historical team membership across transfers via `HistoricalTeamResolver` (`232` transferred players resolved cleanly), reporting series-cluster bootstrap 95% CIs, Cohen's `h` effect sizes, Benjamini-Hochberg FDR vulnerability screens, freeze-time `loadoutValue` economy tiers, defuse vs elimination post-plant splits, single-map `cast_origin`/`weapon_possession` coordinate density grids, deterministic round combat timelines, up to `6` gitignored PNG charts, and `10` loopback FastAPI endpoints under `/api/v1/stl/scout/*`.

```powershell
# Official 817-series GRID_STL_OFFICIAL tactical scouting
stratx scout team --source stl --team-id 79 --format json
stratx scout player --source stl --player-id 12489 --format json
stratx scout economy --source stl --team-id 79 --format json
stratx scout post-plant --source stl --team-id 79 --format json
stratx scout heatmap --source stl --team-id 79 --map-id haven --format json
stratx scout patterns --source stl --team-id 79 --format json
stratx scout weaknesses --source stl --team-id 79 --format json
stratx scout compare --source stl --team-a 79 --team-b 337 --format json
stratx scout report --source stl --team-id 79 --charts --format markdown
stratx scout capabilities --source stl --format json

# Unsupported capabilities fail closed cleanly (exit code 3)
stratx scout sites --source stl --team-id 79
stratx scout rotations --source stl --team-id 79

# Synthetic JSON snapshot workflow preserved intact
$sample = stratx synthetic generate --seed 31 --series 8 --teams 4 --maps 3 --json | ConvertFrom-Json
stratx scout team --source json --dataset-id $sample.dataset_id --team-id syn-team-01 --format json
```

See [docs/TACTICAL_ENGINE.md](docs/TACTICAL_ENGINE.md), [docs/METRIC_DEFINITIONS.md](docs/METRIC_DEFINITIONS.md), [docs/SPATIAL_ANALYSIS.md](docs/SPATIAL_ANALYSIS.md), [docs/SCOUTING_REPORTS.md](docs/SCOUTING_REPORTS.md), and [docs/STATISTICAL_METHODOLOGY.md](docs/STATISTICAL_METHODOLOGY.md).

The local API is available at `http://127.0.0.1:8000/api/v1`; its OpenAPI page is at `/docs`. It has no authentication and must not be exposed outside loopback. `GRID_VERIFIED` training is rejected until use rights and source semantics are approved. New model artifacts are stored under ignored `models/registry/v2/`; older cards without a model data cutoff are rejected, not silently migrated.

## Quality checks

```powershell
ruff check backend/src backend/tests
ruff format --check backend/src backend/tests
mypy
pytest
```

These commands are also run by GitHub Actions without API keys, databases, or paid services.

## Data usage and security

No live API File Download collection has occurred (`403 Forbidden`). Official Cloud9 STL starter data (`GRID_STL_OFFICIAL`) is kept external (`../stl-hackathon-2026-grid-starter`) and normalized locally under gitignored `data/restricted/grid_stl/` (`.gitignore` excludes `data/restricted/`, `*.parquet`, `*.duckdb`, `*.sqlite*`, `*.zst`, `*.jsonl`, `models/restricted/`, and `.env`). `.env` was safely untracked from the Git index in Phase 2.2 (`PROB-002` solved) while preserving the local file.

## Phase 2.2 Analytical Corpus & Feature Commands

```powershell
stratx stl process --limit 25 --workers 2 --batch-size 10 --json
stratx stl process --all-eligible --workers 2 --batch-size 10 --no-tracemalloc --json
stratx stl processing-status --json
stratx stl quality-report --json
stratx stl reconcile --json
stratx stl storage-info --benchmark --json

stratx features build --source grid-stl --json
stratx features split --json
stratx features leakage-check --json
stratx features sanity-check --json
stratx features inventory --json
```

See [docs/ANALYTICAL_STORAGE.md](docs/ANALYTICAL_STORAGE.md), [docs/FULL_CORPUS_PROCESSING.md](docs/FULL_CORPUS_PROCESSING.md), [docs/DATA_QUALITY.md](docs/DATA_QUALITY.md), [docs/FEATURE_STORE.md](docs/FEATURE_STORE.md), [docs/FEATURE_CATALOG.md](docs/FEATURE_CATALOG.md), [docs/DATA_LEAKAGE_PREVENTION.md](docs/DATA_LEAKAGE_PREVENTION.md), and [docs/PROCESSING_BENCHMARKS.md](docs/PROCESSING_BENCHMARKS.md).

## Phase 3 Data Engineering, EDA & PostgreSQL Commands

```powershell
# Unified offline `stratx data` workflow (`--source auto|stl|raw`)
stratx data inventory --source stl --json
stratx data profile --source stl --limit 3 --record-limit 500 --json
stratx data validate --source stl --limit 2 --record-limit 200 --json
stratx data process --source stl --limit 5 --dry-run --json
stratx data quality --source stl --json
stratx data features --source stl --json
stratx data capabilities --source stl --json

# Reproducible full-corpus exploratory analysis + 11 labeled Matplotlib PNG charts
stratx data eda --source stl --charts --json

# Local Docker PostgreSQL 16 (`127.0.0.1:5433`, named volume `infrastructure_stratx_pgdata`)
docker compose --env-file .env -f infrastructure/docker-compose.yml up -d --wait
stratx db status --json
stratx db migrate --dry-run --json
stratx db migrate --json
stratx db sync --json
docker compose --env-file .env -f infrastructure/docker-compose.yml down
```

`stratx data` supports unified source selection across both the `GRID_STL_OFFICIAL` Parquet/DuckDB corpus (`817` series, `1,983` games, `40,595` rounds) and raw Phase 2 manifests (`data/raw/grid/`). Offline analytics, EDA, and default unit tests continue to run without Docker or PostgreSQL; opt-in integration suites run with `STRATX_RUN_STL_INTEGRATION=1` and `STRATX_RUN_POSTGRES_INTEGRATION=1`.

## Phase 4.2 Real-Data ML, Optimization & Explainable AI Commands

```powershell
# Audit expanded 6-table feature store (schema 4.2.0, 14/14 leakage checks)
stratx features build --source grid-stl --json
stratx ml validate-features --json
stratx ml inventory --json

# Compare baselines + Optuna-tuned families on validation only (frozen test untouched)
stratx ml compare --task series --tune-trials 15 --calibration sigmoid --json
stratx ml registry --json

# Explainability, benchmarks, spatial cast-origin clusters & descriptive anomalies
stratx ml explain --model-id series_catboost_sigmoid_s42_20261215T081114 --json
stratx ml benchmark --model-id series_catboost_sigmoid_s42_20261215T081114 --json
stratx ml spatial-cluster --map-id haven --side ATTACK --json
stratx ml operator-tendencies --json
stratx ml anomaly-check --json
```

See [docs/ML_ARCHITECTURE.md](docs/ML_ARCHITECTURE.md), [docs/MODEL_VALIDATION.md](docs/MODEL_VALIDATION.md), [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md), [docs/DATA_LEAKAGE_PREVENTION.md](docs/DATA_LEAKAGE_PREVENTION.md), and [docs/FEATURE_CATALOG.md](docs/FEATURE_CATALOG.md).

## Phase 4.3 Unified Tactical & Predictive Intelligence Commands

```powershell
# Offline evidence-grounded tactical scouting + causal PRE_SERIES / PRE_MAP ML + NLG
stratx intelligence capabilities --json
stratx intelligence team --team-id 79 --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence opponent --team-id 79 --opponent-id 337 --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence prepare --team-id 79 --opponent-id 337 --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence maps --team-id 79 --opponent-id 337 --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence players --team-id 337 --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence recommendations --team-id 79 --opponent-id 337 --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence compare --team-id 79 --opponent-id 337 --scenario recent_vs_long_term --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence report --team-id 79 --opponent-id 337 --cutoff 2026-04-01T00:00:00Z --format markdown --save --json
stratx intelligence evidence --team-id 79 --opponent-id 337 --cutoff 2026-04-01T00:00:00Z --json
stratx intelligence benchmark --team-id 79 --opponent-id 337 --cutoff 2026-04-01T00:00:00Z --json
```

See [docs/TACTICAL_INTELLIGENCE.md](docs/TACTICAL_INTELLIGENCE.md), [docs/STATISTICAL_METHODOLOGY.md](docs/STATISTICAL_METHODOLOGY.md), and [docs/SCOUTING_REPORTS.md](docs/SCOUTING_REPORTS.md).

## Phase 5 Utility Intelligence, Operator Profiler & Interactions (`stratx utility`, `stratx operator`)

```powershell
# Official STL DuckDB/Parquet corpus (`1,450,242` ability casts & `28,703` Operator rows; `--source auto|stl|json`)
stratx utility capabilities --source stl
stratx utility overview --team-id 79 --source stl
stratx utility heatmap --team-id 79 --map-id haven --layer activation_origin --source stl
stratx utility coordination --team-id 79 --window-seconds 8 --source stl
stratx utility library --team-id 79 --map-id haven --source stl
stratx utility report --team-id 79 --charts --format markdown

stratx operator capabilities --source stl
stratx operator profile --player-id 10636 --source stl
stratx operator openings --player-id 10636 --source stl
stratx operator heatmap --team-id 79 --map-id haven --layer freeze_time_possession --source stl
stratx operator economy --team-id 79 --source stl
stratx operator report --team-id 79 --charts --format markdown

stratx scout interactions --source stl --team-id 79
stratx scout report --source stl --team-id 79 --include-specialists --format markdown
```

See [docs/UTILITY_INTELLIGENCE.md](docs/UTILITY_INTELLIGENCE.md), [docs/UTILITY_PLACEMENT.md](docs/UTILITY_PLACEMENT.md), [docs/OPERATOR_PROFILER.md](docs/OPERATOR_PROFILER.md), and [docs/UTILITY_OPERATOR_INTERACTIONS.md](docs/UTILITY_OPERATOR_INTERACTIONS.md).

## Phase 6 ML & Predictive Intelligence Commands (`stratx ml`)

Requires standard CPU laptop resources (`numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `shap`, `pyarrow`, `duckdb`, `matplotlib` — zero GPU required).

```powershell
# Assess GRID_STL_OFFICIAL + Feature Store v4.2.0 readiness
stratx ml readiness --json

# Build & validate versioned Parquet ML datasets + SHA-256 manifests
stratx ml datasets build --task round-outcome --json
stratx ml datasets build --task utility-pattern --json
stratx ml datasets build --task operator-tendency --json
stratx ml datasets validate --json

# Train specialized dev models & run unsupervised clustering / anomaly checks
stratx ml train --task utility-pattern --json
stratx ml train --task operator-tendency --json
stratx ml cluster --entity player --charts --json
stratx ml cluster --entity team --charts --json
stratx ml cluster --entity strategy-exploratory --json
stratx ml anomaly-check --enhanced --charts --json

# Backtesting, drift health, promotion gate, standardized inference, model cards & scouting integration
stratx ml backtest --model-id series_catboost_sigmoid_s42_20261215T081114 --charts --json
stratx ml drift --model-id series_catboost_sigmoid_s42_20261215T081114 --charts --json
stratx ml models promote --model-id series_catboost_sigmoid_s42_20261215T081114 --apply --json
stratx ml report --model-id series_catboost_sigmoid_s42_20261215T081114 --json
stratx ml predict --model-id series_catboost_sigmoid_s42_20261215T081114 --target-id 2748746 --standardized --json
stratx scout report --source stl --team-id 79 --opponent-id 337 --include-predictions --format markdown
```

Known limitations: bombsite (`A`/`B`/`C`) prediction, supervised round strategy classification, `IN_ROUND` streaming prediction, and utility landing prediction fail closed because the required telemetry is absent from `GRID_STL_OFFICIAL`. See [docs/ML_ARCHITECTURE.md](docs/ML_ARCHITECTURE.md), [docs/PREDICTION_TASKS.md](docs/PREDICTION_TASKS.md), [docs/ML_DATASETS.md](docs/ML_DATASETS.md), [docs/LEAKAGE_PREVENTION.md](docs/LEAKAGE_PREVENTION.md), [docs/MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md), and [docs/MODEL_EXPLAINABILITY.md](docs/MODEL_EXPLAINABILITY.md).

## Phase 7 Knowledge Base & Hybrid RAG Commands (`stratx knowledge`)

Runs 100% offline on CPU using quantized ONNX `BAAI/bge-small-en-v1.5` (`384`-d, MIT), SQLite WAL + FTS5 + Okapi BM25, live structured `CorpusTacticalEngine` / `CorpusUtilityEngine` / `CorpusOperatorEngine` / approved ML inference retrieval, and deterministic citation/numerical verification (`LLM_API_KEY` optional; external AI strictly blocked on `GRID_STL_OFFICIAL` sources).

```powershell
# Inspect source permissions & build bounded local knowledge index
stratx knowledge readiness --json
stratx knowledge ingest --all-approved --limit 5 --embedding-model BAAI/bge-small-en-v1.5 --json
stratx knowledge index status --json

# Hybrid search, evidence lookup, bounded context, and grounded QA (zero API key required)
stratx knowledge search --query "Cloud9 tactical attack and Haven utility cast origins" --mode hybrid --json
stratx knowledge ask --query "What are OXY confirmed Operator kills and possessions?" --json
stratx knowledge evidence --id "series:2748746" --json
stratx knowledge context --query "Cloud9 utility and Operator interactions" --json

# Retrieval & grounding benchmarks, observability & report
stratx knowledge evaluate --mode all --top-k 5 --embedding-model BAAI/bge-small-en-v1.5 --json
stratx knowledge health --json
stratx knowledge report --json
```

See [docs/KNOWLEDGE_ARCHITECTURE.md](docs/KNOWLEDGE_ARCHITECTURE.md), [docs/RAG_ARCHITECTURE.md](docs/RAG_ARCHITECTURE.md), [docs/KNOWLEDGE_SOURCES.md](docs/KNOWLEDGE_SOURCES.md), [docs/EMBEDDING_MODELS.md](docs/EMBEDDING_MODELS.md), [docs/RETRIEVAL_EVALUATION.md](docs/RETRIEVAL_EVALUATION.md), [docs/GROUNDING_AND_CITATIONS.md](docs/GROUNDING_AND_CITATIONS.md), [docs/RAG_SECURITY.md](docs/RAG_SECURITY.md), and [docs/AGENT_TOOL_CONTRACTS.md](docs/AGENT_TOOL_CONTRACTS.md).

## Phase 8 Agentic AI & Tactical Recommendations (`stratx agents`)

Orchestrates deterministic Phase 4–6 analytics, approved ML inference, and Phase 7 Hybrid RAG inside a stateful **LangGraph (`langgraph==1.3.3`)** multi-agent supervisor workflow (`9` specialized roles, `24` allowlisted Pydantic-typed tools, deterministic claim verification & bounded critic revision, TTL session memory, human review gates, and `20`-section coaching reports). Runs 100% offline deterministically (`$0.00`, `0` API keys required) while blocking external cloud LLM transmission of restricted `GRID_STL_OFFICIAL` records.

```powershell
# Inspect Phase 8 readiness, registered tools & DAG execution plans
stratx agents readiness --json
stratx agents tools list --json
stratx agents plan --query "Prepare full coaching report against Cloud9 on Haven" --team-id 79 --map haven --json

# Run full composition-aware coaching report, follow-up session query, & strategy prep
stratx agents report --team-id 79 --map haven --comp omen --comp sova --comp jett --comp killjoy --comp "kay/o" --save --json
stratx agents ask --query "Focus only on Haven and make a shorter coaching report" --session-id <session_id> --json

# Session, checkpoint, human review, trace & benchmark inspection
stratx agents sessions list --json
stratx agents workflows list --json
stratx agents review <workflow_id> --decision APPROVED --note "Verified by coaching staff" --json
stratx agents traces <workflow_id> --json
stratx agents evaluate --json
```

See [docs/AGENT_ARCHITECTURE.md](docs/AGENT_ARCHITECTURE.md), [docs/AGENT_WORKFLOWS.md](docs/AGENT_WORKFLOWS.md), [docs/AGENT_REGISTRY.md](docs/AGENT_REGISTRY.md), [docs/TACTICAL_RECOMMENDATIONS.md](docs/TACTICAL_RECOMMENDATIONS.md), [docs/SCENARIO_ANALYSIS.md](docs/SCENARIO_ANALYSIS.md), [docs/COACHING_REPORTS.md](docs/COACHING_REPORTS.md), [docs/AGENT_MEMORY.md](docs/AGENT_MEMORY.md), [docs/AGENT_SECURITY.md](docs/AGENT_SECURITY.md), [docs/AGENT_EVALUATION.md](docs/AGENT_EVALUATION.md), and [docs/AGENT_OBSERVABILITY.md](docs/AGENT_OBSERVABILITY.md).

## Phase 9 Unified Backend & API Platform (`stratx api`)

Exposes Phases 1-8 through a modular-monolith **FastAPI** `/api/v1` platform (`120` hardened v1 + health paths and `131` operations exported to [`docs/contracts/openapi.v1.json`](docs/contracts/openapi.v1.json), with legacy loopback routes disabled by default via `api_enable_legacy_loopback_routes=False`), **Argon2id + HS256 JWT + `HttpOnly`/CSRF + rotating refresh** auth, **RBAC + BOLA** ownership checks, PostgreSQL `16.16` persistence (`20261216_0005`), background workflow workers with crash recovery, **`Last-Event-ID` SSE streaming**, multi-turn conversations, versioned reports/exports, `VersionedTTLCache`, and sliding-window rate limiting.

```powershell
# Migrate PostgreSQL cleanly (or inspect offline DDL with --dry-run)
stratx db migrate --json

# Provision a local coach or admin account
stratx api provision-user --username head_coach --role coach

# Export OpenAPI v1 contract for Phase 10 frontend
stratx api export-openapi --output docs/contracts/openapi.v1.json

# Run unified API server (embedded worker enabled by default) or standalone worker
stratx api serve --host 127.0.0.1 --port 8000
stratx api worker --worker-id worker-1
```

See [docs/BACKEND_ARCHITECTURE.md](docs/BACKEND_ARCHITECTURE.md), [docs/API_REFERENCE.md](docs/API_REFERENCE.md), [docs/AUTHENTICATION.md](docs/AUTHENTICATION.md), [docs/AUTHORIZATION.md](docs/AUTHORIZATION.md), [docs/BACKGROUND_JOBS.md](docs/BACKGROUND_JOBS.md), [docs/WORKFLOW_STREAMING.md](docs/WORKFLOW_STREAMING.md), [docs/VISUALIZATION_CONTRACTS.md](docs/VISUALIZATION_CONTRACTS.md), [docs/FRONTEND_INTEGRATION.md](docs/FRONTEND_INTEGRATION.md), [docs/API_SECURITY.md](docs/API_SECURITY.md), [docs/BACKEND_TESTING.md](docs/BACKEND_TESTING.md), and [docs/BACKEND_PERFORMANCE.md](docs/BACKEND_PERFORMANCE.md).

## Phase 11 Testing, Security & Optimization Verification

Default automated QA executes offline (`$0.00` external LLM costs) without touching or committing restricted datasets:

```powershell
# Backend static checks & offline unit/security/correctness suite
ruff format --check backend/src backend/tests
ruff check backend/src backend/tests
mypy backend/src
pytest backend/tests -q

# Frontend contract sync, typecheck, lint, formatting, unit tests & production build
cd frontend ; npm ci ; npm run typecheck ; npm run lint ; npm run format:check ; npm test ; npm run build ; npm run test:e2e ; npm run test:polish
```

**Verified Known Limitations & Data Governance:** Local PostgreSQL (`127.0.0.1:5433`) and `GRID_STL_OFFICIAL` (`817` series) remain hackathon-only and must not be publicly redistributed; `pytest-cov`, `pip-audit`, `bandit`, `semgrep`, `gitleaks`, and `axe-core` were unavailable in this offline environment; real browser workflow initiation requires supplying a session BYOK LLM key (`Settings`).

See [docs/QUALITY_ASSURANCE.md](docs/QUALITY_ASSURANCE.md), [docs/SECURITY_AUDIT.md](docs/SECURITY_AUDIT.md), [docs/DEPENDENCY_AUDIT.md](docs/DEPENDENCY_AUDIT.md), [docs/AI_EVALUATION.md](docs/AI_EVALUATION.md), [docs/ML_VALIDATION.md](docs/ML_VALIDATION.md), [docs/PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md), [docs/LOAD_TESTING.md](docs/LOAD_TESTING.md), [docs/ACCESSIBILITY_REPORT.md](docs/ACCESSIBILITY_REPORT.md), [docs/RECOVERY_GUIDE.md](docs/RECOVERY_GUIDE.md), [docs/BUG_TRACKER.md](docs/BUG_TRACKER.md), and [docs/RELEASE_READINESS.md](docs/RELEASE_READINESS.md).

## Current development status

Phase 11 (Testing, Security & Optimization) is complete and verified; Phase 12 (Deployment & Hackathon Submission) requires explicit user approval. See [PROJECT_STATUS.md](PROJECT_STATUS.md) and [docs/RELEASE_READINESS.md](docs/RELEASE_READINESS.md).
