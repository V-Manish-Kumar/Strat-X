# GRID Data Governance and Security

## Verified public-access caveat

The GRID Open Access documentation reviewed for Phase 2 states that File Download is not included in Open Access. The Cloud9 × JetBrains hackathon quickstart describes file-list/download workflows, but access is dependent on the account grant. Public docs and a configured API key do not establish that this project is authorized for every service, tournament, series, or file.

The hackathon application-form URL returned 404 during documentation review. The current application terms, grant-specific rights, and exact retention/redistribution rules therefore require human confirmation from GRID or the hackathon organizers. No permission is inferred from the presence of a credential.

The configured account successfully queried Central Data titles, paginated tournaments (1,970 VALORANT tournaments including VCT Americas and Masters Madrid), `allSeries`, `series(id)`, and `seriesState(id)` on 2026-12-08 and 2026-12-14. Live `GET /file-download/list/{seriesId}` probes on Masters Madrid (`2648624`) and VCT Americas (`2565698`) returned **HTTP `403 Forbidden`**, confirming the current key does not have File Download access; no raw match files were downloaded or stored.

## Permission matrix

| Topic | Status | Required handling |
| --- | --- | --- |
| API key usage | Documented `x-api-key`; account grant required | Store locally in `.env`; do not log, commit, display, or send outside allow-listed GRID HTTPS API hosts. |
| Central Data / Series State | Public API endpoints and examples documented; account entitlement not yet proven | Probe only with the issued key and stop on 401/403. |
| File Download | Explicitly excluded from Open Access; hackathon account permission unverified | Do not list/download unless the account is authorized; no bypass or alternate credentials. |
| Hackathon tournament/time scope | Approved investigation records VCT Americas and Masters Madrid within the recent two-year scope | Confirm current grant scope before collection; do not broaden batch selection. |
| Local storage and retention | Account-specific terms unverified | Keep data local and ignored; ask GRID for retention/deletion rules before collecting beyond a bounded test. |
| Raw data redistribution/public datasets | Unverified | Do not commit or share raw GRID content, sample archives, screenshots, or signed URLs. |
| Derived statistics and reports | Unverified | Do not publish or distribute without confirming whether derived outputs are permitted and whether they remain restricted. |
| Model training and model publication | Unverified | No training in Phase 2; obtain explicit permission before using GRID data or publishing artifacts. |
| Public demo and post-hackathon use | Unverified | Confirm scope, audience, duration, and post-event rights with the grant holder/GRID. |
| Non-commercial/hackathon usage | Exact terms unverified | Do not infer a general non-commercial license from hackathon participation. |

## Repository controls

- `.env`, raw/interim/processed/external data, GRID cache/checkpoints, model artifacts, logs, build output, and local IDE state are ignored for new additions.
- `.gitignore` cannot untrack files already tracked. Previously staged `.env` (`PROB-002`) was safely removed from the Git index in Phase 2.2 via `git rm --cached -f -- .env` while preserving the local `.env` file on disk; `git rev-parse --verify HEAD` confirmed no commits existed in repository history. Additionally, `data/restricted/` (Parquet shards, `stratx.duckdb`, feature stores, and SQLite manifests) is excluded in `.gitignore`.
- SQLite manifests and checkpoints do not store API keys, headers, signed URLs, or URL query parameters. Errors are bounded and key-redacted before they are reported or persisted.
- No real GRID responses or restricted raw files are included in tests; fixtures are synthetic and identified as such.
- Do not upload raw GRID data to GitHub, external LLMs, telemetry services, or third-party storage without explicit verified authorization.

## Sources and follow-up

Review current terms before each collection from [GRID public documentation](https://docs.grid.gg/public/documentation), the [GRID hackathon quickstart](https://grid.helpjuice.com/hackathon-data-quickstart?kb_language=en_US), [hackathon resources](https://cloud9.devpost.com/resources), and the applicable account grant. Unclear terms must remain marked unverified; request written human confirmation rather than relying on assumptions.

## Phase 3 local processing status (2026-12-09)

- No GRID raw source files or collection manifest were present in the inspected project, and this phase made no GRID requests or downloads.
- Profiling output is structural metadata only and is written locally under ignored `data/interim/`; nevertheless, whether derived profiles are retainable or shareable is unverified. Treat them as restricted until the applicable grant/terms say otherwise.
- Automated fixtures are clearly synthetic and use temporary directories; no real records are stored in the repository or used as evidence.
- Do not run collection or upload raw/derived outputs until the account grant, retention period, redistribution rules, and intended demo/use are confirmed in writing.

## Phase 3.1 synthetic/local analytics status

- The Phase 3.1 generator creates fictional, deterministic `SYNTHETIC` records locally and makes no GRID requests. Synthetic output, analytics, feature exports, and tests are not GRID data, real professional performance, or evidence of predictive accuracy.
- Canonical local fixture ingestion requires the `LOCAL_FIXTURE` label and matching provenance. The reserved GRID provider fails closed; no GRID field mapping or data capability was added.
- Local generated datasets and analytics results use content-addressed JSON under the ignored processed-data area. This task did not modify the raw GRID store or collection manifest.
- Repository security check: `.env` is staged/indexed and also modified in the working tree (`AM`); its contents were not opened or displayed. It may contain sensitive configuration, so the repository owner should inspect it safely before commit. No index change or credential rotation was performed.

## Phase 4 model and intelligence handling

- Model training, evaluation, and examples use `SYNTHETIC` or explicitly labelled `LOCAL_FIXTURE` datasets only. `GRID_VERIFIED` model training fails closed because model-training and derived-data permissions remain unverified.
- Synthetic predictions, metrics, scouting reports, map contrasts, patterns, and recommendations are functional demonstrations, not real professional match evidence or accuracy claims. Every response preserves its source label and relevant dataset/series/match/round references.
- Local numeric model metadata/artifacts are stored under ignored `models/registry/`; generated dataset and analytics outputs remain under ignored processed storage. Do not publish models or derived artifacts until applicable terms authorize it.
- The FastAPI service has no authentication and is intended only for loopback development use. Do not bind it publicly or expose it through a proxy/tunnel.
- No GRID records were used to train, evaluate, explain, or generate Phase 4 intelligence. No additional collection or upload was performed.

## Phase 4 tactical scouting increment (2026-12-10)

- The tactical engine and tests operate on explicitly labelled `SYNTHETIC` or local internal contracts; no GRID calls, downloads, raw files, or model training were performed for this increment.
- Tactical JSON/Markdown/CSV outputs contain derived metrics and internal evidence identifiers. Their retention and sharing rights are not established by synthetic tests; treat any future GRID-derived reports as restricted until the applicable grant/terms authorize them.
- No unsupported coordinates, site labels, map regions, rotations, or map-control conclusions are created. See `docs/SPATIAL_ANALYSIS.md` for required evidence before any spatial work.

## Phase 5 local specialist observations

- The companion file is locally supplied and bound to a source-labelled base dataset by content hash. Its labels, `HUMAN_VERIFIED` metadata status and coverage declarations are supplied by the user; none independently establishes GRID origin, permission, semantic correctness or completeness.
- Metadata, coordinates and evidence identifiers may themselves be sensitive or restricted. Do not commit, publish, share, or upload restricted companions, metadata, or derived reports without confirmed rights; use clearly labelled fictional fixtures for demonstrations.
- This partial implementation adds no GRID source mappings, data or network integration and no dependency. Real-data access, retention, redistribution, derived-output and model-training rights remain unverified. No new usage right follows from the local validation code.

## Phase 6 experimental ML increment

- Only explicitly labelled `SYNTHETIC`/`LOCAL_FIXTURE` datasets are permitted for the current model workflow; `GRID_VERIFIED` training remains blocked pending verified source semantics and training/derived-data rights.
- All model cards are marked `EXPERIMENTAL`; a local evaluation, even on a separate chronological test period, does not authorize public release or establish professional predictive validity.
- The bounded synthetic verification dataset and numeric model artifact were written under ignored `data/processed/phase6-verification/`; they contain fictional data, not GRID records. No live GRID requests, credential changes, or Git index modifications were made.

## Phase 2.1 Official STL Starter Dataset Governance (2026-12-14)

- The official Cloud9 × JetBrains Sky's The Limit 2026 starter dataset (`stl-hackathon-2026-grid-starter`, commit `af2355877299e99b27e247951415e6fb5a40fc82`) is governed by its proprietary `LICENSE.md`: hackathon-period project development, testing, judging, and project-scoped ML evaluation are permitted (`SourceLabel.GRID_STL_OFFICIAL`); redistribution, Git commits of raw/derived files, commercial use, and post-hackathon use are prohibited.
- Live GRID API data (`GRID_VERIFIED`) remains separately governed and disabled for File Download (`403 Forbidden`) and ML training (`DataValidationError`). See [`docs/HACKATHON_DATA_COMPLIANCE.md`](HACKATHON_DATA_COMPLIANCE.md).

## Phase 2.2 Restricted Analytical & Feature Store Governance

- Normalized analytical Parquet shards, `stratx.duckdb`, `processing.sqlite`, and restricted feature tables reside exclusively under gitignored `data/restricted/grid_stl/`.
- All Phase 2.2 analytical views and feature queries remain read-only/parameterized; no raw JSONL dumps or restricted Parquet downloads are exposed via CLI or FastAPI.
- The independent chronological test set frozen inside `data/restricted/grid_stl/features/split_manifest.json` remains untouched during Phase 2.2 baseline ML sanity checks.

## Phase 3 & 3.3 Data Engineering, Quarantine, EDA & PostgreSQL Governance (2026-12-15)

- **Canonical Data Models & Lineage (`stratx.database`, `stratx.schemas.lineage`):** SQLAlchemy 2.0 ORM (`12` relational catalog/match/quality tables) and `EvidenceReference`/`CanonicalEventRecord` preserve original GRID IDs (`series_id`, `game_id`, `round_id`, `team_id`, `player_id`) and dataset commit SHA without copying restricted raw event payloads into relational tables.
- **`QuarantineStore` (`data/restricted/grid_stl/quarantine/quarantine.jsonl`):** Rejected and `invalid_session_only` series (`40` series) are recorded using safe reason codes, severity (`RECOVERABLE_ERROR`/`CRITICAL_ERROR`), counts, and SHA-256 checksums only—raw JSONL lines and API secrets are never echoed. `data/restricted/` is gitignored.
- **Compressed Stream Structural Profiling (`profile_stl_dataset`):** `.jsonl.zst` files are streamed line-by-line into value-free structural schema profiles under gitignored `data/interim/profiles/`; no compressed source corpus is expanded onto disk or committed.
- **Restricted Exploratory Reports & Charts (`data/restricted/grid_stl/eda/`):** `eda_summary.json` and the `11` exploratory Matplotlib PNGs (`charts/`) summarize aggregated descriptive statistics across `GRID_STL_OFFICIAL` only and remain strictly outside Git.
- **PostgreSQL Container, Named Volume & Credentials:**
  - Local PostgreSQL `16.16` runs inside Docker Desktop (`infrastructure/docker-compose.yml`, image `postgres:16-alpine`, container `stratx-postgres`, `restart: unless-stopped`), bound strictly to loopback `127.0.0.1:5433` (avoiding collision with host Windows PostgreSQL on `5432`).
  - Database storage persists in the named Docker volume `infrastructure_stratx_pgdata` (excluded from Git; contains only `GRID_STL_OFFICIAL` canonical relational metadata/match structure, `0` raw JSONL feeds).
  - Strong local random credentials (`POSTGRES_PASSWORD`) and `STRATX_DATABASE_URL` live exclusively in the untracked, gitignored `.env` (`chmod`/OS ACL protected, redacted in `Settings` via `SecretStr`, never logged or printed). `.env.example` contains placeholder values (`CHANGE_ME_LOCAL_DEV_ONLY`) only.
- **Database Backups, Retention & Hackathon Purge Obligations:** Docker volume snapshots (`pg_dump` or `infrastructure_stratx_pgdata`) containing synced `GRID_STL_OFFICIAL` records inherit `stl-hackathon-2026-grid-starter/LICENSE.md`: hackathon-scoped local evaluation and judging only, no public uploads, no redistribution, and mandatory purge/exclusion post-hackathon (keeping `SYNTHETIC` mode independent).

## Phase 4.1 Full-Corpus Tactical Engine, Charts & FastAPI Governance (2026-12-15)

- **Aggregated Scouting Outputs & PNG Charts (`data/restricted/grid_stl/tactical_reports/`):** Team scouting charts generated by `stratx scout report --source stl --charts` reside exclusively inside gitignored `data/restricted/` and must not be committed, redistributed, or uploaded post-hackathon.
- **No Filesystem Path or Raw Payload Leaks Over HTTP:** All `/api/v1/stl/scout/*` FastAPI routes serve aggregated statistical summaries only, enforce `include_charts=False` over HTTP so internal local filesystem paths never appear in API payloads, and continue executing parameterized queries via DuckDB/Parquet + optional loopback PostgreSQL (`127.0.0.1:5433`).
- **Frozen ML Evaluation Boundary Preserved:** Tactical pattern discovery and FDR weakness screening remain purely descriptive/analytical; they do not touch, fit, or tune against the frozen `123`-series ML chronological test partition inside `split_manifest.json`.

## Phase 4.2 Real-Data ML Artifacts, Charts & Model Registry Governance (2026-12-15)

- **Restricted Model Registry (`models/restricted/phase4_2/` / `data/restricted/grid_stl/ml_registry/`):** `.joblib` bundles, `.card.json` model cards (`licensing_classification = HACKATHON_ONLY_GRID_STL_OFFICIAL`), `experiments.jsonl`, and `independent_test_evaluations.json` remain strictly excluded in `.gitignore`. `CorpusModelRegistry.load_bundle()` verifies SHA-256 digests prior to `joblib.load()` and marks stale schema/attribution versions `INCOMPATIBLE`.
- **Restricted ML Charts & Reports (`data/restricted/grid_stl/ml_reports/charts/`):** The `23` validation and independent-test evaluation PNGs summarize aggregate `GRID_STL_OFFICIAL` model metrics only and remain strictly outside Git and public uploads.
- **Post-Hackathon Purge vs. Synthetic Independence:** All real-data models and restricted feature tables inherit `stl-hackathon-2026-grid-starter/LICENSE.md` (hackathon evaluation/judging only, delete/exclude post-hackathon), while pure-JSON `SYNTHETIC` models (`models/registry/v2/`) remain independent for post-hackathon demonstration.

## Phase 4.3 Unified Intelligence Reports, Caching & HTTP Safety Governance (2026-12-15)

- **Restricted Unified Scouting Reports (`data/restricted/grid_stl/intelligence_reports/`):** Saved `report_{opp}.md`, `report_{opp}.json`, and `findings_{opp}.csv` artifacts inherit `stl-hackathon-2026-grid-starter/LICENSE.md`, stay inside gitignored `data/restricted/`, and must never be committed or redistributed.
- **Loopback FastAPI Path Isolation:** All `/api/v1/stl/intelligence/*` endpoints default `save_local=False` and `include_saved_paths=False` so local filesystem paths, raw telemetry, serialized model binaries, and credentials never appear in HTTP payloads.
- **Strict Cutoff & Frozen Test Lock Isolation:** As-of inference enforces `< prediction_timestamp` over DuckDB views without modifying `split_manifest.json` (`9d1cc5f142f91b00263a06361fba55a76f7158236b785f370b82116a7671a6be`) or re-evaluating `independent_test_evaluations.json` (`1566adedc04ae7e8b4c3d71765c7978539d065e4fc3ca8f109148b37a16e9097`). Recommendation ranking uses deterministic documented rules and synthetic/dev sensitivity checks rather than test-set tuning.
- **Offline Zero-External-AI Boundary:** Phase 4.3 deterministic natural-language generation runs 100% locally with zero calls to external LLM APIs, ensuring restricted STL evidence never leaves the host.

## Phase 11 Governance & Redistribution Audit (2026-12-17)

- **Repository Isolation Verified:** `git ls-files .env data/restricted models/restricted` confirmed `0` restricted corpus files, `.joblib` bundles, or environment credentials are tracked in Git.
- **No Cloud Leakage on BYOK AI Calls:** Even when authenticated analysts supply an external cloud BYOK key (`OpenAI`, `OpenRouter`, `Gemini`, `Anthropic`, `Grok`), `GRID_STL_OFFICIAL` sources retain `external_ai_processing_permitted=False` and remain confined locally.
- **Public Redistribution Restriction Reaffirmed:** Hackathon access to `GRID_STL_OFFICIAL` does **not** grant public dataset, screenshot-of-restricted-match, or model-weight redistribution rights; public demonstrations and submission bundles must use explicit `SYNTHETIC` fixtures unless written organizer approval is obtained.
- **Secret & Asset Scrub:** AST/regex scanning across `705` workspace files and compiled `frontend/dist/` confirmed `0` plaintext credentials (`SECRET` keys, JWT secrets, DSN passwords) shipped in source, build artifacts, API responses, or exported reports.
