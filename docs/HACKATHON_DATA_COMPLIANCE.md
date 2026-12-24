# Hackathon Data Compliance & Governance

## License Summary (`stl-hackathon-2026-grid-starter/LICENSE.md`)

The Cloud9 × JetBrains Sky's The Limit 2026 GRID starter dataset is **proprietary** (© GRID eSports GmbH / Riot Games, Inc. for event feeds; © 2026 Cloud9 Esports, Inc. for supplements, indexes, `meta/`, and docs). It is **not** open source.

### Permitted Uses (During Hackathon Period Only)
- Clone locally outside the project repo and stream/analyze/transform data to build, test, demo, and judge the hackathon project.
- Share with registered teammates and present derived charts/statistics/demos (and minimal demonstration excerpts only) to judges and organizers.
- Use AI coding assistants/agents provided inputs are used only for the project and training/retention opt-outs are enabled where offered.

### Prohibited Uses
- **No redistribution:** Never commit `.zst`, `.jsonl`, `meta/*.csv`, `val/series.csv`, or reconstructable derived databases/Parquet/SQLite files to GitHub (public or private).
- **No commercial use** (including betting/wagering or paid services).
- **No post-hackathon use:** License terminates at the end of the Hackathon Period; local copies need not be deleted unless requested in writing, but must not be used after the event, including ML models trained on the data.

## Technical Safeguards Implemented in STRAT-X

1. **External Storage:** Official dataset sits outside the repo at `../stl-hackathon-2026-grid-starter` (`STL_DATA_DIR`).
2. **Git Exclusions (`.gitignore`):** Blocks `stl-hackathon-2026-grid-starter/`, `*.zst`, `*.jsonl`, `*.parquet`, `*.sqlite`, `*.sqlite3`, `*.duckdb`, `data/raw/`, `data/interim/`, `data/processed/`, `data/external/`, `data/restricted/`, `artifacts/restricted/`, `models/restricted/`, `models/registry/`, and `.env` (safely untracked via `git rm --cached -f -- .env`).
3. **Provenance Isolation:** Official records carry `SourceLabel.GRID_STL_OFFICIAL`, separate from `SYNTHETIC` (which remains runnable after the hackathon) and `GRID_VERIFIED` (which remains disabled until live API File Download rights are granted).
4. **Restricted Artifacts Separated:** Official ingested stores write to `data/processed/stl/`, Phase 2.2 DuckDB/Parquet/feature stores write exclusively to `data/restricted/grid_stl/`, and experimental models write to `models/restricted/registry/`.
5. **No Raw Feed Exposure in API:** FastAPI exposes aggregated intelligence, utility cast clusters, and Operator summaries only — never downloadable raw feeds.
