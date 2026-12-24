# STRAT-X Production Deployment Guide

> [!CAUTION]
> **Selected Production Data Policy (Option 2 — Written Authorization / Independently Licensed Data):** The `GRID_STL_OFFICIAL` starter dataset (`stl-hackathon-2026-grid-starter`) has a hackathon-period-only license prohibiting post-hackathon use, commercial use, and redistribution (including derived ML models). Deploy **application code only** to GitHub, Render, Vercel, and Aiven. Do **not** upload or enable `GRID_STL_OFFICIAL` data or derived models in production unless new written permission is obtained from Cloud9/GRID, or an independently licensed data source is connected.

## Architecture Overview

| Layer | Service | Entry Point / Artifact |
| --- | --- | --- |
| Frontend | Vercel | `frontend/` (`npm run build` -> `dist/`, `frontend/vercel.json`) |
| Backend API | Render | Root `Dockerfile` (`uvicorn stratx.main:app`, `render.yaml`) |
| Database | Aiven PostgreSQL 16 (`pgvector`) | `STRATX_DATABASE_URL` (`postgresql+psycopg://...?sslmode=require`) |
| Object Storage (optional) | Cloudflare R2 | Private bucket only, if separately authorized data/artifacts are stored |

## 1. Aiven PostgreSQL Setup

1. Create an **Aiven for PostgreSQL 16** service.
2. Enable the `vector` (`pgvector`) extension in the target database:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
3. Copy the connection URI and convert the scheme to SQLAlchemy + `psycopg`:
   ```text
   postgresql+psycopg://<USER>:<PASSWORD>@<HOST>:<PORT>/<DB>?sslmode=require
   ```
4. Run Alembic migrations safely before cutting over traffic (never drop/overwrite existing data):
   ```powershell
   stratx db migrate --dry-run --json
   stratx db migrate --json
   ```
5. Enable automated daily backups and point-in-time recovery in Aiven.

## 2. Render Backend Setup

1. Connect the GitHub repository to Render and use `render.yaml`.
2. Set the required secret environment variables in Render Dashboard (`sync: false`):
   - `STRATX_DATABASE_URL`: Aiven PostgreSQL URI with `sslmode=require`.
   - `STRATX_API_ALLOWED_ORIGINS`: Exact Vercel origin(s), e.g. `https://your-app.vercel.app` (never `*`).
   - `STRATX_AUTH_SECRET_KEY`: Auto-generated >= 32-char random secret (do not use placeholders).
   - `STRATX_GRID_API_KEY`: Leave blank unless authorized by GRID.
3. Verify health endpoints:
   - Liveness: `GET /health/live` -> `200 OK`
   - Readiness: `GET /health/ready` -> `200 OK`

## 3. Vercel Frontend Setup

1. Import the GitHub repository into Vercel with **Root Directory** set to `frontend`.
2. Vercel automatically detects `frontend/vercel.json` (`npm ci`, `npm run build`, output `dist`).
3. Configure environment variable in Vercel:
   - `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`
4. Redeploy after setting `VITE_API_BASE_URL` so Vite embeds it at build time.

## 4. Environment Variable Checklist

| Variable | Service | Required | Notes |
| --- | --- | --- | --- |
| `STRATX_ENVIRONMENT` | Render | Yes | Must be `production` |
| `STRATX_DEBUG` | Render | Yes | Must be `false` |
| `STRATX_AUTH_DEMO_MODE` | Render | Yes | Must be `false` |
| `STRATX_API_ENABLE_LEGACY_LOOPBACK_ROUTES` | Render | Yes | Must be `false` |
| `STRATX_AUTH_SECRET_KEY` | Render | Yes | >= 32 random chars |
| `STRATX_DATABASE_URL` | Render | Yes | `postgresql+psycopg://...?sslmode=require` |
| `STRATX_API_ALLOWED_ORIGINS` | Render | Yes | Exact HTTPS Vercel origin(s), no `*` |
| `STRATX_AUTH_COOKIE_SECURE` | Render | Yes | `true` |
| `STRATX_AUTH_COOKIE_SAMESITE` | Render | Yes | `none` (for cross-origin Vercel -> Render cookies) |
| `STRATX_VLR_API_ENABLED` | Render | No | `false` by default |
| `STRATX_VLR_ASSETS_ENABLED` | Render | No | `false` by default |
| `VITE_API_BASE_URL` | Vercel | Yes | HTTPS URL of Render API |

## 5. Rollback Instructions

- **Render:** Roll back to the previous deploy in Render Dashboard -> *Events / Deploys* -> *Rollback*.
- **Vercel:** Promote the previous production deployment in Vercel Dashboard -> *Deployments* -> *Promote to Production*.
- **Database:** Restore from Aiven backup/PITR if needed; run Alembic `downgrade` only after taking a verified snapshot.

## 6. Post-Deployment Verification Checklist

- [ ] `GET https://<api>/health/live` returns `200`
- [ ] `GET https://<api>/health/ready` returns `200`
- [ ] CORS preflight from `https://<frontend>` succeeds with credentials and rejects unknown origins
- [ ] Sign-in, cookie refresh, CSRF protection, and logout work end-to-end
- [ ] `GET /docs` is disabled (`STRATX_API_DOCS_ENABLED=false`)
- [ ] No secrets, `.env`, or restricted datasets appear in Git history or Docker image layers
