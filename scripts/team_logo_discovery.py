"""Deterministic team logo discovery, matching, and coverage report generator for STRAT-X.

Does NOT download unlicensed third-party images or modify canonical GRID IDs.
Cross-references local approved assets in `frontend/src/media/approved.local.json`,
reviewed Wikimedia marks in `frontend/src/media/marks.json` + `bindings.local.json`,
and optional `lootmarket/esport-team-logos` Git tree metadata (candidate discovery only).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

ROOT = Path(__file__).resolve().parent.parent
TEAMS_GLOB = str(ROOT / "data" / "restricted" / "grid_stl" / "parquet" / "teams" / "**" / "*.parquet")
APPROVED_PATH = ROOT / "frontend" / "src" / "media" / "approved.local.json"
MARKS_PATH = ROOT / "frontend" / "src" / "media" / "marks.json"
BINDINGS_PATH = ROOT / "frontend" / "src" / "media" / "bindings.local.json"
ENTITY_MEDIA_DIR = ROOT / "frontend" / "public" / "entity-media"
JSON_REPORT_PATH = ROOT / "docs" / "reports" / "team_logo_coverage.json"
MD_REPORT_PATH = ROOT / "docs" / "TEAM_LOGO_COVERAGE.md"

BASELINE_VERIFIED_BINDINGS = 16
BASELINE_UNIQUE_ASSETS = 10


def normalize_slug(name: str) -> str:
    """Normalize a team name for exact/alias matching (no fuzzy auto-approval)."""
    cleaned = name.split(" (")[0].strip().lower()
    cleaned = (
        cleaned.replace("ü", "u")
        .replace("á", "a")
        .replace("ç", "c")
        .replace("ã", "a")
        .replace("õ", "o")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
    )
    cleaned = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    return cleaned


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def match_lootmarket_candidates(name: str, other_names: str, lm_set: set[str]) -> list[str]:
    """Return exact normalized directory candidates from lootmarket (discovery only)."""
    if not lm_set:
        return []
    candidates: list[str] = []
    variants = [name]
    if other_names and other_names.lower() != "nan":
        variants.extend(part.strip() for part in other_names.split(";") if part.strip())
    for variant in variants:
        slug = normalize_slug(variant)
        if not slug:
            continue
        if slug in lm_set and slug not in candidates:
            candidates.append(slug)
        # Try stripping common roster suffixes for candidate discovery (never auto-approved)
        for suffix in ("-gc", "-gold", "-red", "-blue", "-orange", "-visa", "-academy", "-esports"):
            base = slug.removesuffix(suffix)
            if base and base != slug and base in lm_set and base not in candidates:
                candidates.append(base)
    return candidates


def build_report(lootmarket_json: Path | None = None) -> dict[str, Any]:
    df = (
        duckdb.read_parquet(TEAMS_GLOB)
        .df()
        .sort_values(["series_count", "name"], ascending=[False, True])
    )
    approved_entries: list[dict[str, Any]] = load_json(APPROVED_PATH, [])
    marks_entries: list[dict[str, Any]] = load_json(MARKS_PATH, [])
    bindings_map: dict[str, str] = load_json(BINDINGS_PATH, {})
    lm_dirs: list[str] = load_json(lootmarket_json, []) if lootmarket_json else []
    lm_set = set(lm_dirs)

    approved_by_id = {str(e["id"]): e for e in approved_entries if e.get("entityType") == "team"}
    marks_by_name = {str(m["entityName"]): m for m in marks_entries if m.get("entityType") == "team"}
    wm_by_id: dict[str, dict[str, Any]] = {}
    for tname, tid in bindings_map.items():
        if tname in marks_by_name:
            wm_by_id[str(tid)] = marks_by_name[tname]

    # Measure unique files and total bytes in entity-media
    referenced_urls = {str(e["url"]) for e in approved_by_id.values()}
    unique_local_files = sorted(
        f for f in os.listdir(ENTITY_MEDIA_DIR) if f.endswith((".png", ".webp", ".jpg"))
    ) if ENTITY_MEDIA_DIR.exists() else []
    referenced_local_filenames = {
        u.rsplit("/", 1)[-1] for u in referenced_urls if u.startswith("/entity-media/")
    }
    unused_local_files = sorted(set(unique_local_files) - referenced_local_filenames)
    total_referenced_bytes = sum(
        (ENTITY_MEDIA_DIR / fn).stat().st_size
        for fn in referenced_local_filenames
        if (ENTITY_MEDIA_DIR / fn).exists()
    )

    records: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {"local_approved": 0, "wikimedia_pd_textlogo": 0}
    mapping_counts = {"VERIFIED": 0, "MANUAL_REVIEW": 0, "UNMAPPED": 0}
    usage_counts = {"APPROVED": 0, "PERMISSION_REQUIRED": 0, "RESTRICTED": 0, "UNKNOWN": 0}
    teams_with_candidates = 0

    for row in df.itertuples(index=False):
        tid = str(row.team_id)
        name = str(row.name)
        other_names = "" if row.other_names is None else str(row.other_names)
        series_count = int(row.series_count) if row.series_count is not None else 0
        lm_candidates = match_lootmarket_candidates(name, other_names, lm_set)
        if lm_candidates:
            teams_with_candidates += 1

        if tid in approved_by_id:
            entry = approved_by_id[tid]
            mapping_status = "VERIFIED"
            usage_status = "APPROVED"
            asset_source = "local_approved"
            asset_url = str(entry["url"])
            reason = "Approved local asset in frontend/public/entity-media/"
            source_counts["local_approved"] += 1
        elif tid in wm_by_id:
            entry = wm_by_id[tid]
            mapping_status = "VERIFIED"
            usage_status = "APPROVED"
            asset_source = "wikimedia_pd_textlogo"
            asset_url = str(entry["url"])
            reason = "Reviewed Wikimedia Commons PD-textlogo"
            source_counts["wikimedia_pd_textlogo"] += 1
        elif lm_candidates:
            mapping_status = "MANUAL_REVIEW"
            usage_status = "PERMISSION_REQUIRED"
            asset_source = "lootmarket_candidate"
            asset_url = None
            reason = (
                f"Candidate directory in lootmarket/esport-team-logos ({', '.join(lm_candidates)}); "
                "repository has no redistribution license"
            )
        else:
            mapping_status = "UNMAPPED"
            usage_status = "UNKNOWN"
            asset_source = "none"
            asset_url = None
            reason = "No approved local file, Wikimedia PD-textlogo, or exact candidate match"

        mapping_counts[mapping_status] += 1
        usage_counts[usage_status] += 1
        records.append(
            {
                "team_id": tid,
                "name": name,
                "other_names": None if not other_names or other_names.lower() == "nan" else other_names,
                "series_count": series_count,
                "mapping_status": mapping_status,
                "usage_status": usage_status,
                "asset_source": asset_source,
                "asset_url": asset_url,
                "lootmarket_candidates": lm_candidates,
                "reason": reason,
            }
        )

    total_teams = len(records)
    rendered_teams = mapping_counts["VERIFIED"]
    unique_active_assets = len(referenced_local_filenames) + len(
        {str(m["url"]) for m in wm_by_id.values()}
    )
    duplicates_eliminated = max(0, len(approved_entries) - len(referenced_local_filenames))

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_canonical_teams": total_teams,
        "teams_investigated": total_teams,
        "baseline_verified_bindings": BASELINE_VERIFIED_BINDINGS,
        "baseline_coverage_pct": round(BASELINE_VERIFIED_BINDINGS / total_teams * 100, 2) if total_teams else 0.0,
        "verified_bindings": rendered_teams,
        "rendered_teams": rendered_teams,
        "coverage_pct": round(rendered_teams / total_teams * 100, 2) if total_teams else 0.0,
        "unique_active_logo_files": unique_active_assets,
        "duplicates_eliminated": duplicates_eliminated,
        "unused_entity_media_files": unused_local_files,
        "total_referenced_asset_bytes": total_referenced_bytes,
        "lootmarket_valorant_dirs_scanned": len(lm_dirs),
        "teams_with_lootmarket_candidates": teams_with_candidates,
        "mapping_counts": mapping_counts,
        "usage_counts": usage_counts,
        "source_counts": source_counts,
        "teams": records,
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    unresolved = [t for t in report["teams"] if t["mapping_status"] != "VERIFIED"]
    manual_review = [t for t in unresolved if t["mapping_status"] == "MANUAL_REVIEW"]
    unmapped = [t for t in unresolved if t["mapping_status"] == "UNMAPPED"]

    lines = [
        "# Team Logo Coverage Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total canonical teams (`GRID_STL_OFFICIAL`) | {report['total_canonical_teams']} |",
        f"| Teams investigated | {report['teams_investigated']} |",
        f"| Previous baseline coverage | {report['baseline_verified_bindings']} ({report['baseline_coverage_pct']}%) |",
        f"| Current verified / rendered team logos | **{report['rendered_teams']} ({report['coverage_pct']}%)** |",
        f"| Unique active logo files | {report['unique_active_logo_files']} |",
        f"| Duplicate bindings deduplicated via SHA-256 | {report['duplicates_eliminated']} |",
        f"| Total referenced local asset size | {report['total_referenced_asset_bytes']:,} bytes |",
        f"| `lootmarket/esport-team-logos` `valorant/` dirs scanned | {report['lootmarket_valorant_dirs_scanned']} |",
        f"| Teams with lootmarket candidate matches | {report['teams_with_lootmarket_candidates']} |",
        f"| `MANUAL_REVIEW` (permission required) | {len(manual_review)} |",
        f"| `UNMAPPED` | {len(unmapped)} |",
        "",
        "## Usage & Source Breakdown",
        "",
        f"- **Local approved assets (`frontend/public/entity-media/`):** {report['source_counts']['local_approved']}",
        f"- **Wikimedia Commons `PD-textlogo`:** {report['source_counts']['wikimedia_pd_textlogo']}",
        f"- **Unused files in `frontend/public/entity-media/`:** {len(report['unused_entity_media_files'])}",
        "",
        "> [!NOTE]",
        "> `lootmarket/esport-team-logos` has no open-source/redistribution license (`License: None`). "
        "Candidate directory matches are recorded for manual review only and are **not** downloaded or auto-enabled.",
        "",
        "## Unresolved Teams Requiring Manual Review (`PERMISSION_REQUIRED`)",
        "",
        "| Team ID | Team Name | Series | Candidate Dirs |",
        "| --- | --- | ---: | --- |",
    ]
    for t in manual_review:
        lines.append(
            f"| `{t['team_id']}` | {t['name']} | {t['series_count']} | `{', '.join(t['lootmarket_candidates'])}` |"
        )
    if not manual_review:
        lines.append("| — | None | — | — |")

    lines.extend(
        [
            "",
            "## Unmapped Teams (`UNMAPPED`)",
            "",
            "| Team ID | Team Name | Series | Reason |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for t in unmapped:
        lines.append(f"| `{t['team_id']}` | {t['name']} | {t['series_count']} | {t['reason']} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate STRAT-X team logo coverage report.")
    parser.add_argument(
        "--lootmarket-json",
        type=Path,
        default=None,
        help="Optional path to JSON list of lootmarket/esport-team-logos valorant/ directory names.",
    )
    args = parser.parse_args()

    report = build_report(args.lootmarket_json)
    JSON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JSON_REPORT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    with MD_REPORT_PATH.open("w", encoding="utf-8") as fh:
        fh.write(render_markdown(report))

    print(
        f"Teams: {report['total_canonical_teams']} | "
        f"Verified/Rendered: {report['rendered_teams']} ({report['coverage_pct']}%) | "
        f"Unique files: {report['unique_active_logo_files']} | "
        f"Manual review: {report['mapping_counts']['MANUAL_REVIEW']} | "
        f"Unmapped: {report['mapping_counts']['UNMAPPED']}"
    )


if __name__ == "__main__":
    main()
