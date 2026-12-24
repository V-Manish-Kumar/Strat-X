"""Development-only local Asset Manager for STRAT-X team logos.

Uses Python standard library only (zero new dependencies).
Supports:
  1. CLI ingestion:
     python scripts/asset_manager.py --add --team-id 94 --team-name Fnatic \\
       --file path/to/logo.png --source-url https://... --attribution "..." --license "..."
  2. Local dev web UI:
     python scripts/asset_manager.py --serve --port 8787
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import subprocess
import sys
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
APPROVED_PATH = ROOT / "frontend" / "src" / "media" / "approved.local.json"
ENTITY_MEDIA_DIR = ROOT / "frontend" / "public" / "entity-media"
COVERAGE_JSON_PATH = ROOT / "docs" / "reports" / "team_logo_coverage.json"
DISCOVERY_SCRIPT = ROOT / "scripts" / "team_logo_discovery.py"
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MiB

ALLOWED_EXTS = {".png", ".webp", ".jpg"}


def detect_image_ext(data: bytes) -> str | None:
    """Validate magic bytes for PNG, WebP, or JPEG (rejects SVGs and arbitrary payloads)."""
    if len(data) < 12:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    return None


def load_approved() -> list[dict[str, Any]]:
    if not APPROVED_PATH.exists():
        return []
    with APPROVED_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


def save_approved(entries: list[dict[str, Any]]) -> None:
    APPROVED_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = APPROVED_PATH.with_suffix(".json.tmp")
    ordered = sorted(entries, key=lambda e: int(e["id"]) if str(e.get("id", "")).isdigit() else 0)
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(ordered, fh, indent=2, ensure_ascii=False)
    tmp.replace(APPROVED_PATH)


def regenerate_coverage() -> None:
    if DISCOVERY_SCRIPT.exists():
        subprocess.run([sys.executable, str(DISCOVERY_SCRIPT)], check=True)


def add_team_logo(
    *,
    team_id: str,
    team_name: str,
    data: bytes,
    source_url: str,
    attribution: str,
    license_name: str,
    usage: str = "licensed",
) -> dict[str, Any]:
    """Validate, hash, deduplicate, save, and register an approved local team logo."""
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image size must be between 1 byte and {MAX_IMAGE_BYTES} bytes.")
    ext = detect_image_ext(data)
    if ext not in ALLOWED_EXTS:
        raise ValueError("Unsupported image format. Only PNG, WebP, and JPEG are allowed.")
    if not team_id.strip() or not team_name.strip():
        raise ValueError("Both team_id and team_name are required.")
    parsed = urlparse(source_url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("source_url must be a valid https:// URL.")
    if not attribution.strip() or not license_name.strip():
        raise ValueError("attribution and license are required.")

    sha = hashlib.sha256(data).hexdigest()
    ENTITY_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{sha}{ext}"
    dst = ENTITY_MEDIA_DIR / filename
    deduplicated = dst.exists()
    if not deduplicated:
        dst.write_bytes(data)

    record = {
        "entityType": "team",
        "id": team_id.strip(),
        "entityName": team_name.strip(),
        "source": "GRID_STL_OFFICIAL",
        "url": f"/entity-media/{filename}",
        "sourceUrl": source_url.strip(),
        "attribution": attribution.strip(),
        "license": license_name.strip(),
        "usage": usage,
        "verification": "verified",
        "lastVerified": datetime.now(UTC).isoformat(),
    }

    entries = [
        e
        for e in load_approved()
        if not (e.get("entityType") == "team" and str(e.get("id")) == record["id"])
    ]
    entries.append(record)
    save_approved(entries)
    regenerate_coverage()
    return {"record": record, "deduplicated": deduplicated, "sha256": sha}


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>STRAT-X Local Asset Manager</title>
<style>
  :root{color-scheme:dark;--bg:#0b0f16;--panel:#131a26;--line:#253145;--txt:#eef2f7;--muted:#8fa0ba;--red:#fe4655;--cyan:#29d3f5;--ok:#34d399;}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;padding:24px}
  header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;margin-bottom:20px}
  h1{margin:0;font-size:20px;letter-spacing:.03em}
  .stats{display:flex;gap:10px;flex-wrap:wrap}
  .pill{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:6px 12px;font-size:12px;color:var(--muted)}
  .pill b{color:var(--txt)}
  .controls{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:16px}
  input,select,button{background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:8px 12px;font:inherit}
  button{cursor:pointer}
  button.primary{background:var(--red);border-color:var(--red);color:#fff;font-weight:600}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:8px}
  .row{display:flex;align-items:center;gap:12px}
  .logo{width:44px;height:44px;border-radius:10px;background:#0f141e;border:1px solid var(--line);display:flex;align-items:center;justify-content:center;overflow:hidden;flex:none;font-weight:700;color:var(--muted)}
  .logo img{width:100%;height:100%;object-fit:contain;padding:4px}
  .meta{min-width:0}
  .name{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .sub{font-size:12px;color:var(--muted)}
  .badge{display:inline-block;font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid var(--line)}
  .badge.VERIFIED{color:var(--ok);border-color:#1f5e48}
  .badge.MANUAL_REVIEW{color:#fbbf24;border-color:#6b4f12}
  .badge.UNMAPPED{color:var(--muted)}
  dialog{background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:14px;padding:20px;max-width:460px;width:92%}
  dialog::backdrop{background:rgba(0,0,0,.7)}
  label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted);margin-bottom:10px}
</style>
</head>
<body>
<header>
  <h1>STRAT-X Local Team Logo Manager <span style="color:var(--red);font-size:12px">DEV ONLY</span></h1>
  <div class="stats" id="stats"></div>
</header>
<div class="controls">
  <input id="q" placeholder="Search team name or ID..." style="min-width:240px"/>
  <select id="status">
    <option value="ALL">All statuses</option>
    <option value="VERIFIED">Integrated (VERIFIED)</option>
    <option value="MANUAL_REVIEW">Manual Review</option>
    <option value="UNMAPPED">Unmapped</option>
  </select>
  <select id="sort">
    <option value="series">Sort: Series count</option>
    <option value="name">Sort: Name</option>
  </select>
</div>
<div class="grid" id="grid"></div>
<dialog id="dlg">
  <h2 id="dlgTitle" style="margin:0 0 12px;font-size:16px"></h2>
  <form id="uploadForm">
    <input type="hidden" id="teamId"/><input type="hidden" id="teamName"/>
    <label>Approved PNG / WebP / JPEG file<input type="file" id="file" accept="image/png,image/webp,image/jpeg" required/></label>
    <label>Source URL (https://)<input type="url" id="sourceUrl" placeholder="https://..." required/></label>
    <label>Attribution<input type="text" id="attribution" placeholder="Organization press kit" required/></label>
    <label>License / Usage basis<input type="text" id="license" placeholder="Official press kit / Licensed" required/></label>
    <label style="flex-direction:row;align-items:center;gap:8px;margin:10px 0">
      <input type="checkbox" id="confirm" required/>I confirm identity match and usage permission
    </label>
    <div id="msg" style="font-size:12px;margin-bottom:10px;color:var(--cyan)"></div>
    <div style="display:flex;gap:8px;justify-content:flex-end">
      <button type="button" onclick="dlg.close()">Cancel</button>
      <button type="submit" class="primary">Save & Register</button>
    </div>
  </form>
</dialog>
<script>
let REPORT = null;
const el = id => document.getElementById(id);
async function load(){
  const r = await fetch('/api/report');
  REPORT = await r.json();
  el('stats').innerHTML = `
    <span class="pill">Total: <b>${REPORT.total_canonical_teams}</b></span>
    <span class="pill">Integrated: <b>${REPORT.rendered_teams} (${REPORT.coverage_pct}%)</b></span>
    <span class="pill">Unique files: <b>${REPORT.unique_active_logo_files}</b></span>
    <span class="pill">Manual review: <b>${REPORT.mapping_counts.MANUAL_REVIEW}</b></span>
    <span class="pill">Unmapped: <b>${REPORT.mapping_counts.UNMAPPED}</b></span>`;
  render();
}
function render(){
  const q = el('q').value.trim().toLowerCase();
  const st = el('status').value;
  const sort = el('sort').value;
  let list = REPORT.teams.filter(t => (st==='ALL'||t.mapping_status===st) && (!q||t.name.toLowerCase().includes(q)||t.team_id.includes(q)));
  list.sort((a,b)=> sort==='name' ? a.name.localeCompare(b.name) : (b.series_count - a.series_count));
  el('grid').innerHTML = list.map(t => {
    const ini = t.name.replace(/[^A-Za-z0-9]/g,'').slice(0,2).toUpperCase() || 'TM';
    const media = t.asset_url ? `<img src="${t.asset_url}" alt=""/>` : ini;
    return `<div class="card">
      <div class="row">
        <div class="logo">${media}</div>
        <div class="meta">
          <div class="name">${t.name}</div>
          <div class="sub">ID ${t.team_id} · ${t.series_count} series</div>
        </div>
      </div>
      <div class="row" style="justify-content:space-between">
        <span class="badge ${t.mapping_status}">${t.mapping_status}</span>
        <button onclick="openUpload('${t.team_id}', ${JSON.stringify(t.name)})">${t.asset_url?'Replace':'Add logo'}</button>
      </div>
    </div>`;
  }).join('');
}
function openUpload(id, name){
  el('teamId').value = id; el('teamName').value = name;
  el('dlgTitle').textContent = `Upload logo for ${name} (${id})`;
  el('msg').textContent = ''; el('uploadForm').reset(); el('teamId').value=id; el('teamName').value=name;
  el('dlg').showModal();
}
el('uploadForm').onsubmit = async (e) => {
  e.preventDefault();
  const file = el('file').files[0]; if(!file) return;
  const b64 = await new Promise((res,rej)=>{const fr=new FileReader();fr.onload=()=>res(fr.result.split(',')[1]);fr.onerror=rej;fr.readAsDataURL(file);});
  const resp = await fetch('/api/upload', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
    team_id: el('teamId').value, team_name: el('teamName').value,
    source_url: el('sourceUrl').value, attribution: el('attribution').value,
    license: el('license').value, image_base64: b64
  })});
  const data = await resp.json();
  if(!resp.ok){ el('msg').style.color='var(--red)'; el('msg').textContent = data.error || 'Upload failed'; return; }
  el('dlg').close(); load();
};
el('q').oninput = render; el('status').onchange = render; el('sort').onchange = render;
load();
</script>
</body>
</html>
"""


class AssetManagerHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/api/report":
            if not COVERAGE_JSON_PATH.exists():
                regenerate_coverage()
            raw = COVERAGE_JSON_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path.startswith("/entity-media/"):
            name = Path(path).name
            target = (ENTITY_MEDIA_DIR / name).resolve()
            if target.parent == ENTITY_MEDIA_DIR.resolve() and target.is_file():
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                raw = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/upload":
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > (MAX_IMAGE_BYTES * 2):
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Invalid payload size."})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            data = base64.b64decode(body["image_base64"], validate=True)
            result = add_team_logo(
                team_id=str(body.get("team_id", "")),
                team_name=str(body.get("team_name", "")),
                data=data,
                source_url=str(body.get("source_url", "")),
                attribution=str(body.get("attribution", "")),
                license_name=str(body.get("license", "")),
            )
            self._send_json(HTTPStatus.OK, result)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="STRAT-X local dev Asset Manager")
    parser.add_argument("--serve", action="store_true", help="Start local web UI on 127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--add", action="store_true", help="Add one approved logo via CLI")
    parser.add_argument("--team-id", default="")
    parser.add_argument("--team-name", default="")
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--source-url", default="")
    parser.add_argument("--attribution", default="")
    parser.add_argument("--license", dest="license_name", default="")
    args = parser.parse_args()

    if args.add:
        if not args.file or not args.file.exists():
            raise SystemExit("--file must point to an existing image file.")
        res = add_team_logo(
            team_id=args.team_id,
            team_name=args.team_name,
            data=args.file.read_bytes(),
            source_url=args.source_url,
            attribution=args.attribution,
            license_name=args.license_name,
        )
        print(json.dumps(res, indent=2))
        return

    if args.serve:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), AssetManagerHandler)
        print(f"STRAT-X Asset Manager running at http://127.0.0.1:{args.port} (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return

    parser.print_help()


if __name__ == "__main__":
    main()
