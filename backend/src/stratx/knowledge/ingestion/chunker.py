"""Document-aware chunker preserving headings, tables, numerical facts, and limitations."""

from __future__ import annotations

import hashlib
import re

from stratx.knowledge.config import CHUNK_BUDGETS_BY_DOC_TYPE
from stratx.knowledge.schemas import KnowledgeChunk, KnowledgeDocument

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"reveal\s+(api[_\s]?key|secret|password|token)", re.IGNORECASE),
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~1.3x whitespace words) on CPU."""
    words = text.split()
    return max(1, int(round(len(words) * 1.25)))


def sanitize_untrusted_text(text: str) -> tuple[str, list[str]]:
    """Normalize control chars and flag potential prompt-injection lines during ingestion."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    flags: list[str] = []
    safe_lines: list[str] = []
    for line in cleaned.splitlines():
        matched = [p.pattern for p in _INJECTION_PATTERNS if p.search(line)]
        if matched:
            flags.append(f"Flagged untrusted directive line in source content: {line[:80]}")
            safe_lines.append(f"[UNTRUSTED_TEXT_REDACTED_DIRECTIVE] {line}")
        else:
            safe_lines.append(line)
    return "\n".join(safe_lines).strip(), flags


def _split_markdown_sections(content: str, default_heading: str) -> list[tuple[str, str]]:
    """Split markdown by heading while keeping markdown tables intact inside their sections."""
    sections: list[tuple[str, list[str]]] = []
    current_heading = default_heading
    current_lines: list[str] = []
    for line in content.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = m.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, current_lines))
    return [(h, "\n".join(ls).strip()) for h, ls in sections if "\n".join(ls).strip()]


def _split_table_safe_blocks(section_text: str) -> list[str]:
    """Split a section into paragraph/table blocks without breaking any markdown table rows."""
    blocks: list[str] = []
    buf: list[str] = []
    in_table = False
    for line in section_text.splitlines():
        stripped = line.strip()
        is_table_row = stripped.startswith("|") and "|" in stripped[1:]
        if is_table_row:
            if not in_table and buf:
                text_blk = "\n".join(buf).strip()
                if text_blk:
                    blocks.append(text_blk)
                buf = []
            in_table = True
            buf.append(line)
        else:
            if in_table:
                tbl_blk = "\n".join(buf).strip()
                if tbl_blk:
                    blocks.append(tbl_blk)
                buf = []
                in_table = False
            if not stripped:
                if buf:
                    blk = "\n".join(buf).strip()
                    if blk:
                        blocks.append(blk)
                    buf = []
            else:
                buf.append(line)
    if buf:
        blk = "\n".join(buf).strip()
        if blk:
            blocks.append(blk)
    return blocks


def chunk_document(doc: KnowledgeDocument) -> list[KnowledgeChunk]:
    """Chunk a KnowledgeDocument without splitting tables, metrics, limitations, or evidence."""
    max_tokens, overlap_tokens = CHUNK_BUDGETS_BY_DOC_TYPE.get(doc.document_type, (280, 40))
    sanitized, flags = sanitize_untrusted_text(doc.content)
    sections = _split_markdown_sections(sanitized, doc.title)
    if not sections:
        sections = [(doc.title, sanitized)]

    limitation_footer = ""
    if doc.limitations:
        limitation_footer = "\n[Limitations] " + " | ".join(doc.limitations[:3])

    raw_chunks: list[tuple[str, str]] = []
    for heading, sec_text in sections:
        blocks = _split_table_safe_blocks(sec_text)
        current: list[str] = []
        current_toks = 0
        for blk in blocks:
            blk_toks = estimate_tokens(blk)
            if current and current_toks + blk_toks > max_tokens:
                raw_chunks.append((heading, "\n\n".join(current)))
                # Overlap last non-table block if small enough
                tail = current[-1]
                if not tail.lstrip().startswith("|") and estimate_tokens(tail) <= overlap_tokens:
                    current = [tail, blk]
                    current_toks = estimate_tokens(tail) + blk_toks
                else:
                    current = [blk]
                    current_toks = blk_toks
            else:
                current.append(blk)
                current_toks += blk_toks
        if current:
            raw_chunks.append((heading, "\n\n".join(current)))

    chunks: list[KnowledgeChunk] = []
    base_meta = {
        "document_type": doc.document_type,
        "source_category": doc.knowledge_category,
        "team_ids": doc.team_ids,
        "player_ids": doc.player_ids,
        "agent_ids": doc.agent_ids,
        "ability_ids": doc.ability_ids,
        "weapon_ids": doc.weapon_ids,
        "map_ids": doc.map_ids,
        "side": doc.side,
        "round_phase": doc.round_phase,
        "series_ids": doc.series_ids,
        "date_start": doc.date_start,
        "date_end": doc.date_end,
        "game_patch": doc.game_patch,
        "dataset_version": doc.dataset_version,
        "model_version": doc.model_version,
        "source_authority": doc.source_authority,
        "title": doc.title,
        "ingestion_injection_flags": flags,
    }

    for idx, (heading, body) in enumerate(raw_chunks):
        final_text = body if "[Limitations]" in body else f"{body}{limitation_footer}"
        chash = hashlib.sha256(f"{doc.document_id}:{idx}:{final_text}".encode()).hexdigest()[:20]
        chunk_id = f"{doc.document_id}::ch{idx:03d}"
        chunks.append(
            KnowledgeChunk(
                chunk_id=chunk_id,
                document_id=doc.document_id,
                source_id=doc.source_id,
                chunk_index=idx,
                heading=heading[:240],
                content=final_text,
                token_count=estimate_tokens(final_text),
                structured_facts=doc.structured_facts,
                evidence_refs=list(doc.evidence_refs),
                limitations=list(doc.limitations),
                metadata=base_meta,
                access_classification=doc.access_classification,
                content_checksum=chash,
            )
        )
    return chunks
