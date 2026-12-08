import re

SECTION_HEADINGS = {
    "professional summary",
    "summary",
    "profile",
    "work experience",
    "experience",
    "employment history",
    "research paper",
    "publications",
    "technical skills",
    "skills",
    "core competencies",
    "skill projects",
    "projects",
    "authored library",
    "authored library summary",
    "open source",
    "profiles",
    "certifications",
    "awards",
    "robotics client projects",
    "education",
}

DATE_LINE_RE = re.compile(
    r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{2,4}\s*[-–—]\s*(present|now|current|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)?[a-z]*\.?\s*\d{2,4})$",
    re.IGNORECASE,
)

STOP_WORDS = {
    "with", "and", "the", "for", "from", "that", "this", "are", "have", "has",
    "using", "into", "role", "work", "team", "experience", "years", "year",
    "strong", "good", "build", "built", "system", "systems", "will", "our",
    "you", "your", "ability", "skills", "looking", "join", "help", "across",
    "high", "must", "required", "preferred", "candidate", "candidates",
}


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def _is_date_line(line: str) -> bool:
    return bool(DATE_LINE_RE.match(line.strip()))


def _is_section_heading(line: str) -> bool:
    norm = re.sub(r"[:\-|•]+$", "", line.strip().lower()).strip()
    return norm in SECTION_HEADINGS


def _extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9+#.]{2,}", (text or "").lower())
    return {t for t in tokens if t not in STOP_WORDS}


def infer_candidate_name(cleaned_text: str, fallback_filename: str) -> str:
    for line in cleaned_text.splitlines()[:6]:
        s = line.strip()
        if not s or "@" in s or "http" in s.lower() or len(s) > 65:
            continue
        if _is_section_heading(s) or _is_date_line(s):
            continue
        if re.match(r"^[A-Za-z][A-Za-z .'-]{1,50}$", s) and len(s.split()) <= 5:
            return s
    stem = re.sub(r"[._-]+", " ", Path_stem(fallback_filename)).strip()
    return stem.title() if stem else fallback_filename


def Path_stem(name: str) -> str:
    dot = name.rfind(".")
    return name[:dot] if dot > 0 else name


def _make_block(index: int, title: str, lines: list[str], kind: str) -> dict:
    txt = "\n".join(lines)
    return {
        "index": index,
        "kind": kind,
        "title": title,
        "text": txt,
        "chars": len(txt),
        "lines": len(lines),
        "approx_tokens": approx_tokens(txt),
    }


def split_resume_into_blocks(full_clean_resume: str) -> list[dict]:
    lines = [line.strip() for line in full_clean_resume.splitlines() if line.strip()]
    if not lines:
        return []

    blocks: list[dict] = []
    current_title = "Header & Summary"
    current_kind = "summary"
    current_lines: list[str] = []

    def _flush():
        if current_lines:
            blocks.append(_make_block(len(blocks), current_title, current_lines, current_kind))

    i = 0
    while i < len(lines):
        line = lines[i]
        next_line = lines[i + 1] if i + 1 < len(lines) else ""

        if _is_section_heading(line):
            _flush()
            current_title = line
            current_kind = "section"
            current_lines = [line]
            i += 1
            continue

        if next_line and _is_date_line(next_line) and not _is_date_line(line):
            _flush()
            current_title = f"{line} ({next_line})"
            current_kind = "experience"
            current_lines = [f"[ROLE & COMPANY: {line} | DATES: {next_line}]"]
            i += 2
            continue

        if _is_date_line(line):
            _flush()
            current_title = line
            current_kind = "experience"
            current_lines = [f"[DATES: {line}]"]
            i += 1
            continue

        current_lines.append(line)
        i += 1

    _flush()
    return blocks


def _trim_block_to_relevant_lines(
    block_text: str, query_set: set[str], max_block_chars: int
) -> tuple[str, list[str]]:
    lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
    if not lines:
        return "", []

    matched_all = sorted(query_set & _extract_keywords(block_text))
    if len(block_text) <= max_block_chars:
        return block_text, matched_all

    header_lines = lines[:1]
    body_lines = lines[1:]

    scored_body: list[tuple[int, int, str]] = []
    for pos, ln in enumerate(body_lines):
        overlap_cnt = len(query_set & _extract_keywords(ln))
        scored_body.append((overlap_cnt, pos, ln))

    ranked_body = sorted(scored_body, key=lambda x: (-x[0], x[1]))

    chosen_body_indices: set[int] = set()
    used = len("\n".join(header_lines))

    for _, pos, ln in ranked_body:
        add_len = len(ln) + 1
        if used + add_len <= max_block_chars:
            chosen_body_indices.add(pos)
            used += add_len

    final_lines = header_lines + [body_lines[pos] for pos in sorted(chosen_body_indices)]
    return "\n".join(final_lines), matched_all


def select_relevant_resume_context(
    full_clean_resume: str,
    jd_text: str,
    role_title: str = "",
    max_chars: int = 3400,
) -> tuple[str, dict]:
    blocks = split_resume_into_blocks(full_clean_resume)
    total_chars = len(full_clean_resume)
    total_tokens = approx_tokens(full_clean_resume)

    if not blocks:
        return "", {
            "mode": "empty",
            "max_budget_chars": max_chars,
            "max_budget_approx_tokens": approx_tokens("x" * max_chars),
            "total_resume_chars": 0,
            "total_resume_approx_tokens": 0,
            "selected_chars": 0,
            "selected_approx_tokens": 0,
            "blocks_used": 0,
            "total_blocks": 0,
            "query_keywords": [],
            "selected_titles": [],
            "blocks_detail": [],
        }

    query_terms = sorted(_extract_keywords(f"{role_title} {jd_text}"))
    query_set = set(query_terms)

    if total_chars <= max_chars:
        focused_text = "\n\n".join(b["text"] for b in blocks)
        detail = []
        for b in blocks:
            overlap = sorted(query_set & _extract_keywords(b["text"]))
            score = (12 if b["index"] == 0 else 0) + max(0, 5 - b["index"]) + len(overlap) * 4
            detail.append({
                "index": b["index"],
                "title": b["title"],
                "score": score,
                "overlap_count": len(overlap),
                "matched_keywords": overlap,
                "chars": b["chars"],
                "approx_tokens": b["approx_tokens"],
                "selected": True,
                "reason": "full_resume_fits_budget",
            })
        return focused_text, {
            "mode": "full_fit",
            "max_budget_chars": max_chars,
            "max_budget_approx_tokens": approx_tokens("x" * max_chars),
            "total_resume_chars": total_chars,
            "total_resume_approx_tokens": total_tokens,
            "selected_chars": len(focused_text),
            "selected_approx_tokens": approx_tokens(focused_text),
            "blocks_used": len(blocks),
            "total_blocks": len(blocks),
            "query_keywords": query_terms,
            "selected_titles": [b["title"] for b in blocks],
            "blocks_detail": detail,
        }

    scored_rows: list[dict] = []
    prepared_texts: dict[int, str] = {}
    per_block_cap = max(600, max_chars // 3)

    for b in blocks:
        idx = b["index"]
        trimmed_txt, overlap = _trim_block_to_relevant_lines(
            b["text"], query_set, max_block_chars=per_block_cap
        )
        prepared_texts[idx] = trimmed_txt
        recency_bonus = max(0, 5 - idx)
        header_bonus = 12 if idx == 0 else 0
        exp_bonus = 3 if b["kind"] == "experience" and len(overlap) > 0 else 0
        score = header_bonus + recency_bonus + exp_bonus + (len(overlap) * 4)
        scored_rows.append({
            "index": idx,
            "title": b["title"],
            "score": score,
            "overlap_count": len(overlap),
            "matched_keywords": overlap,
            "original_chars": b["chars"],
            "chars": len(trimmed_txt),
            "approx_tokens": approx_tokens(trimmed_txt),
            "selected": False,
            "reason": "",
        })

    ranked = sorted(scored_rows, key=lambda r: (-r["score"], r["index"]))
    selected_indices: set[int] = {0}
    used_chars = len(prepared_texts[0])
    scored_rows[0]["selected"] = True
    scored_rows[0]["reason"] = "anchored_header_summary"

    for row in ranked:
        idx = row["index"]
        if idx in selected_indices:
            continue
        addition = len(prepared_texts[idx]) + 2
        if used_chars + addition <= max_chars:
            selected_indices.add(idx)
            used_chars += addition
            row["selected"] = True
            row["reason"] = "matched_and_within_budget"
        else:
            row["selected"] = False
            row["reason"] = "exceeded_remaining_char_budget"

    ordered_indices = sorted(selected_indices)
    focused_text = "\n\n".join(prepared_texts[i] for i in ordered_indices)

    return focused_text, {
        "mode": "jd_matched_blocks_and_bullets",
        "max_budget_chars": max_chars,
        "max_budget_approx_tokens": approx_tokens("x" * max_chars),
        "total_resume_chars": total_chars,
        "total_resume_approx_tokens": total_tokens,
        "selected_chars": len(focused_text),
        "selected_approx_tokens": approx_tokens(focused_text),
        "blocks_used": len(ordered_indices),
        "total_blocks": len(blocks),
        "query_keywords": query_terms,
        "selected_titles": [blocks[i]["title"] for i in ordered_indices],
        "blocks_detail": sorted(scored_rows, key=lambda r: r["index"]),
    }
