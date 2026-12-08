import json
import re
from context_selector import _extract_keywords, approx_tokens, split_resume_into_blocks

SKILL_TERMS = [
    "go", "golang", "python", "php", "javascript", "typescript", "rust", "java",
    "c#", "c++", "laravel", "fastapi", "nestjs", "nodejs", "react", "vue",
    "docker", "kubernetes", "kafka", "rabbitmq", "redis", "postgresql", "mysql",
    "graphql", "grpc", "sql", "aws", "gcp", "rag", "llm",
]


def compute_deterministic_match(full_clean_resume: str, jd_text: str, role_title: str = "") -> dict:
    jd_keywords = sorted(_extract_keywords(f"{role_title} {jd_text}"))
    resume_keywords = _extract_keywords(full_clean_resume)

    if not jd_keywords:
        return {
            "deterministic_score": 50.0,
            "matched_keywords": [],
            "missing_keywords": [],
            "jd_keyword_count": 0,
            "matched_count": 0,
        }

    matched = [kw for kw in jd_keywords if kw in resume_keywords]
    missing = [kw for kw in jd_keywords if kw not in resume_keywords][:12]
    ratio = len(matched) / max(1, len(jd_keywords))
    score = round(min(96.0, max(15.0, 25.0 + ratio * 75.0)), 1)

    return {
        "deterministic_score": score,
        "matched_keywords": matched[:18],
        "missing_keywords": missing,
        "jd_keyword_count": len(jd_keywords),
        "matched_count": len(matched),
    }


def build_rubric_messages(
    candidate_name: str,
    focused_resume: str,
    clean_jd: str,
    role_title: str = "",
) -> tuple[list[dict], dict]:
    role_str = role_title.strip() or "Target Role"
    system_prompt = (
        "You are an objective technical hiring evaluator scoring a candidate resume against a Job Description "
        "using a structured rubric. Rely ONLY on facts explicitly stated in CANDIDATE RESUME EXCERPT. "
        "Never invent employers, dates, metrics, or skills not shown in the resume. "
        "Output ONLY valid JSON with keys: "
        "criteria_scores (object with integer 0-100 for core_skills, experience_depth, domain_impact), "
        "overall_score (integer 0-100), "
        "strengths (list of up to 4 short grounded strings), "
        "gaps (list of up to 4 short strings), "
        "evidence (list of up to 3 short strings quoting exact role/company/fact from resume), "
        "interview_questions (list of 2-3 targeted screening questions), "
        "summary_reason (1-2 sentence explanation). /no_think"
    )

    user_prompt = (
        f"Target Role: {role_str}\n"
        f"Candidate: {candidate_name}\n\n"
        f"=== JOB DESCRIPTION ===\n{clean_jd}\n\n"
        f"=== CANDIDATE RESUME EXCERPT ===\n{focused_resume}\n"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    hisab = {
        "system_chars": len(system_prompt),
        "user_chars": len(user_prompt),
        "total_chars": len(system_prompt) + len(user_prompt),
        "approx_tokens": approx_tokens(system_prompt + user_prompt),
    }
    return messages, hisab


def parse_llm_rubric_json(raw_text: str, deterministic_score: float) -> dict:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()

    match = re.search(r"\{[\s\S]*\}", cleaned)
    candidate_obj = None
    if match:
        try:
            candidate_obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            candidate_obj = None

    if not isinstance(candidate_obj, dict):
        fallback_score = int(round(deterministic_score))
        return {
            "parsed_from_json": False,
            "criteria_scores": {
                "core_skills": fallback_score,
                "experience_depth": fallback_score,
                "domain_impact": max(10, fallback_score - 5),
            },
            "overall_score": fallback_score,
            "strengths": [],
            "gaps": ["Structured JSON parse fallback; review raw model output in logs."],
            "evidence": [],
            "interview_questions": [
                "Walk through your most relevant project matching this role's core requirements."
            ],
            "summary_reason": cleaned[:260] if cleaned else "Evaluated via deterministic fallback.",
        }

    crit = candidate_obj.get("criteria_scores") if isinstance(candidate_obj.get("criteria_scores"), dict) else {}

    def _clamp_0_100(val, default_val):
        try:
            num = float(val)
            return int(max(0, min(100, round(num))))
        except (TypeError, ValueError):
            return int(max(0, min(100, round(default_val))))

    base = _clamp_0_100(candidate_obj.get("overall_score"), deterministic_score)
    core_skills = _clamp_0_100(crit.get("core_skills"), base)
    exp_depth = _clamp_0_100(crit.get("experience_depth"), base)
    domain_impact = _clamp_0_100(crit.get("domain_impact"), base)

    overall = _clamp_0_100(
        candidate_obj.get("overall_score"),
        round(core_skills * 0.40 + exp_depth * 0.35 + domain_impact * 0.25),
    )

    def _str_list(key, limit=4):
        raw_list = candidate_obj.get(key)
        if not isinstance(raw_list, list):
            return []
        return [str(x).strip() for x in raw_list if str(x).strip()][:limit]

    return {
        "parsed_from_json": True,
        "criteria_scores": {
            "core_skills": core_skills,
            "experience_depth": exp_depth,
            "domain_impact": domain_impact,
        },
        "overall_score": overall,
        "strengths": _str_list("strengths", 4),
        "gaps": _str_list("gaps", 4),
        "evidence": _str_list("evidence", 3),
        "interview_questions": _str_list("interview_questions", 3),
        "summary_reason": str(candidate_obj.get("summary_reason") or "").strip(),
    }


def audit_candidate_grounding(rubric_data: dict, full_clean_resume: str) -> dict:
    blocks = split_resume_into_blocks(full_clean_resume)
    exp_blocks = {
        b["title"].lower(): b["text"].lower()
        for b in blocks
        if b["kind"] == "experience"
    }

    combined_claims = "\n".join(
        rubric_data.get("strengths", [])
        + rubric_data.get("evidence", [])
        + [rubric_data.get("summary_reason", "")]
    )

    suspicious_company_skills: list[str] = []
    for line in combined_claims.splitlines():
        low_line = line.lower()
        for title_low, block_low in exp_blocks.items():
            company_part = title_low.split("(")[0].split(",")[-1].strip()
            if len(company_part) >= 4 and company_part in low_line:
                for skill in SKILL_TERMS:
                    if re.search(rf"\b{re.escape(skill)}\b", low_line):
                        if not re.search(rf"\b{re.escape(skill)}\b", block_low):
                            suspicious_company_skills.append(f"{company_part} <- {skill}")

    return {
        "grounded_flag_count": len(suspicious_company_skills),
        "suspicious_company_skill_pairings": suspicious_company_skills[:10],
        "status": "clean" if not suspicious_company_skills else "review_flagged",
    }
