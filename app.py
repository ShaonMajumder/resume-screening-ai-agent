import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import time
import traceback
from clean import extract_clean_document
from context_selector import (
    approx_tokens,
    infer_candidate_name,
    select_relevant_resume_context,
    split_resume_into_blocks,
)
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
from rubric_scorer import (
    audit_candidate_grounding,
    build_rubric_messages,
    compute_deterministic_match,
    parse_llm_rubric_json,
)
from run_logger import BatchRunLogger

LLM_URL = os.getenv("LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3.5-2B-Q4_K_M.gguf")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.15"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "900"))
MAX_PROMPT_RESUME_CHARS = int(os.getenv("MAX_PROMPT_RESUME_CHARS", "3400"))
PREFETCH_WORKERS = int(os.getenv("PREFETCH_WORKERS", "3"))
DEFAULT_CUTOFF = float(os.getenv("DEFAULT_CUTOFF", "72.0"))

_resume_cap_env = os.getenv("MAX_RESUME_CHARS", "0").strip()
MAX_DEBUG_RESUME_CHARS: int | None = (
    int(_resume_cap_env) if _resume_cap_env.isdigit() and int(_resume_cap_env) > 0 else None
)

_jd_cap_env = os.getenv("MAX_PROMPT_JD_CHARS", "2400").strip()
MAX_PROMPT_JD_CHARS: int | None = (
    int(_jd_cap_env) if _jd_cap_env.isdigit() and int(_jd_cap_env) > 0 else None
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Resume Rank AI Agent — Non-Blocking Prefetch & LLM Slot Telemetry")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_prefetch_executor = ThreadPoolExecutor(max_workers=max(1, min(6, PREFETCH_WORKERS)))

_llm_runtime = {
    "slot_capacity": 1,
    "active_slot": "free",          # "free" | "engaged" | "offline" | "degraded"
    "llm_status": "unknown",        # "online" | "busy" | "offline" | "error" | "unknown"
    "llm_url": LLM_URL,
    "model": LLM_MODEL,
    "active_candidate_id": None,
    "active_candidate_name": None,
    "active_run_id": None,
    "slot_acquired_at": None,
    "last_probe_at": None,
    "last_latency_ms": None,
    "last_error": None,
    "server_slots_info": None,
}
_slot_lock = asyncio.Lock()


def _derive_base_llm_url(chat_url: str) -> str:
    idx = chat_url.find("/v1/")
    if idx != -1:
        return chat_url[:idx]
    return chat_url.rstrip("/")


async def probe_llm_server(force_quick: bool = True) -> dict:
    """
    Probes the configured LLM server across /health, /v1/models, and /slots.
    Any HTTP response < 500 (including 404 on optional /slots in some servers)
    proves the HTTP server itself is reachable; 2xx/3xx confirms endpoint support.
    """
    base_url = _derive_base_llm_url(LLM_URL)
    started = time.perf_counter()
    timeout = httpx.Timeout(
        connect=1.5 if force_quick else 3.0,
        read=2.0 if force_quick else 4.0,
        write=2.0,
        pool=2.0,
    )

    server_reachable = False
    confirmed_ok = False
    http_status = None
    slots_payload = None
    err_msg = None

    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        for endpoint in (f"{base_url}/health", f"{base_url}/v1/models", f"{base_url}/slots"):
            try:
                resp = await client.get(endpoint)
                http_status = resp.status_code
                if resp.status_code < 500:
                    server_reachable = True
                if 200 <= resp.status_code < 300:
                    confirmed_ok = True
                    if endpoint.endswith("/slots"):
                        try:
                            slots_payload = resp.json()
                        except Exception:
                            slots_payload = None
                    break
            except Exception as exc:
                err_msg = str(exc)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    now_iso = time.strftime("%H:%M:%S")

    _llm_runtime["last_probe_at"] = now_iso
    _llm_runtime["last_latency_ms"] = elapsed_ms

    if not server_reachable:
        _llm_runtime["llm_status"] = "offline"
        _llm_runtime["last_error"] = err_msg or "LLM server unreachable"
        if _llm_runtime["active_slot"] != "engaged":
            _llm_runtime["active_slot"] = "offline"
    else:
        _llm_runtime["llm_status"] = "busy" if _llm_runtime["active_slot"] == "engaged" else "online"
        _llm_runtime["last_error"] = (
            None if confirmed_ok else f"Server reachable (HTTP {http_status}) on probe"
        )
        _llm_runtime["server_slots_info"] = slots_payload
        if _llm_runtime["active_slot"] == "offline":
            _llm_runtime["active_slot"] = "free"

    engaged_seconds = None
    if _llm_runtime["active_slot"] == "engaged" and _llm_runtime["slot_acquired_at"]:
        engaged_seconds = round(max(0.0, time.time() - _llm_runtime["slot_acquired_at"]), 1)

    return {
        "llm_status": _llm_runtime["llm_status"],
        "http_status": http_status,
        "slot_state": _llm_runtime["active_slot"],
        "slot_capacity": _llm_runtime["slot_capacity"],
        "active_candidate_id": _llm_runtime["active_candidate_id"],
        "active_candidate_name": _llm_runtime["active_candidate_name"],
        "active_run_id": _llm_runtime["active_run_id"],
        "engaged_seconds": engaged_seconds,
        "llm_url": _llm_runtime["llm_url"],
        "model": _llm_runtime["model"],
        "probe_latency_ms": elapsed_ms,
        "last_probe_at": now_iso,
        "last_error": _llm_runtime["last_error"],
        "server_slots_info": slots_payload,
    }


def _clean_jd_text(raw_jd: str) -> str:
    text = (raw_jd or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(line for line in lines if line).strip()
    if MAX_PROMPT_JD_CHARS is not None:
        return cleaned[:MAX_PROMPT_JD_CHARS]
    return cleaned


def _prepare_single_candidate(
    candidate_id: str,
    filename: str,
    raw_bytes: bytes,
    clean_jd: str,
    role_title: str,
) -> dict:
    full_clean_resume = extract_clean_document(
        filename, raw_bytes, max_chars=MAX_DEBUG_RESUME_CHARS
    )
    if not full_clean_resume:
        raise ValueError("Could not extract readable text from resume file.")

    candidate_name = infer_candidate_name(full_clean_resume, filename)
    blocks = split_resume_into_blocks(full_clean_resume)
    det = compute_deterministic_match(full_clean_resume, clean_jd, role_title=role_title)
    focused_resume, slice_meta = select_relevant_resume_context(
        full_clean_resume=full_clean_resume,
        jd_text=clean_jd,
        role_title=role_title,
        max_chars=MAX_PROMPT_RESUME_CHARS,
    )
    messages, prompt_hisab = build_rubric_messages(
        candidate_name=candidate_name,
        focused_resume=focused_resume,
        clean_jd=clean_jd,
        role_title=role_title,
    )

    return {
        "candidate_id": candidate_id,
        "filename": filename,
        "candidate_name": candidate_name,
        "full_clean_resume": full_clean_resume,
        "cleaned_lines": len(full_clean_resume.splitlines()),
        "approx_tokens": approx_tokens(full_clean_resume),
        "block_count": len(blocks),
        "block_titles": [b["title"] for b in blocks[:8]],
        "deterministic": det,
        "slice_meta": slice_meta,
        "messages": messages,
        "prompt_hisab": prompt_hisab,
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    (LOGS_DIR / "last_error.txt").write_text(
        f"Path: {request.url.path}\nError: {exc}\n\n{tb}", encoding="utf-8"
    )
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"},
    )


@app.get("/")
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(index_path)


@app.get("/api/llm-status")
async def get_llm_status():
    return await probe_llm_server(force_quick=True)


@app.get("/api/runs/{run_id}/resume/{candidate_id}")
async def download_resume(run_id: str, candidate_id: str):
    safe_run = re.sub(r"[^a-zA-Z0-9_-]", "", run_id)
    safe_cid = re.sub(r"[^a-zA-Z0-9_-]", "", candidate_id)
    uploads_dir = LOGS_DIR / safe_run / "uploads"
    if not uploads_dir.exists():
        raise HTTPException(status_code=404, detail="Run uploads not found.")
    matches = list(uploads_dir.glob(f"{safe_cid}_*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Resume file not found.")
    file_path = matches[0]
    download_name = file_path.name.split("_", 1)[1] if "_" in file_path.name else file_path.name
    return FileResponse(path=str(file_path), filename=download_name)


@app.post("/api/screen-stream")
async def screen_stream(
    job_description: str = Form(...),
    role_title: str = Form(""),
    cutoff_score: float = Form(DEFAULT_CUTOFF),
    files: list[UploadFile] = File(...),
):
    clean_jd = _clean_jd_text(job_description)
    if not clean_jd:
        raise HTTPException(status_code=400, detail="Job description is required.")

    valid_uploads = [f for f in (files or []) if f and f.filename]
    if not valid_uploads:
        raise HTTPException(status_code=400, detail="Upload at least one resume file.")

    logger = BatchRunLogger(LOGS_DIR, role_title=role_title)
    logger.write_jd(clean_jd, role_title=role_title)

    queued_items: list[dict] = []
    for idx, up in enumerate(valid_uploads, start=1):
        cid = f"cand_{idx:03d}"
        raw_bytes = await up.read()
        logger.save_uploaded_file(cid, up.filename or f"resume_{idx}.txt", raw_bytes)
        queued_items.append({
            "candidate_id": cid,
            "filename": up.filename or f"resume_{idx}.txt",
            "raw_bytes": raw_bytes,
        })

    async def event_generator():
        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[str | None] = asyncio.Queue()

        def _publish(payload: dict) -> None:
                    logger.append_event(payload)
                    out_queue.put_nowait(json.dumps(payload, ensure_ascii=False) + "\n")

        initial_probe = await probe_llm_server(force_quick=True)

        _publish({
            "event": "batch_started",
            "run_id": logger.run_id,
            "role_title": role_title.strip() or "Target Role",
            "cutoff_score": float(cutoff_score),
            "total_candidates": len(queued_items),
            "llm_telemetry": initial_probe,
            "candidates": [
                {
                    "candidate_id": q["candidate_id"],
                    "filename": q["filename"],
                    "candidate_name": q["filename"],
                    "status": "prefetching",
                }
                for q in queued_items
            ],
        })

        prep_futures: dict[str, asyncio.Future] = {}
        prep_results: dict[str, dict] = {}
        prep_errors: dict[str, str] = {}
        prep_ready_events: dict[str, asyncio.Event] = {
            q["candidate_id"]: asyncio.Event() for q in queued_items
        }

        async def _watch_prefetch(cid: str, fname: str, fut: asyncio.Future) -> None:
            try:
                prep = await fut
                prep_results[cid] = prep
                _publish({
                    "event": "candidate_parsed",
                    "run_id": logger.run_id,
                    "candidate_id": cid,
                    "filename": fname,
                    "candidate_name": prep["candidate_name"],
                    "cleaned_lines": prep["cleaned_lines"],
                    "approx_tokens": prep["approx_tokens"],
                    "block_count": prep["block_count"],
                    "block_titles": prep["block_titles"],
                    "resume_url": f"/api/runs/{logger.run_id}/resume/{cid}",
                })
                det = prep["deterministic"]
                _publish({
                    "event": "candidate_deterministic",
                    "run_id": logger.run_id,
                    "candidate_id": cid,
                    "candidate_name": prep["candidate_name"],
                    "deterministic_score": det["deterministic_score"],
                    "matched_keywords": det["matched_keywords"],
                    "missing_keywords": det["missing_keywords"],
                    "prompt_approx_tokens": prep["prompt_hisab"]["approx_tokens"],
                    "prompt_ready": True,
                })
            except Exception as exc:
                prep_errors[cid] = str(exc)
                _publish({
                    "event": "candidate_error",
                    "run_id": logger.run_id,
                    "candidate_id": cid,
                    "filename": fname,
                    "stage": "parse_or_match",
                    "error": str(exc),
                })
            finally:
                prep_ready_events[cid].set()

        watchers: list[asyncio.Task] = []
        for q in queued_items:
            cid = q["candidate_id"]
            fut = loop.run_in_executor(
                _prefetch_executor,
                _prepare_single_candidate,
                cid,
                q["filename"],
                q["raw_bytes"],
                clean_jd,
                role_title,
            )
            prep_futures[cid] = fut
            watchers.append(asyncio.create_task(_watch_prefetch(cid, q["filename"], fut)))

        async def _llm_pipeline_worker() -> None:
            completed_leaderboard: list[dict] = []

            for q in queued_items:
                cid = q["candidate_id"]
                fname = q["filename"]

                await prep_ready_events[cid].wait()
                if cid in prep_errors or cid not in prep_results:
                    continue

                prep = prep_results[cid]
                det = prep["deterministic"]

                async with _slot_lock:
                    _llm_runtime["active_slot"] = "engaged"
                    _llm_runtime["llm_status"] = "busy"
                    _llm_runtime["active_candidate_id"] = cid
                    _llm_runtime["active_candidate_name"] = prep["candidate_name"]
                    _llm_runtime["active_run_id"] = logger.run_id
                    _llm_runtime["slot_acquired_at"] = time.time()
                    _llm_runtime["last_error"] = None

                    _publish({
                        "event": "llm_slot_state",
                        "run_id": logger.run_id,
                        "candidate_id": cid,
                        "candidate_name": prep["candidate_name"],
                        "llm_status": "busy",
                        "slot_state": "engaged",
                        "slot_capacity": 1,
                    })

                    llm_payload = {
                        "model": LLM_MODEL,
                        "messages": prep["messages"],
                        "temperature": LLM_TEMPERATURE,
                        "max_tokens": MAX_OUTPUT_TOKENS,
                        "stream": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }

                    raw_llm_chunks: list[str] = []
                    emitted_scores_piece = False
                    emitted_findings_piece = False
                    llm_failed = False

                    timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
                    try:
                        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                            async with client.stream("POST", LLM_URL, json=llm_payload) as resp:
                                if resp.status_code >= 400:
                                    body_err = (await resp.aread()).decode("utf-8", errors="ignore")
                                    raise RuntimeError(f"LLM HTTP {resp.status_code}: {body_err[:240]}")

                                _llm_runtime["llm_status"] = "busy"
                                async for line in resp.aiter_lines():
                                    if not line.startswith("data: "):
                                        continue
                                    data_str = line[6:].strip()
                                    if data_str == "[DONE]":
                                        break
                                    try:
                                        chunk_obj = json.loads(data_str)
                                    except json.JSONDecodeError:
                                        continue

                                    delta = (
                                        chunk_obj.get("choices", [{}])[0]
                                        .get("delta", {})
                                        .get("content", "")
                                    )
                                    if not delta:
                                        continue

                                    raw_llm_chunks.append(delta)
                                    _publish({
                                        "event": "candidate_llm_delta",
                                        "run_id": logger.run_id,
                                        "candidate_id": cid,
                                        "delta": delta,
                                    })

                                    accumulated = "".join(raw_llm_chunks)
                                    if not emitted_scores_piece and '"criteria_scores"' in accumulated:
                                        partial = parse_llm_rubric_json(accumulated, det["deterministic_score"])
                                        if partial["parsed_from_json"]:
                                            emitted_scores_piece = True
                                            _publish({
                                                "event": "candidate_rubric_section",
                                                "run_id": logger.run_id,
                                                "candidate_id": cid,
                                                "section": "criteria_scores",
                                                "criteria_scores": partial["criteria_scores"],
                                                "overall_score": partial["overall_score"],
                                            })

                                    if not emitted_findings_piece and '"interview_questions"' in accumulated:
                                        partial = parse_llm_rubric_json(accumulated, det["deterministic_score"])
                                        if partial["parsed_from_json"]:
                                            emitted_findings_piece = True
                                            _publish({
                                                "event": "candidate_rubric_section",
                                                "run_id": logger.run_id,
                                                "candidate_id": cid,
                                                "section": "findings_and_questions",
                                                "strengths": partial["strengths"],
                                                "gaps": partial["gaps"],
                                                "evidence": partial["evidence"],
                                                "interview_questions": partial["interview_questions"],
                                                "summary_reason": partial["summary_reason"],
                                            })
                    except Exception as exc:
                        llm_failed = True
                        _llm_runtime["llm_status"] = "error"
                        _llm_runtime["last_error"] = str(exc)
                        _publish({
                            "event": "candidate_error",
                            "run_id": logger.run_id,
                            "candidate_id": cid,
                            "filename": fname,
                            "candidate_name": prep["candidate_name"],
                            "stage": "llm_evaluation",
                            "error": f"LLM evaluation error: {exc}",
                        })
                    finally:
                        _llm_runtime["active_slot"] = "free" if _llm_runtime["llm_status"] != "error" else "degraded"
                        if _llm_runtime["llm_status"] == "busy":
                            _llm_runtime["llm_status"] = "online"
                        _llm_runtime["active_candidate_id"] = None
                        _llm_runtime["active_candidate_name"] = None
                        _llm_runtime["slot_acquired_at"] = None

                        _publish({
                            "event": "llm_slot_state",
                            "run_id": logger.run_id,
                            "candidate_id": cid,
                            "candidate_name": prep["candidate_name"],
                            "llm_status": _llm_runtime["llm_status"],
                            "slot_state": _llm_runtime["active_slot"],
                            "slot_capacity": 1,
                        })

                if llm_failed:
                    continue

                full_llm_text = "".join(raw_llm_chunks)
                rubric = parse_llm_rubric_json(full_llm_text, det["deterministic_score"])
                grounding = audit_candidate_grounding(rubric, prep["full_clean_resume"])

                final_score = float(rubric["overall_score"])
                shortlisted = final_score >= float(cutoff_score)

                candidate_record = {
                    "candidate_id": cid,
                    "filename": fname,
                    "candidate_name": prep["candidate_name"],
                    "resume_url": f"/api/runs/{logger.run_id}/resume/{cid}",
                    "cleaned_lines": prep["cleaned_lines"],
                    "approx_tokens": prep["approx_tokens"],
                    "block_count": prep["block_count"],
                    "deterministic_score": det["deterministic_score"],
                    "matched_keywords": det["matched_keywords"],
                    "missing_keywords": det["missing_keywords"],
                    "criteria_scores": rubric["criteria_scores"],
                    "overall_score": final_score,
                    "shortlisted": shortlisted,
                    "status": "Shortlisted" if shortlisted else "Hold",
                    "strengths": rubric["strengths"],
                    "gaps": rubric["gaps"],
                    "evidence": rubric["evidence"],
                    "interview_questions": rubric["interview_questions"],
                    "summary_reason": rubric["summary_reason"],
                    "grounding_audit": grounding,
                }

                logger.write_candidate_result(cid, {
                    "candidate": candidate_record,
                    "raw_llm_output": full_llm_text,
                    "slice_meta": prep["slice_meta"],
                    "prompt_hisab": prep["prompt_hisab"],
                })

                completed_leaderboard.append(candidate_record)
                completed_leaderboard.sort(key=lambda x: x["overall_score"], reverse=True)
                for rank_idx, item in enumerate(completed_leaderboard, start=1):
                    item["rank"] = rank_idx

                logger.write_final_shortlist(completed_leaderboard)

                _publish({
                    "event": "candidate_completed",
                    "run_id": logger.run_id,
                    "candidate_id": cid,
                    "candidate": next(x for x in completed_leaderboard if x["candidate_id"] == cid),
                    "leaderboard": completed_leaderboard,
                })

            if watchers:
                await asyncio.gather(*watchers, return_exceptions=True)

            _llm_runtime["active_run_id"] = None
            post_probe = await probe_llm_server(force_quick=True)

            _publish({
                "event": "batch_completed",
                "run_id": logger.run_id,
                "total_completed": len(completed_leaderboard),
                "shortlisted_count": sum(1 for x in completed_leaderboard if x["shortlisted"]),
                "llm_telemetry": post_probe,
                "leaderboard": completed_leaderboard,
            })
            out_queue.put_nowait(None)

        worker_task = asyncio.create_task(_llm_pipeline_worker())
        try:
            while True:
                item = await out_queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not worker_task.done():
                worker_task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
