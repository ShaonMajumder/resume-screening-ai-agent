# 🎯 resume-screening-ai-agent

An autonomous AI recruitment screening agent that parses, evaluates, scores, and ranks batches of resumes against a Job Description (JD) to generate an explainable interview shortlist.

[![Watch Demo & Architecture Walkthrough](https://img.youtube.com/vi/heZ_aJRWCuQ/hqdefault.jpg)](https://www.youtube.com/watch?v=heZ_aJRWCuQ&feature=youtu.be)

📺 **Demo & Architecture Walkthrough:** [Watch on YouTube](https://www.youtube.com/watch?v=heZ_aJRWCuQ&feature=youtu.be)

---

## ✨ Key Features

- **Dynamic Rubric Generation:** Automatically converts any Job Description into weighted evaluation criteria (e.g., *Core Skills, Experience Depth, Domain Relevance, Impact*).
- **Block-Isolated Resume Parsing:** Cleans `.pdf`, `.html`, `.htm`, `.txt`, and `.md` resumes and splits `[ROLE & COMPANY | DATES]` blocks so each candidate's experience and evidence stay grounded.
- **Knockout Gate Filtering:** Flags candidates who miss non-negotiable requirements (e.g., minimum years of experience, mandatory certifications, or role constraints).
- **Explainable 0–100 Fit Scoring:** Combines deterministic matching with rubric-based LLM evaluation and post-generation grounding checks.
- **Interview Prep Insights:** Streams **matched strengths**, **missing gaps**, and **2–3 custom screening questions** per candidate as each piece becomes available.

---


## 1. Inputs, Settings & Running Locally

The workflow is intentionally simple with only two primary inputs:

1. **Single Job Description (JD):** Paste or enter the target job description once for the screening run.
2. **Multiple Resumes:** Select or drop multiple resume files at once (`.pdf`, `.html`, `.htm`, `.txt`, `.md`); with a configurable shortlist **Cutoff** (default `72`).


### Key Environment Settings
- `LLM_URL` (default `http://127.0.0.1:8080/v1/chat/completions`) & `LLM_MODEL` (default `Qwen3.5-2B-Q4_K_M.gguf`)
- `PREFETCH_WORKERS` (default `3`, clamped `1`–`6`) for non-blocking background preparation
- `MAX_PROMPT_RESUME_CHARS` (default `3400`) & `MAX_PROMPT_JD_CHARS` (default `2400`) for prompt budgeting
- `MAX_OUTPUT_TOKENS` (default `900`), `LLM_TEMPERATURE` (default `0.15`), and `DEFAULT_CUTOFF` (default `72.0`)

### Startup
1. Launch the local single-slot LLM server on `127.0.0.1:8080` (`-t 4 -c 4096`).
2. Start the web app on `127.0.0.1:8000` (`uvicorn app:app --host 127.0.0.1 --port 8000`), enter a JD, upload resumes, and inspect live results or export `resume_shortlist.csv`.

### Project Layout

```text
resume-screening-ai-agent/
├── .venv/               # Local Python virtual environment
├── logs/                # Timestamped batch run directories & stream artifacts
├── sample-inputs/       # Sample JD and resume test files
├── static/              # Frontend assets (served at / and /static)
├── .env                 # Local runtime environment overrides
├── .env.example         # Template of environment variables
├── .gitignore           # Git ignore rules
├── .talismanrc          # Talisman secret-scan ignore/checksum config
├── app.py               # FastAPI gateway, prefetch pool, slot lock & NDJSON stream
├── clean.py             # HTML, PDF, TXT, and MD text extraction & normalization
├── context_selector.py  # Resume block segmentation & budget-capped context slicing
├── README.md            # Project documentation
├── requirements.txt     # Python dependencies
├── rubric_scorer.py     # Deterministic overlap, prompt builder, parser & grounding audit
├── run_logger.py        # Per-run log writer (JD, uploads, NDJSON, evaluations, shortlist)
├── start-ui.bat         # Windows launcher for .venv setup and uvicorn on :8000
└── start_llm.bat        # Windows launcher for local LLM server on 127.0.0.1:8080
```

---

## 2. Architecture & Distinguishable Layers (Short & Clear)

The system uses a **Hybrid Non-Blocking Prefetch + Single-Slot LLM Queue** architecture:
- **Non-blocking prefetch:** All uploaded resumes are cleaned, block-split, deterministically scored, and prompt-sliced in a background worker pool right away so upcoming candidates become **Prompt Ready** without waiting on the LLM.
- **Single-slot LLM queue:** Only **one** candidate holds the LLM slot at a time (`slot_capacity: 1`, `stream: True`, `enable_thinking: False`). Other candidates wait in order with their prompts already prepared, preventing CPU thread and memory-bandwidth contention on local hardware.

```text
+-----------------------------------------------------------------------------+
| LAYER 1: Browser UI (4-Stage Progressive Disclosure)                        |
|  - Stage 1: JD Input -> Compact JD Summary                                  |
|  - Stage 2: Multi-file Resume Dropzone + Cutoff (default 72)                |
|  - Stage 3: Live Shortlist Table + Follow Active Stream Toggle              |
|  - Stage 4: Candidate Inspector + CSV Export                                |
+--------------------------------------+--------------------------------------+
                                       | POST /api/screen-stream (NDJSON)
                                       | GET  /api/llm-status (4s telemetry)
                                       | GET  /api/runs/{run_id}/resume/{cid}
                                       v
+-----------------------------------------------------------------------------+
| LAYER 2: API Gateway & Stream Multiplexer                                   |
|  - Validates JD & files, starts run logger, probes LLM server health/slots  |
|  - Pushes real-time NDJSON events into an async stream queue                |
+------------------+----------------------------------------+-----------------+
                   | Immediate fan-out (background pool)    | Serial queue (1 slot)
                   v                                        v
+--------------------------------------+    +---------------------------------+
| LAYER 3: Non-Blocking Prefetch Layer |    | LAYER 4: Single-Slot LLM Layer  |
|  - Extracts resume text              |    |  - Waits for candidate prep     |
|  - Splits section blocks             |    |  - Acquires exclusive slot lock |
|  - Computes deterministic JD match   |    |  - Streams tokens & parses JSON |
|  - Slices budget-capped prompt text  |    |    sections incrementally       |
+------------------+-------------------+    +----------------+----------------+
                   | Signals ready                           |
                   +--------------------+--------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------+
| LAYER 5: Grounding Audit & Run Persistence                                  |
|  - Parses rubric criteria scores with deterministic fallback if needed      |
|  - Audits company-skill claims against isolated experience blocks           |
|  - Updates live rank order and saves run artifacts under ./logs/<run_id>/   |
+-----------------------------------------------------------------------------+
```

---

## 3. Orchestration Flowchart: Layers, Pieces & Hybrid Queue

```text
+--------------------+
| JD + Resume Batch  |
+---------+----------+
          |
          v
+-----------------------------------------------------------------------------+
| [batch_started] UI renders all candidate rows + Run ID + LLM/Slot telemetry |
+---------+-----------------------------------+-------------------------------+
          |                                   |
          | (Non-Blocking Background Pool)    | (Serial 1-Slot LLM Worker)
          v                                   v
+----------------------------------+  +---------------------------------------+
| For each candidate (in parallel):|  | For each candidate (in queue order):  |
|  1. Clean text & split blocks    |  |  1. Wait until candidate prep is ready|
|     --> [candidate_parsed]       |  |  2. Acquire single LLM slot lock (1)  |
|         (Piece 1)                |  |     --> [llm_slot_state: engaged]     |
|  2. Score keywords & slice slice |  |  3. Stream LLM tokens                 |
|     --> [candidate_deterministic]|  |     --> [candidate_llm_delta] (P3)    |
|         (Piece 2: Prompt Ready)  |  |  4. Emit partial rubric sections      |
|  3. Mark candidate prompt ready  |  |     --> [candidate_rubric_section]    |
+-----------------+----------------+  |         (Piece 4)                     |
                  |                   |  5. Release single LLM slot lock      |
                  |                   |     --> [llm_slot_state: free]        |
                  +------------------>|  6. Audit grounding, rank & log       |
                     Signals ready    |     --> [candidate_completed / error] |
                                      |         (Piece 5)                     |
                                      +-------------------+-------------------+
                                                          |
                                                          v
                                      +---------------------------------------+
                                      | [batch_completed] Enable CSV export   |
                                      +---------------------------------------+
```

### Progressive Pieces Delivered to the UI

| Piece / Event | What Becomes Available | Hybrid Behavior |
| :--- | :--- | :--- |
| **Piece 1 (`candidate_parsed`)** | Candidate name, cleaned lines/tokens, block count & titles, resume download link | Emitted as soon as background text extraction & block splitting finish |
| **Piece 2 (`candidate_deterministic`)** | Deterministic score (`15.0`–`96.0`), matched/missing JD keywords, prompt token count | Marks candidate **Prompt Ready** in background while earlier candidates use the LLM |
| **Piece 3 (`candidate_llm_delta`)** | Live streamed model output tokens (`choices[0].delta.content`) | Only 1 candidate streams at a time; UI auto-follows unless row is clicked |
| **Piece 4 (`candidate_rubric_sections`)** | `criteria_scores` (`core_skills`, `experience_depth`, `domain_impact`), `strengths`, `gaps`, `evidence`, `interview_questions`, `summary_reason` | Parsed progressively once `"criteria_scores"` and `"interview_questions"` appear |
| **Piece 5 (`candidate_completed` / `candidate_error`)** | Grounding audit status/flags, `overall_score`, shortlist flag vs. cutoff, updated rank, saved run JSON | Updates leaderboard immediately; isolated errors do not stop remaining candidates |

---

## Modern Minimalistic UI/UX Behavior & Staged Reveal

The interface reveals controls progressively and updates candidate rows piece-by-piece as each piece becomes available, keeping secondary details out of view until needed:

```text
+-----------------------------------------------------------------------------+
| STAGE 1: Focused JD Editor                                                  |
|  [ Job Description textarea ]   Hint: N characters · ~M tokens              |
|                                 [ Save JD & Continue to Batch Upload ]      |
+--------------------------------------+--------------------------------------+
                                       | Saved (length >= 10 trimmed chars)
                                       v
+-----------------------------------------------------------------------------+
| STAGE 1B: Compact JD Summary + STAGE 2: Batch Resume Uploader               |
|  [ Saved JD summary + Edit JD ]                                             |
|  [ Dropzone: .pdf, .html, .htm, .txt, .md ]  Cutoff: [ 72 ]                 |
|                                              [ Start Screening Batch ]      |
+--------------------------------------+--------------------------------------+
                                       | Stream starts (NDJSON)
                                       v
+-----------------------------------------------------------------------------+
| STAGE 3: Live Shortlist & Progressive Piece-by-Piece Stream                 |
|  KPIs: [ LLM Completed ] [ Pre-Scored & Ready ] [ Shortlisted ] [ Run ID ]  |
|  Banner: BG Prefetch progress · LLM Slot (1) state · [ Follow Active: ON ]   |
|  Table rows update progressively as each piece arrives:                     |
|   - Piece 1: Parsed (blocks + resume download link)                         |
|   - Piece 2: Scored deterministically + Prompt Ready (waiting LLM slot)     |
|   - Piece 3: Streaming LLM (active slot + live token counter)               |
|   - Piece 4: Rubric scores, strengths, gaps, evidence & interview probes    |
|   - Piece 5: Done (#rank) or Error (isolated per candidate)                 |
+--------------------------------------+--------------------------------------+
                                       | Click a row / Batch completes
                                       v
+-----------------------------------------------------------------------------+
| STAGE 4: On-Demand Inspector & CSV Export                                   |
|  - Clicking any row opens the inspector & pauses auto-follow ("OFF")        |
|  - Shows live stream & summary | rubric & strengths/gaps | evidence/audit   |
|  - [ Export CSV ] appears on batch completion -> resume_shortlist.csv       |
+-----------------------------------------------------------------------------+
```

- **Focused initial view:** Opens with only the top status bar (LLM & Slot chips, Check LLM, New Run) and the Stage 1 Job Description editor.
- **Compact JD & batch upload reveal:** Saving a JD compacts the editor into a summary card with an **Edit JD** button and reveals the multi-file resume dropzone, cutoff input (`72` default), and **Start Screening Batch** button.
- **Continuous piece-by-piece updates:** Candidate rows and the pipeline banner update across Pieces 1 through 5 as background prefetch finishes and as the single LLM slot streams tokens and rubric sections.
- **On-demand inspection & export:** The inspector stays hidden until a candidate row is clicked (which switches **Follow Active Candidate** to `OFF` so your selection is preserved), and **Export CSV** appears once the batch finishes.

---

## 3. Build Journey & Optimization Timeline

The codebase was built and optimized across three stages:

### Stage 1 — Document Cleaning, Context Slicing, Rubric Scoring & Run Logging
* **Files:** `clean.py`, `context_selector.py`, `rubric_scorer.py`, `run_logger.py`
* **Changes & Optimizations:**
  * Added format-specific text extraction in `clean.py` for HTML (removing comments and `style`, `script`, `head`, `meta`, `link`, `svg`, `noscript` elements via `BeautifulSoup`), PDFs (`pypdf.PdfReader`), and plain text/Markdown, normalizing whitespace and empty lines.
  * Added `split_resume_into_blocks` in `context_selector.py` to group cleaned lines into `summary`, `section`, and `experience` blocks (detecting section headings and date ranges) and `select_relevant_resume_context` to keep resume text within `MAX_PROMPT_RESUME_CHARS` (`3400` chars default). When a resume exceeds the budget, block `0` (`anchored_header_summary`) is preserved and oversized blocks are trimmed line-by-line by keyword overlap against the role title and job description.
  * Implemented `compute_deterministic_match`, `build_rubric_messages`, `parse_llm_rubric_json` (stripping `<think>` blocks and markdown fences, with a deterministic fallback when JSON is missing/malformed), and `audit_candidate_grounding` (checking experience blocks for ungrounded skill/company mentions).
  * Added `BatchRunLogger` in `run_logger.py` to create timestamped `./logs/<run_id>/` directories containing `00_job_description.txt`, `uploads/`, `stream_events.ndjson`, `<cid>_evaluation.json`, and `shortlist_ranked.json`.

### Stage 2 — Staged UI & Progressive NDJSON Streaming
* **Files:** `app_3.py`, `index_4.html`
* **Changes & Optimizations:**
  * Built the four-stage UI flow in `index_4.html` (JD editor -> compact JD summary -> resume upload/dropzone with cutoff -> live table and on-demand inspector) plus `resume_shortlist.csv` export and `/api/llm-status` probing (`<base_url>/health`, `/v1/models`, `/slots`).
  * Added `/api/screen-stream` in `app_3.py` to stream NDJSON events incrementally (`batch_started`, `candidate_parsed`, `candidate_deterministic`, `candidate_llm_delta`, `candidate_rubric_section`, `candidate_completed`, `candidate_error`, `batch_completed`) and `/api/runs/{run_id}/resume/{candidate_id}` for original file downloads.

### Stage 3 — Hybrid Non-Blocking Prefetch Go-Ahead + Single-Slot LLM Queue
* **Files:** `app_3.py`, `index_4.html`
* **Changes & Optimizations:**
  * Separated non-LLM preparation from LLM inference so `_prefetch_executor` (`PREFETCH_WORKERS`, default `3`) and `_watch_prefetch` parse, block-split, score deterministically, and build prompts for upcoming resumes ahead of time while `_llm_pipeline_worker` waits on `prep_ready_events[cid]` and acquires `_slot_lock` (`slot_capacity: 1`) for one LLM stream at a time.
  * Added `Pre-Scored & Ready` KPI tracking, a live pipeline status banner (`pipelineLiveText`), active-slot badges (`● Active in LLM` / `● Streaming LLM`), and a `Follow Active Candidate` toggle (`followActiveCandidate`) in `index_4.html`.

---

## Recruiter Snapshot

Built by **Shaon Majumder** — Senior Software Engineer & System Architect (8.8+ years industrial software experience, 5 years robotics startup founder) with hands-on delivery across high-scale and regulated domains:
- **Bangladesh Government — Gazipur City Corporation** (via Spectrum IT Solutions): Led e-revenue architectural refactoring, on-site forward-deployed stakeholder alignment, and large-scale municipal tax record digitization across 10 zones.
- **Clarioscope AI** (US-based medical AI company): Led HIPAA-compliant AI diagnostics architecture, SMART on FHIR EHR integrations, an in-house MCP server, and rapid AI agent/MVP delivery.
- **Telenor Myanmar** (Telecom giant): Worked on high-traffic platforms (200M+ user scale), fintech/wallet/voucher flows, authentication/session security, and latency/reliability optimizations.
- **Illiyen & Rokomari** (Leading commerce/enterprise platforms): Built production workflows and 2D matrix media tooling for large-scale garment operations at **Illiyen**, and automated data pipelines/scraping workflows at **Rokomari**.