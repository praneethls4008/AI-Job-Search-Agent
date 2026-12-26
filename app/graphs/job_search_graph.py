"""
LangGraph-based AI Job Search workflow.

Flow:
    User query
      -> Understand search requirements (Ollama)
      -> Search jobs (existing LangChain tool + Playwright)
      -> Split results into batches
      -> Summarize each batch using an independent Ollama call
      -> Assemble final response without another LLM call

The graph keeps complete scraped records in state. Only a bounded,
compact representation of each batch is sent to the summarization model.
"""

import json
import logging
import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.llm.ollama_client import get_llm
from app.tools.job_search_tool import search_jobs


# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------

BATCH_SIZE = 3
MAX_DESCRIPTION_LENGTH = 1600
MAX_TARGET_JOBS = 50
DEFAULT_TARGET_JOBS = 10

VALID_DATE_FILTERS = {"today", "3days", "week", "month"}
VALID_EMPLOYMENT_TYPES = {
    "FULLTIME",
    "PARTTIME",
    "CONTRACTOR",
    "INTERN",
}

logger = logging.getLogger(__name__)

# Keep one configured local model instance for this workflow.
llm = get_llm()


# ---------------------------------------------------------------------
# 2. GRAPH STATE
# ---------------------------------------------------------------------

class JobSearchState(TypedDict, total=False):
    query: str
    search_request: dict[str, Any]
    jobs: list[dict[str, Any]]
    batches: list[list[dict[str, Any]]]
    batch_summaries: list[str]
    batch_results: list[dict[str, Any]]
    total_jobs: int
    final_answer: str
    error: str


# ---------------------------------------------------------------------
# 3. SHARED HELPERS
# ---------------------------------------------------------------------

def extract_text_content(content: Any) -> str:
    """
    Normalize LangChain message content to plain text.

    Chat model content is usually a string, but some integrations can
    return a list of content blocks.
    """
    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    text_value = block.get("text", "")
                    if text_value:
                        parts.append(str(text_value))

        return "\n".join(parts).strip()

    return str(content).strip()


def remove_markdown_json_fence(value: str) -> str:
    """Remove optional Markdown JSON fences from an LLM response."""
    value = value.strip()
    value = re.sub(r"^\s*```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```\s*$", "", value)
    return value.strip()


def parse_json_object(value: str) -> dict[str, Any]:
    """
    Parse a JSON object from model output.

    The first attempt expects the whole response to be JSON. A second
    attempt extracts the outermost JSON object if the model added text.
    """
    cleaned = remove_markdown_json_fence(value)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                f"Model did not return a JSON object: {value!r}"
            )

        parsed = json.loads(cleaned[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Model response must be a JSON object.")

    return parsed


def normalize_search_request(
    request: dict[str, Any],
) -> dict[str, Any]:
    """Validate and normalize fields extracted by the LLM."""
    role = str(request.get("role") or "").strip()
    location = str(request.get("location") or "").strip()

    if not role:
        raise ValueError(
            "I couldn't identify the job role. Please specify a role, "
            "for example: SDET, QA Automation Engineer, or Software Tester."
        )

    if not location:
        raise ValueError(
            "I couldn't identify the job location. Please specify a "
            "location, for example: Hyderabad or Remote."
        )

    date_posted = request.get("date_posted")
    if date_posted not in VALID_DATE_FILTERS:
        date_posted = None

    employment_type = str(
        request.get("employment_type") or "FULLTIME"
    ).upper()

    if employment_type not in VALID_EMPLOYMENT_TYPES:
        employment_type = "FULLTIME"

    try:
        target_jobs = int(request.get("target_jobs", DEFAULT_TARGET_JOBS))
    except (TypeError, ValueError):
        target_jobs = DEFAULT_TARGET_JOBS

    target_jobs = max(1, min(target_jobs, MAX_TARGET_JOBS))

    remote_value = request.get("remote_only", False)
    if isinstance(remote_value, str):
        remote_only = remote_value.strip().lower() in {
            "true", "yes", "1"
        }
    else:
        remote_only = bool(remote_value)

    return {
        "role": role,
        "location": location,
        "required_skill": str(
            request.get("required_skill") or ""
        ).strip(),
        "date_posted": date_posted,
        "employment_type": employment_type,
        "remote_only": remote_only,
        "target_jobs": target_jobs,
    }


def safe_list(value: Any) -> list[Any]:
    """Return a list, or an empty list for unsupported values."""
    return value if isinstance(value, list) else []


def create_batch_context(
    batch: list[dict[str, Any]],
    start_index: int,
) -> str:
    """
    Create a compact JSON representation for one LLM batch.

    Original scraped job dictionaries remain untouched in graph state.
    """
    compact_jobs: list[dict[str, Any]] = []

    for index, job in enumerate(batch, start=start_index):
        description = job.get("description") or ""

        if not isinstance(description, str):
            description = str(description)

        description = description[:MAX_DESCRIPTION_LENGTH]

        apply_links = safe_list(job.get("apply_links"))

        compact_jobs.append(
            {
                "job_number": index,
                "title": job.get("title") or "Not specified",
                "description": description,
                "google_share_url": (
                    job.get("google_share_url") or ""
                ),
                "apply_links": apply_links[:2],
            }
        )

    return json.dumps(
        compact_jobs,
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def build_fallback_batch_summary(
    batch: list[dict[str, Any]],
    start_index: int,
) -> str:
    """
    Build a deterministic summary from scraped data if the LLM returns
    empty content or fails.

    This prevents a completed graph from silently producing empty
    batch sections. It does not invent skills or requirements.
    """
    parts: list[str] = []

    for index, job in enumerate(batch, start=start_index):
        title = str(job.get("title") or "Not specified").strip()
        description = str(job.get("description") or "").strip()
        google_url = str(job.get("google_share_url") or "").strip()
        apply_links = safe_list(job.get("apply_links"))

        if description:
            short_description = description[:500]
            if len(description) > 500:
                short_description += "..."
        else:
            short_description = "Description not available."

        parts.extend(
            [
                f"### Job {index}: {title}",
                "",
                f"**Description:** {short_description}",
            ]
        )

        if google_url:
            parts.append(f"**Google Jobs:** {google_url}")

        if apply_links:
            parts.append("**Application links:**")
            for link in apply_links[:2]:
                parts.append(f"- {link}")

        parts.append("")

    return "\n".join(parts).strip()


def emit_progress(event: dict[str, Any]) -> None:
    """
    Emit a custom LangGraph stream event when running in graph context.

    The fallback makes this helper safe if a node is invoked directly
    in a unit test outside a graph execution context.
    """
    try:
        writer = get_stream_writer()
        writer(event)
    except Exception:
        logger.debug("LangGraph stream writer unavailable.", exc_info=True)


# ---------------------------------------------------------------------
# 4. NODE: UNDERSTAND USER REQUEST
# ---------------------------------------------------------------------

async def understand_request(
    state: JobSearchState,
) -> dict[str, Any]:
    query = state.get("query", "").strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    system_prompt = """
You extract job-search filters from a user's natural-language request.

Return ONLY one valid JSON object with exactly these fields:
{
  "role": "job role",
  "location": "city, region, country, or Remote",
  "required_skill": "skills separated by commas",
  "date_posted": null,
  "employment_type": "FULLTIME",
  "remote_only": false,
  "target_jobs": 10
}

Rules:
- Do not invent a role, location, or skill.
- If role or location is missing, use an empty string.
- If no date filter is specified, use null.
- date_posted must be today, 3days, week, month, or null.
- If employment type is not specified, use FULLTIME.
- employment_type must be FULLTIME, PARTTIME, CONTRACTOR, or INTERN.
- remote_only must be a JSON boolean.
- If the number of jobs is not specified, use 10.
- target_jobs must be an integer between 1 and 50.
- Extract only skills explicitly requested by the user.
- Do not include Markdown fences or explanatory text.
"""

    response = await llm.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ]
    )

    content = extract_text_content(response.content)

    if not content:
        raise ValueError(
            "Ollama returned an empty response while extracting "
            "the job-search requirements."
        )

    request = parse_json_object(content)
    normalized_request = normalize_search_request(request)

    logger.info(
        "Extracted job-search request: %s",
        json.dumps(normalized_request, indent=2),
    )

    print("\n[GRAPH] Job search requirements:")
    print(json.dumps(normalized_request, indent=4))

    return {"search_request": normalized_request}


# ---------------------------------------------------------------------
# 5. NODE: SEARCH JOBS USING EXISTING LANGCHAIN TOOL
# ---------------------------------------------------------------------

async def search_jobs_node(
    state: JobSearchState,
) -> dict[str, Any]:
    print("\n[GRAPH] Searching Google Jobs...")

    request = state.get("search_request")
    if not request:
        raise ValueError("Search request is missing from graph state.")

    # Reuse the existing LangChain tool. It calls the existing
    # Playwright scraper; no second scraper implementation is needed.
    jobs = await search_jobs.ainvoke(request)

    if isinstance(jobs, str):
        try:
            jobs = json.loads(jobs)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "The search_jobs tool returned text that was not "
                "valid JSON."
            ) from exc

    if isinstance(jobs, dict):
        # Accommodate tools that return {"jobs": [...]}.
        jobs = jobs.get("jobs", [])

    if not isinstance(jobs, list):
        raise TypeError(
            "The search_jobs tool must return a list of job dictionaries."
        )

    valid_jobs = [
        job for job in jobs
        if isinstance(job, dict)
    ]

    print(f"[GRAPH] Retrieved {len(valid_jobs)} jobs.")

    return {
        "jobs": valid_jobs,
        "total_jobs": len(valid_jobs),
    }


# ---------------------------------------------------------------------
# 6. NODE: PREPARE BATCHES
# ---------------------------------------------------------------------

async def prepare_batches(
    state: JobSearchState,
) -> dict[str, Any]:
    jobs = state.get("jobs", [])

    batches = [
        jobs[start:start + BATCH_SIZE]
        for start in range(0, len(jobs), BATCH_SIZE)
    ]

    print(
        f"\n[GRAPH] Created {len(batches)} batches "
        f"for {len(jobs)} jobs. Batch size: {BATCH_SIZE}."
    )

    return {"batches": batches}


# ---------------------------------------------------------------------
# 7. NODE: SUMMARIZE BATCHES
# ---------------------------------------------------------------------

async def summarize_batches(
    state: JobSearchState,
) -> dict[str, Any]:
    batches = state.get("batches", [])

    batch_summaries: list[str] = []
    batch_results: list[dict[str, Any]] = []

    total_batches = len(batches)

    system_prompt = """
You are a technical recruitment assistant.

Analyze every job listing in the supplied batch.

For EACH job, return:
- Original job number
- Job title
- Important technical skills explicitly present in the listing
- Experience requirement, only if explicitly stated
- A short description of the role
- Google Jobs URL
- Application URL(s), if supplied

Rules:
- Process every supplied job; do not omit listings.
- Preserve each original job number and title.
- Do not invent company names, salary, location, skills, or experience.
- If a field is unavailable, write "Not specified".
- Keep each job summary concise.
- Use readable Markdown.
- Return plain text, not JSON and not a Markdown code fence.
"""

    for batch_index, batch in enumerate(batches):
        batch_number = batch_index + 1
        start_index = batch_index * BATCH_SIZE + 1

        print(
            f"\n[GRAPH] Processing batch "
            f"{batch_number}/{total_batches}"
        )

        job_context = create_batch_context(
            batch=batch,
            start_index=start_index,
        )

        human_prompt = f"""
Analyze all job listings in batch {batch_number} of {total_batches}.

The input contains {len(batch)} jobs. Produce one summary for every
job, preserving the supplied job numbers.

Job listings:
{job_context}
"""

        summary = ""
        status = "success"
        error_message = None

        try:
            # A new message list is constructed for each call.
            # No prior batch conversation is passed to this call.
            response = await llm.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=human_prompt),
                ]
            )

            summary = extract_text_content(response.content)

            # Log useful metadata without dumping the full response
            # object or potentially large prompt content.
            print(
                f"[DEBUG] Batch {batch_number}: "
                f"response_type={type(response).__name__}, "
                f"content_type={type(response.content).__name__}, "
                f"content_length={len(summary)}"
            )

            # Retry once with a shorter prompt if the model returns
            # an empty message.
            if not summary:
                print(
                    f"[WARN] Batch {batch_number} returned empty "
                    "content. Retrying once with a shorter prompt."
                )

                retry_prompt = (
                    "Summarize every job in this input. For each job, "
                    "include its number, title, skills, experience if "
                    "specified, short description, and supplied URLs. "
                    "Do not invent missing information. Use Markdown.\n\n"
                    f"{job_context}"
                )

                retry_response = await llm.ainvoke(
                    [
                        SystemMessage(
                            content="You summarize job listings accurately."
                        ),
                        HumanMessage(content=retry_prompt),
                    ]
                )

                summary = extract_text_content(
                    retry_response.content
                )

            if not summary:
                raise ValueError(
                    "Ollama returned empty content after one retry."
                )

        except Exception as exc:
            status = "fallback"
            error_message = f"{type(exc).__name__}: {exc}"

            logger.exception(
                "Batch %s summarization failed.",
                batch_number,
            )

            print(
                f"[ERROR] Batch {batch_number}: {error_message}"
            )

            # Keep the workflow useful even if the LLM fails.
            # The fallback is built only from actual scraper fields.
            summary = build_fallback_batch_summary(
                batch=batch,
                start_index=start_index,
            )

        if not summary.strip():
            # A final guard: even if scraped descriptions are missing,
            # report the available titles instead of creating a blank
            # batch section.
            status = "fallback"
            summary = "\n".join(
                f"### Job {start_index + offset}: "
                f"{job.get('title') or 'Title not available'}\n\n"
                "Description not available."
                for offset, job in enumerate(batch)
            )

        batch_summaries.append(summary)

        result_record = {
            "batch_number": batch_number,
            "job_count": len(batch),
            "status": status,
            "summary": summary,
            "error": error_message,
        }
        batch_results.append(result_record)

        print(
            f"[GRAPH] Batch {batch_number} completed. "
            f"Status: {status}. "
            f"Summary length: {len(summary)} characters."
        )

        emit_progress(
            {
                "event": "batch_completed",
                "batch_number": batch_number,
                "total_batches": total_batches,
                "job_count": len(batch),
                "status": status,
                "summary": summary,
                "error": error_message,
            }
        )

    return {
        "batch_summaries": batch_summaries,
        "batch_results": batch_results,
    }


# ---------------------------------------------------------------------
# 8. NODE: BUILD FINAL RESPONSE
# ---------------------------------------------------------------------

async def build_response(
    state: JobSearchState,
) -> dict[str, Any]:
    total_jobs = state.get("total_jobs", 0)
    request = state.get("search_request", {})
    batch_results = state.get("batch_results", [])

    if total_jobs == 0:
        final_answer = "\n".join(
            [
                "# Job Search Results",
                "",
                "No matching job listings were found.",
                "",
                f"**Role:** {request.get('role', 'Not specified')}",
                f"**Location:** {request.get('location', 'Not specified')}",
                f"**Skills:** {request.get('required_skill') or 'Not specified'}",
                "",
                "Try a different role, location, or skill filter.",
            ]
        )

        return {"final_answer": final_answer}

    successful_batches = sum(
        1 for result in batch_results
        if result.get("status") == "success"
    )

    fallback_batches = sum(
        1 for result in batch_results
        if result.get("status") == "fallback"
    )

    response_parts = [
        "# Job Search Results",
        "",
        f"**Role:** {request.get('role', 'Not specified')}",
        f"**Location:** {request.get('location', 'Not specified')}",
        f"**Skills:** {request.get('required_skill') or 'Not specified'}",
        f"**Employment type:** {request.get('employment_type', 'Not specified')}",
        f"**Jobs retrieved:** {total_jobs}",
        f"**Batches processed:** {len(batch_results)}",
        "",
    ]

    for result in batch_results:
        batch_number = result["batch_number"]
        summary = result.get("summary", "").strip()
        status = result.get("status", "unknown")

        response_parts.extend(
            [
                f"## Batch {batch_number}",
                "",
                f"*Processing status: {status}*",
                "",
                summary or "No summary was available.",
                "",
            ]
        )

    response_parts.extend(
        [
            "---",
            "",
            "## Processing details",
            "",
            f"- Successful LLM batches: {successful_batches}",
            f"- Fallback batches: {fallback_batches}",
            f"- Total jobs retrieved: {total_jobs}",
            "",
            "Complete scraped job records are retained in "
            "`data/scraped_jobs.json` by the existing scraper/tool.",
        ]
    )

    final_answer = "\n".join(response_parts)

    print("\n[GRAPH] Final response assembled.")

    return {"final_answer": final_answer}


# ---------------------------------------------------------------------
# 9. BUILD LANGGRAPH WORKFLOW
# ---------------------------------------------------------------------

def build_job_search_graph():
    workflow = StateGraph(JobSearchState)

    workflow.add_node("understand_request", understand_request)
    workflow.add_node("search_jobs", search_jobs_node)
    workflow.add_node("prepare_batches", prepare_batches)
    workflow.add_node("summarize_batches", summarize_batches)
    workflow.add_node("build_response", build_response)

    workflow.add_edge(START, "understand_request")
    workflow.add_edge("understand_request", "search_jobs")
    workflow.add_edge("search_jobs", "prepare_batches")
    workflow.add_edge("prepare_batches", "summarize_batches")
    workflow.add_edge("summarize_batches", "build_response")
    workflow.add_edge("build_response", END)

    return workflow.compile()


# Compile once and reuse.
job_search_graph = build_job_search_graph()


# ---------------------------------------------------------------------
# 10. PUBLIC INVOCATION FUNCTION
# ---------------------------------------------------------------------

async def run_job_search_graph(query: str) -> dict[str, Any]:
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    return await job_search_graph.ainvoke(
        {"query": query.strip()}
    )


# ---------------------------------------------------------------------
# 11. STREAMING INVOCATION FUNCTION
# ---------------------------------------------------------------------

async def stream_job_search_graph(query: str):
    """
    Yield LangGraph node updates and custom batch-completed events.

    Consumers should inspect:
        event["mode"] == "custom"
        event["data"]["event"] == "batch_completed"

    This streams progress/results to the calling application. It does
    not automatically create separate messages in a chat interface.
    """
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    async for mode, chunk in job_search_graph.astream(
        {"query": query.strip()},
        stream_mode=["updates", "custom"],
    ):
        yield {
            "mode": mode,
            "data": chunk,
        }
