
from typing import Literal

from langchain_core.tools import tool

from app.scrappers.google_scrap import search_google_jobs


def compact_job_result(job: dict) -> dict:
    """
    Reduce job data before sending it to the LLM.

    Full descriptions remain available in the JSON file.
    """

    description = job.get("description", "")

    return {
        "title": job.get("title", "Unknown"),
        "google_share_url": job.get("google_share_url", ""),
        "apply_links": job.get("apply_links", [])[:2],
        "description": description[:400],
    }


@tool
async def search_jobs(
    role: str,
    location: str,
    required_skill: str = "",
    date_posted: Literal[
        "today", "3days", "week", "month"
    ] | None = None,
    employment_type: Literal[
        "FULLTIME", "PARTTIME", "CONTRACTOR", "INTERN"
    ] | None = None,
    remote_only: bool = False,
    target_jobs: int = 15,
) -> list[dict]:
    """
    Search Google Jobs using Playwright.

    Returns compact job listings to the LLM.
    Full job descriptions are stored separately.

    Returns available results even when fewer than
    target_jobs are found.
    """

    role = role.strip() if role else ""
    location = location.strip() if location else ""
    required_skill = required_skill.strip() if required_skill else ""

    if not role:
        return [{
            "status": "error",
            "message": "Job role cannot be empty."
        }]

    if not location:
        return [{
            "status": "error",
            "message": "Job location cannot be empty."
        }]

    if not 1 <= target_jobs <= 50:
        return [{
            "status": "error",
            "message": "target_jobs must be between 1 and 50."
        }]

    try:

        print(
            f"\nSearching Google Jobs:"
            f"\nRole: {role}"
            f"\nLocation: {location}"
            f"\nSkill: {required_skill or 'Any'}"
            f"\nMaximum jobs: {target_jobs}"
        )

        # Retrieve complete job data
        jobs = await search_google_jobs(
            job_title=role,
            location=location,
            skills=required_skill or None,
            date_posted=date_posted,
            employment_type=employment_type,
            remote_only=remote_only,
            gl="in",
            hl="en",
            target_jobs=target_jobs,
            headless=False,
            output_file="data/scraped_jobs.json",
        )

        if not jobs:
            return [{
                "status": "no_results",
                "message": (
                    f"No job listings could be retrieved "
                    f"for {role} in {location}."
                ),
                "total_results": 0,
            }]

        # Return compact results to the LLM
        compact_results = [
            compact_job_result(job)
            for job in jobs
        ]

        print(
            f"\nRetrieved {len(compact_results)} jobs. "
            f"Sending compact results to the agent."
        )

        return compact_results

    except Exception as error:

        print(f"Job search error: {error}")

        return [{
            "status": "error",
            "message": (
                "Unable to complete the job search. "
                "Please try again later."
            ),
            "total_results": 0,
        }]
