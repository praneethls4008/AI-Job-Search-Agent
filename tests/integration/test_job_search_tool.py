import pytest

from app.tools.job_search_tool import search_jobs


@pytest.mark.asyncio
async def test_search_jobs_tool():

    result = await search_jobs.ainvoke({
        "role": "SDET",
        "location": "Hyderabad",
        "required_skill": "Playwright",
        "date_posted": "month",
        "employment_type": "FULLTIME",
        "remote_only": False,
        "target_jobs": 15,
    })

    assert isinstance(result, list)

    if result and result[0].get("status") == "no_results":
        print(result[0]["message"])
    elif result and result[0].get("status") == "error":
        pytest.fail(result[0]["message"])
    else:
        print(f"Retrieved {len(result)} jobs")
        assert len(result) <= 15