
import pytest

from app.graphs.job_search_graph import run_job_search_graph


@pytest.mark.asyncio
async def test_job_search_graph():

    query = (
        "Find SDET jobs in Hyderabad "
        "requiring Playwright. "
        "Show me 9 available job listings."
    )

    result = await run_job_search_graph(query)

    assert result is not None

    assert result["total_jobs"] >= 0

    assert isinstance(result["jobs"], list)

    assert isinstance(
        result["batch_summaries"],
        list,
    )

    assert isinstance(
        result["final_answer"],
        str,
    )

    if result["total_jobs"] > 0:

        expected_batches = (
            result["total_jobs"] + 2
        ) // 3

        assert len(result["batch_summaries"]) == expected_batches

    print("\nFINAL RESPONSE:")
    print(result["final_answer"])
