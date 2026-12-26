import pytest

from app.agents.dummy_job_search_agent import run_job_search


@pytest.mark.asyncio
async def test_job_search_agent():

    response = await run_job_search(
        "Find SDET jobs in Hyderabad requiring Playwright"
    )

    assert response is not None
    assert "messages" in response
    assert len(response["messages"]) > 0

    final_message = response["messages"][-1]

    assert final_message.content is not None
    assert len(final_message.content) > 0

    print("\nAgent response:")
    print(final_message.content)