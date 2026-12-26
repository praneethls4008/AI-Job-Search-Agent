
import pytest

from app.agents.job_search_agent import run_job_search


@pytest.mark.asyncio
async def test_job_search_agent():

    query = (
        "Find SDET jobs in Hyderabad "
        "requiring Playwright. "
        "Show me the available job listings."
    )

    # Execute the agent
    result = await run_job_search(query)

    # 1. Validate agent response
    assert result is not None
    assert isinstance(result, dict)
    assert "messages" in result

    messages = result["messages"]

    assert len(messages) > 0

    # 2. Inspect tool execution
    tool_calls = []

    for message in messages:
        if hasattr(message, "tool_calls"):
            tool_calls.extend(message.tool_calls)

    print("\n========== AGENT EXECUTION ==========")

    for call in tool_calls:
        print("Tool:", call["name"])
        print("Arguments:", call["args"])

    # 3. Verify search_jobs was called
    assert any(
        call["name"] == "search_jobs"
        for call in tool_calls
    ), "Agent did not invoke search_jobs tool"

    # 4. Validate final response
    final_message = messages[-1]

    assert final_message.content is not None
    assert len(final_message.content.strip()) > 0

    print("\n========== AGENT RESPONSE ==========")
    print(final_message.content)

    print("\n========== TEST RESULT ==========")
    print("Agent executed successfully.")
