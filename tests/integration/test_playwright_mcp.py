
import pytest

from app.agents.playwright_mcp_agent import (
    run_playwright_browser_agent,
)


@pytest.mark.asyncio
async def test_playwright_mcp_browser_navigation():

    query = """
    Use Playwright MCP to perform the following browser task:

    1. Navigate to:
       https://demo.playwright.dev/todomvc

    2. Inspect the page using the browser tools.

    3. Identify the main heading.

    4. Report the heading and the page URL.

    Do not guess. Use the actual browser page.
    """

    result = await run_playwright_browser_agent(query)

    print("\nPLAYWRIGHT MCP RESULT:\n")
    print(result)

    assert result
    assert "todo" in result.lower()
