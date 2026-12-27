
"""
playwright_mcp_agent.py
=======================

Browser automation agent powered by:
- Ollama Qwen 3.5:2B
- LangChain
- Microsoft Playwright MCP
- MCP tools
"""

import logging

from langchain.agents import create_agent

from app.llm.ollama_client import get_llm
from app.mcp.playwright_mcp_client import (
    get_playwright_mcp_client,
    get_playwright_tools,
)

logger = logging.getLogger(__name__)


PLAYWRIGHT_SYSTEM_PROMPT = """
You are a browser automation agent for an AI Job Search application.

Your responsibility is to interact with websites using Playwright MCP tools.

RULES:

1. Use browser navigation tools to open websites.
2. Inspect the page before interacting with elements.
3. Use accessibility snapshots to identify page elements.
4. Use the appropriate browser interaction tools.
5. Do not invent website content or job information.
6. Extract only information visible on the website.
7. Preserve original URLs.
8. If information is unavailable, return null or state that it is unavailable.
9. Do not submit job applications.
10. Do not enter credentials or personal information.
11. Do not bypass CAPTCHAs, authentication, paywalls, or access controls.

For job research, extract:
- Job title
- Company name
- Location
- Experience requirement
- Technical skills
- Employment type
- Job description
- Application URL

Return a clear and structured response.
"""


async def run_playwright_browser_agent(query: str) -> str:
    """
    Execute a browser task using Playwright MCP.

    The MCP session stays active during the entire agent invocation.
    """

    logger.info("Starting Playwright MCP browser agent")

    client = get_playwright_mcp_client()

    async with client.session("playwright") as session:

        tools = await get_playwright_tools(session)

        if not tools:
            raise RuntimeError(
                "Playwright MCP server returned no tools."
            )

        logger.info(
            "Available Playwright MCP tools: %s",
            [tool.name for tool in tools],
        )

        llm = get_llm()

        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=PLAYWRIGHT_SYSTEM_PROMPT,
        )

        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query,
                    }
                ]
            }
        )

        messages = result.get("messages", [])

        if not messages:
            raise RuntimeError(
                "Playwright MCP agent returned no messages."
            )

        final_message = messages[-1]

        content = final_message.content

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            return "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
            ).strip()

        return str(content)
