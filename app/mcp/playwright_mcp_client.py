  
"""
playwright_mcp_client.py
========================

Connects the AI Job Search Agent to Microsoft's Playwright MCP server.

Uses a long-lived MCP session during each browser-agent invocation so
the browser state is maintained across navigation and interaction tools.
"""

import logging
import os

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

logger = logging.getLogger(__name__)


def get_playwright_mcp_client() -> MultiServerMCPClient:
    """
    Create the Playwright MCP client.

    Windows:
        Launch npx through cmd /c.

    Other operating systems:
        Launch npx directly.
    """

    if os.name == "nt":
        command = "cmd"
        args = [
            "/c",
            "npx",
            "-y",
            "@playwright/mcp@latest",
            "--headless",
        ]
    else:
        command = "npx"
        args = [
            "-y",
            "@playwright/mcp@latest",
            "--headless",
        ]

    connections = {
        "playwright": {
            "transport": "stdio",
            "command": command,
            "args": args,
        }
    }

    return MultiServerMCPClient(
        connections=connections,
        tool_name_prefix=True,
        handle_tool_errors=True,
    )


async def get_playwright_tools(session):
    """
    Load Playwright MCP tools using an already initialized session.
    """

    tools = await load_mcp_tools(session)

    logger.info(
        "Loaded %s Playwright MCP tools",
        len(tools),
    )

    for tool in tools:
        logger.info("Playwright MCP tool: %s", tool.name)

    return tools
