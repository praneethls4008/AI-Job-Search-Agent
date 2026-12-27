from langchain_core.messages import AIMessage

from app.graphs.job_search_graph import (
    normalize_mcp_result,
)


def test_normalize_string_result():

    result = normalize_mcp_result("Job title: SDET")

    assert result == "Job title: SDET"


def test_normalize_ai_message():

    message = AIMessage(
        content="Job title: QA Engineer"
    )

    result = normalize_mcp_result(message)

    assert result == "Job title: QA Engineer"


def test_normalize_dictionary():

    result = normalize_mcp_result({
        "text": "Company: ABC"
    })

    assert result == "Company: ABC"


def test_normalize_empty_result():

    result = normalize_mcp_result(None)

    assert result == ""