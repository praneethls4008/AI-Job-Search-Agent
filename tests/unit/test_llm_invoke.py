import pytest

from app.llm.ollama_client import get_llm

@pytest.mark.integration
def test_llm():
    llm = get_llm()

    response = llm.invoke(
        "Explain what an SDET does"
    )

    print(response)