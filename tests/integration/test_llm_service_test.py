import pytest
from app.llm.ollama_client import get_llm

@pytest.mark.integration  # Optional: remove this line if you don't need custom tags
def test_llm():
    llm = get_llm()

    response = llm.invoke(
        "Explain what an SDET does"
    )

    print(response)

    # Assertions verify the test actually succeeded
    assert response is not None
    assert len(str(response).strip()) > 0
