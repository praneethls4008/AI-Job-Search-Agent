
import asyncio

from app.llm.ollama_client import get_llm


async def main():

    llm = get_llm()

    response = await llm.ainvoke(
        "Reply with exactly: OLLAMA_TEST_SUCCESS"
    )

    print("\n========== OLLAMA DIAGNOSTICS ==========")

    print("Response type:", type(response).__name__)

    print("Content:", repr(response.content))

    print(
        "Content length:",
        len(response.content)
        if isinstance(response.content, str)
        else "Not a string",
    )

    print("\nResponse metadata:")
    print(response.response_metadata)

    print("\nUsage metadata:")
    print(response.usage_metadata)

    print("\nAdditional metadata keys:")
    print(list(response.additional_kwargs.keys()))

    reasoning = response.additional_kwargs.get(
        "reasoning_content"
    )

    print(
        "Reasoning content length:",
        len(reasoning) if isinstance(reasoning, str) else 0,
    )

    print("\n========================================")

    if response.content and str(response.content).strip():
        print("SUCCESS: Ollama generated a final answer.")
    else:
        print("FAILURE: Ollama returned empty final content.")


if __name__ == "__main__":
    asyncio.run(main())
