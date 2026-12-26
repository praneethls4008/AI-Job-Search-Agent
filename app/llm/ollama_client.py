from langchain_ollama import ChatOllama

def get_llm():
    llm = ChatOllama(
        model="qwen3.5:2b",
        base_url="http://127.0.0.1:11434",
        temperature=0,
        # Context window
        num_ctx=8192,

        # Limit generated output
        num_predict=512,

        # Disable thinking and request a direct final answer
        reasoning=False,
    )
    return llm


import asyncio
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
