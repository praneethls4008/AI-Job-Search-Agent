from langchain_ollama import ChatOllama

def get_llm():
    llm = ChatOllama(
        model="qwen3.5:2b",
        base_url="http://127.0.0.1:11434",
        temperature=0,
    )
    return llm

def test_llm():
    llm = get_llm()

    response = llm.invoke(
        "Explain what an SDET does"
    )

    print(response)