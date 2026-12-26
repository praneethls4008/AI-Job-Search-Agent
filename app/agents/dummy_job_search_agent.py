from langchain.agents import create_agent

from app.llm.ollama_client import get_llm

from app.tools.dummy_job_search_tool import search_jobs

llm = get_llm()

tools = [
    search_jobs
]

SYSTEM_PROMPT = """
You are an AI Job Search Assistant.

Your responsibility is to help users
find relevant job openings.

Rules:

1. Understand the user's job search request.
2. Use the search_jobs tool when job
   search information is required.
3. Do not invent job openings.
4. Do not invent company names.
5. Use only information returned by tools.
6. If no jobs are found, clearly state that.
7. Present results in a structured format.
8. Do not claim a job is remote unless
   the retrieved data confirms it.
"""

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

async def run_job_search(query: str):

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query
                }
            ]
        }
    )

    return result