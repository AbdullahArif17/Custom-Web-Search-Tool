from agents import Agent, Runner, ModelSettings, OpenAIChatCompletionsModel, set_tracing_disabled
from openai import AsyncOpenAI
from tavily import TavilyClient
from agents import function_tool
from pydantic import BaseModel
import os
from dotenv import load_dotenv

set_tracing_disabled(True)
load_dotenv(override=True)

gemini_client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_PATH"),
)

model = OpenAIChatCompletionsModel(
    openai_client=gemini_client,
    model=os.getenv("GEMINI_MODEL_NAME"),
)

class SearchResult(BaseModel):
    title: str
    content: str
    url: str

class SearchOutput(BaseModel):
    query: str
    results: list[SearchResult]

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@function_tool(is_enabled=lambda ctx, agent: True)
def tavily_search(query: str) -> SearchOutput:
    """
    Perform a web search via Tavily.
    """
    resp = tavily.search(query)
    return SearchOutput(
        query=query,
        results=[
            SearchResult(
                title=r.get("title"),
                content=r.get("content"),
                url=r.get("url")
            ) for r in resp.get("results", [])
        ]
    )


agent = Agent(
  name="SearchBot",
  instructions="You have access to a web search tool. Answer questions using the tool when needed.",
  tools=[tavily_search],
  model_settings=ModelSettings(tool_choice="auto"),
  model=model
)

def run_queries():
    queries = [
            "Who won the 2024 Olympics men's 100m?",
            "What is the capital of France?",
            "What is the capital of Germany?",
            "What is the capital of Italy?",
            "What is the capital of Spain?",
            "What is the capital of Portugal?",
            "What is the capital of Greece?",
        ]

    for query in queries:
        print("User:", query)
        response = Runner.run_sync(agent, input=query)
        print("Bot:", response.final_output)

if __name__ == "__main__":
    run_queries()