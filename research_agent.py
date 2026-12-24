"""The AI research agent: one agent, one task, one search tool."""
import os
from datetime import date

# Turn off CrewAI's telemetry and tracing (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS

MODEL = "groq/openai/gpt-oss-120b"  # "groq/" tells CrewAI which provider to use


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=4)
    except Exception as error:
        return f"Search failed: {error}"
    if not results:
        return "No results found."
    # Keep snippets short so we stay inside Groq's free token limit
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    llm = LLM(
        model=MODEL,
        api_key=api_key,
        temperature=0.3,
        max_tokens=2200,  # smaller replies hit the free limit less often
        reasoning_effort="low",
    )

    researcher = Agent(
        role="AI Research Analyst",
        goal="Research a topic on the web and write an accurate, clear report",
        backstory=(
            "You are a careful researcher. You only state facts supported by "
            "your search results and you never invent sources."
        ),
        tools=[web_search],
        llm=llm,
        max_iter=4,     # limits the think -> search loop
        max_rpm=8,      # stays under Groq's free requests-per-minute limit
        verbose=True,   # shows the agent's steps in the Streamlit Cloud logs
    )

    task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Use web_search at most 2 times, then write the report."
        ),
        expected_output=(
            "A Markdown report of 500-700 words with these sections: Title, "
            "Introduction, Key Findings, Challenges, Conclusion, and Sources "
            "(only URLs that appeared in the search results)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task], process=Process.sequential)
    result = crew.kickoff(inputs={"topic": topic, "today": date.today().isoformat()})
    return result.raw
