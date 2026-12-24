# AI Research Agent

A single CrewAI agent that searches DuckDuckGo and writes a report using
`openai/gpt-oss-120b` on Groq.

## Deploy on Streamlit Community Cloud
1. Create an app from this repo with `app.py` as the main file.
2. In Advanced settings choose Python 3.12.
3. Add this to Secrets: `GROQ_API_KEY = "your_key_here"`
