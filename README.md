
# AI Research Agent

A single CrewAI agent that searches the web (DuckDuckGo, via `ddgs`) and writes a
report on your topic. UI: Streamlit. LLM: `openai/gpt-oss-120b` on Groq.

## Deploy
1. Get a free API key at https://console.groq.com/keys
2. On https://share.streamlit.io create an app from this repo, main file `app.py`.
3. Under Advanced settings choose Python 3.12 and add the secret:
   `GROQ_API_KEY = "your-key"`
4. Click Deploy.

Never commit your API key to GitHub.
