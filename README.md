# AI Chat (Python Backend)

Multi-provider streaming chat app (OpenAI, Anthropic, Gemini) powered by Flask + Gunicorn.

## Environment Variables

Configure at least one provider API key (see `.env.example`):

- `OPENAI_API_KEY` (optional `OPENAI_MODEL`, default `gpt-4o-mini`)
- `ANTHROPIC_API_KEY` (optional `ANTHROPIC_MODEL`, default `claude-sonnet-5-5`)
- `GEMINI_API_KEY` (optional `GEMINI_MODEL`, default `gemini-3.8-flash`)
- `PORT` (default `3000`; set automatically by most hosting providers)

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add at least one API key to .env
python app.py
```

Then open `http://localhost:3000`.

## Deploy on Render (Python Web Service)

Push this repository to GitHub and configure your Render Web Service with:

- **Runtime:** `Python 3`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app --workers 2 --threads 8 --timeout 120`
- **Environment Variables:** Add at least one API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`).
