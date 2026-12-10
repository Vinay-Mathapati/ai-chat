# AI Chat

Multi-provider streaming chat app (OpenAI, Anthropic, Gemini) served by Express.

## Environment Variables

Configure at least one provider API key (see `.env.example`):

- `OPENAI_API_KEY` (optional `OPENAI_MODEL`, default `gpt-4o-mini`)
- `ANTHROPIC_API_KEY` (optional `ANTHROPIC_MODEL`, default `claude-sonnet-4-5`)
- `GEMINI_API_KEY` (optional `GEMINI_MODEL`, default `gemini-2.0-flash`)
- `PORT` (default `3000`; set automatically by most hosting providers)

## Run Locally

```bash
cp .env.example .env
# Add at least one API key to .env
npm install
npm start
```

## Deploy via Git

Push this repository to GitHub/GitLab and connect it to any Node.js host (such as Render, Railway, Fly.io, or Google Cloud Run):

- **Runtime:** Node.js 18+
- **Build Command:** `npm install`
- **Start Command:** `npm start`
- **Environment Variables:** Add the API key(s) listed above in your host's dashboard.
