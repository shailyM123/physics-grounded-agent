# Physics-Grounded Agent

An AI agent that **cannot guess physics answers**. When you ask it a
numeric question about a mass-spring-damper (damped oscillator) system, it
doesn't compute the answer itself — it calls a Physics-Informed Neural
Network (PINN) as a tool, verifies that PINN's answer against the actual
governing equation (and against the exact analytical solution when
available), and only then explains the result to you — including how
confident it is.

This is the "grounded AI agent" pattern: LLM for reasoning and language,
real computation for numbers, verification before trusting either.

---

## 1. What's in this folder

```
physics-agent/
├── pinn_solver.py     ← trains the PINN, the "physics engine"
├── verify.py           ← checks PINN answers against real physics + math
├── agent.py             ← the Claude-powered agent with tool-calling
├── eval.py               ← evaluation script: agent vs plain LLM accuracy
├── app.py                 ← FastAPI backend (chat API + queue + metrics)
├── static/
│   └── index.html          ← chat frontend
├── requirements.txt         ← Python packages needed
├── Dockerfile                 ← container packaging for deployment
├── .env.example                 ← template for your API key
└── .gitignore
```

---

## 2. Get an Anthropic API key (needed before anything runs)

1. Go to https://console.anthropic.com and sign up
2. Go to **API Keys** → **Create Key**
3. Copy the key (starts with `sk-ant-...`) — you get some free credits to start

**Never commit this key to GitHub.** That's exactly why `.env` is in
`.gitignore` — so it never gets uploaded by accident.

---

## 3. Run it on your laptop

### 3.1 — Install Python 3.10+
```bash
python3 --version
```
If missing: https://www.python.org/downloads/

### 3.2 — Open a terminal in this folder
```bash
cd path/to/physics-agent
```

### 3.3 — Create a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3.4 — Install dependencies
```bash
pip install -r requirements.txt
```

### 3.5 — Set your API key
```bash
cp .env.example .env
```
Open `.env` in any text editor and paste your real key in place of
`your_api_key_here`.

Then, before running the server, load it into your terminal session:
```bash
export $(cat .env | xargs)          # Mac/Linux
# On Windows (PowerShell):
# Get-Content .env | ForEach-Object { $parts = $_ -split '=', 2; [System.Environment]::SetEnvironmentVariable($parts[0], $parts[1]) }
```

### 3.6 — Run the server
```bash
uvicorn app:app --reload
```

### 3.7 — Open it
Go to **http://127.0.0.1:8000** and try the example question in the UI.
The first response takes ~5-10 seconds (the PINN trains fresh for each new
question — this is called out as a known limitation below).

### 3.8 — Run the evaluation script (optional but recommended for your resume)
```bash
python eval.py
```
This prints a report comparing the PINN-grounded agent's accuracy against
a plain LLM guessing with no tool — you'll likely see the plain LLM is
noticeably less accurate on the numeric answer. Save this output; it's a
genuinely good thing to screenshot for your resume/portfolio.

---

## 4. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: physics-grounded agent"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/physics-grounded-agent.git
git push -u origin main
```
(Create the empty repo first at https://github.com/new — same as before,
don't check "Add a README".)

**Double-check `.env` is NOT in your repo** after pushing — if you see it
on GitHub, immediately revoke that API key in the Anthropic console and
generate a new one, then fix `.gitignore`.

---

## 5. Deploy live (Render.com)

1. https://render.com → sign up with GitHub
2. **New +** → **Web Service** → select your repo
3. Render auto-detects the Dockerfile
4. **Important:** Under "Environment Variables", add:
   - Key: `ANTHROPIC_API_KEY`
   - Value: your real key
   (This is how you give it the key without ever putting it in your code or GitHub.)
5. Instance type: Free → **Create Web Service**
6. Wait ~5-10 minutes for the build
7. You get a live URL like `https://physics-grounded-agent.onrender.com`

---

## 6. What to put on your resume

```
Physics-Grounded Reasoning Agent | Personal Project
- Built an AI agent using Claude's tool-calling API that solves damped
  oscillator physics problems via a self-trained Physics-Informed Neural
  Network (PINN), rather than relying on the LLM's own numeric guesses.
- Implemented an independent verification layer that checks PINN outputs
  against the governing differential equation (residual analysis) and
  exact analytical solutions, producing a confidence verdict shown to the
  user — directly addressing LLM hallucination in numeric domains.
- Built an evaluation harness comparing the grounded agent's accuracy
  against a plain LLM baseline with no tool access, quantifying the
  reliability improvement.
- Full-stack deployment: FastAPI backend with a queued request pipeline
  and live metrics, containerized with Docker, deployed to production.
- Link: https://physics-grounded-agent.onrender.com
- Code: https://github.com/YOUR_USERNAME/physics-grounded-agent
```

This connects directly to your PINN summer project — it's not a random
new topic, it's you taking research you already did and turning it into a
deployed product. That continuity is what interviewers actually notice.

---

## 7. Honest limitations (be ready to discuss these — good interviewers ask)

- **Retrains per request.** Right now every question trains a brand-new
  PINN from scratch (~5 seconds). A production version would train ONE
  general model that takes (m, c, k, x0, v0) as extra inputs so it never
  needs to retrain — this is called a "parametric PINN." Mentioning that
  you know this limitation and the fix is itself a strong interview answer.
- **Single physics domain.** Only handles the damped oscillator equation.
  Extending to more equations (projectile motion with drag, heat
  conduction, beam deflection — the last one ties to your InfraScan
  project) is straightforward: add a new `train_pinn_X` function and a new
  tool entry in `agent.py`.
- **In-memory queue, not Redis.** Fine for a portfolio project; a real
  system would use Redis/Celery so multiple server instances share the
  queue.
- **No persistent conversation memory** — each message is treated fresh.
  Adding multi-turn memory (storing message history) is a natural next
  feature.

---

## 8. Real next steps if you want to keep pushing this further

These are genuinely substantial additions — expect days/weeks each, not
hours. Listed roughly in order of impact for a resume:

1. **Parametric PINN** — train once, works for any (m,c,k) instantly
   instead of retraining per query. Biggest "production-grade" upgrade.
2. **Second physics domain** — e.g. beam deflection (ties to your
   InfraScan project) or projectile motion with drag — proves the agent
   pattern generalizes, not a one-trick demo.
3. **Self-correction loop** — if verification comes back `low_confidence`,
   have the agent automatically retrain with more epochs or a different
   architecture before answering, instead of just warning the user.
4. **RAG layer** — index physics textbook formulas so the agent can pull
   relevant background context for other problems it doesn't have a PINN
   tool for.
5. **Multi-turn memory + Redis queue** — real conversation history,
   production-grade request handling.
6. **Proper monitoring** — Prometheus + Grafana instead of the simple
   `/metrics` endpoint.

Even step 1 alone, done well and explained clearly, would make this a
genuinely standout project — not because it's flashy, but because it shows
you understand a real, hard, current problem in AI (hallucination) and
solved a piece of it with actual engineering, not just a wrapper around
an API.
