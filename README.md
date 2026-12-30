# Resume Tailoring Agent (LangGraph)

LangGraph agent that rewrites your resume against a job posting so it screens better — without inventing experience.

Includes a **real tool-calling research agent** (model ⇄ tools loop), a **Streamlit chat UI**, and **Render** deployment config.

## What it does

```
research_inputs  (tool-calling ReAct agent)
  tools: parse_resume | read_job_posting | evidence_check
        ↓
analyze job posting (skills, keywords, responsibilities)
        ↓
gap analysis (matches, misses, positioning)
        ↓
tailor resume  ⇄  quality review: LLM reviewer + deterministic truth checks
        ↓         (max 2 revision loops)
export PDF, Word and plain text
```

**Truth rules baked in:** the agent may rephrase, reorder, and emphasize what’s already on your resume. It will not fabricate jobs, metrics, tools, or credentials. `evidence_check` is a deterministic overlap tool (not another LLM).

**Truth checks that don't trust the LLM** (`guardrails.py`): after every draft, code compares it with the original resume and flags numbers, skills and employers that aren't there. A flagged draft goes back for revision even if the LLM reviewer approved it. Anything still unresolved is shown to the user instead of being hidden. The checks are word-based, so they can miss subtle exaggeration; always read the result.

**Contact details are never rewritten:** the name and contact lines are copied straight from the original resume.

## Demo mode

Without an API key, the chat app runs a demo on a sample resume and job. Gemini's answers are prepared in advance and labelled that way; the evidence checks, truth checks, revision loop and exports run for real. The first draft contains two invented claims, so you can watch the truth checks catch them and send it back.

```bash
pip install -e .
streamlit run streamlit_app.py
```

Set `DEMO_MODE=true` to force the demo even when a key is present, for example on a public site where you don't want API costs.

## Setup

```bash
git clone https://github.com/gaolihao/Resume-Tailoring-Agent.git
cd Resume-Tailoring-Agent
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

pip install -e .
cp .env.example .env   # then set GOOGLE_API_KEY
```

Get a Gemini key from [Google AI Studio](https://aistudio.google.com/apikey).

## Chat UI (local)

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501

1. Attach your resume in the chat (PDF, DOCX, or TXT), or click **Use sample resume**
2. Paste the job description or a link to the posting, or click **Use sample job**
3. Watch the agent work step by step: each step gets its own chat message, with animated dots while it runs and a short summary of what it found when it finishes (evidence checks, match score, changes made, review result)
4. Download the result as **PDF**, **Word** or **Text**, or click **Preview tailored resume** to read it with the list of changes

## CLI

```bash
# Resume + job description file
resume-agent examples/sample_resume.txt --job examples/sample_job.txt

# Resume + job posting URL
resume-agent examples/sample_resume.txt --job-url "https://example.com/jobs/123"

# Or paste the posting inline
resume-agent path/to/resume.docx --job-text "We are hiring a Senior Backend Engineer..."
```

Also:

```bash
python -m resume_agent examples/sample_resume.txt --job examples/sample_job.txt
```

Output: `resume_<role>.pdf`, `.docx` and `.txt` in the `output` folder.

## Deploy on Render

To deploy your own instance:

1. Push this repo to GitHub
2. [Render Dashboard](https://dashboard.render.com) → **New** → **Blueprint** → connect repo  
   (uses `render.yaml` in the repo root)
3. Set **`GOOGLE_API_KEY`** in the service environment variables
4. Deploy — Render runs:
   ```bash
   pip install -e .
   streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0
   ```

**Manual deploy (without Blueprint):**

| Setting | Value |
|---------|--------|
| Runtime | Python 3 |
| Build | `pip install -e .` |
| Start | `streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true` |
| Env | `GOOGLE_API_KEY` = your Gemini key |

Free tier sleeps after inactivity; first load may take ~30s.

## Tool-calling research agent

The first graph node is a ReAct subgraph:

1. LLM decides which tools to call (`bind_tools`)
2. `ToolNode` executes them
3. Results return as `ToolMessage`s
4. Loop until the model stops requesting tools

| Tool | Purpose |
|------|---------|
| `parse_resume` | Extract text from PDF/DOCX/TXT |
| `read_job_posting` | Return the pasted posting, or download and clean the linked page |
| `evidence_check` | Heuristic claim-vs-resume support check |

### Security

- Tools are built per run and bound to one resume and one posting. The model can't pass a file path or URL, so instructions hidden in a posting can't make it read other files.
- Links to private or local addresses are refused, including after a redirect.
- Each visitor gets a separate upload folder. Folders older than 6 hours are deleted when a new visitor uploads or runs a job.

## Supported resume formats

| Format | Support |
|--------|---------|
| `.pdf` | Yes (`pymupdf`, falls back to `pypdf`) |
| `.docx` | Yes (`python-docx`) |
| `.txt` / `.md` | Yes |
| `.doc` (legacy) | Convert to `.docx` or `.pdf` first |

## Configuration

| Variable | Purpose |
|----------|---------|
| `GOOGLE_API_KEY` | Required (Gemini / Google AI Studio key) |
| `GEMINI_API_KEY` | Optional alias for the same key |
| `GEMINI_MODEL` | Default `gemini-3.5-flash-lite` |
| `DEMO_MODE` | `true` runs the sample demo with prepared answers |
| `GEMINI_THINKING_LEVEL` | `minimal` (default), `low`, `medium`, or `high` |

## Project layout

```
streamlit_app.py     # Chat UI (local + Render)
render.yaml          # Render Blueprint
src/resume_agent/
  graph.py           # Outer StateGraph wiring
  streaming.py       # Step-by-step runner + per-step feedback for the chat UI
  research_agent.py  # Tool-calling ReAct subgraph
  tools.py           # parse_resume, read_job_posting, evidence_check
  guardrails.py      # Deterministic truth checks and keyword coverage
  demo.py            # Prepared answers for demo mode
  header.py          # Copies the name and contact lines
  nodes.py           # research → analyze → gap → tailor → review → export
  models.py          # structured LLM outputs
  parsers/           # PDF / DOCX / text extraction
  writers/           # PDF, Word and plain-text export
  cli.py             # Typer CLI
tests/               # Run without an API key
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

A fake model stands in for Gemini, so the tests need no API key. They cover the full run, the chat UI, the truth checks and the link safety rules. GitHub Actions runs them on every push.

## Notes

- Best results when the source resume already has real overlap with the role.
- Always review the tailored file before submitting — especially numbers and titles.
- Keyword stuffing is intentionally discouraged by the quality-review node.
- On a public Render deploy, consider rate limits or a demo-only mode to control API cost.

