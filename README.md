# 🧠 Celonis Mini Brand Brain

A RAG-powered brand knowledge assistant that grounds every answer in approved source material, cites its sources, and enforces Brand Constitution rules through a deterministic post-generation validation layer.

**Built for:** Celonis Interview Challenge — Task 3 (Mini Brand Brain / RAG Assistant)  
**Author:** Vianney Jerry Takou  
**Date:** June 2026

---

## Concept

The Mini Brand Brain is a governed AI knowledge system that turns scattered brand documents into a queryable, citation-backed assistant. Unlike generic AI chatbots that improvise and hallucinate brand messaging, the Brand Brain:

- **Retrieves** relevant content from approved brand documentation before generating any answer
- **Cites** every claim back to its source document and section
- **Enforces** a Brand Constitution — a set of non-negotiable rules that the AI cannot override
- **Validates** every answer with a deterministic post-generation check that flags (🟡) or blocks (🔴) rule violations — guardrails, not a gatekeeper
- **Declines** when retrieval finds no relevant material, instead of inventing an answer
- **Holds a conversation** — supports multi-turn follow-ups ("now make that shorter for a tweet") while re-retrieving fresh grounding on every turn
- **Rewrites context-dependent queries** — a fast pre-retrieval LLM step turns follow-ups into self-contained questions (using both sides of the conversation) so semantic search never sees ambiguous input

This follows the "Brand Brain" framework (Marzano Consulting): brand knowledge must be structured, governed, and queryable — not summarized into a prompt and forgotten.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Brand Knowledge Layer (5 source documents)             │
│  Voice & Tone │ Messaging │ Visual │ Positioning │ Const.│
└──────────────────────┬──────────────────────────────────┘
                       │ chunk + embed (OpenAI embeddings)
                       ▼
┌─────────────────────────────────────────────────────────┐
│  Vector Store (LangChain Chroma)                        │
│  Documents + source metadata, persisted locally         │
└──────────────────────▲──────────────────────────────────┘
                       │ top-k semantic retrieval
   user question ──► Query rewrite (fast LLM) ──► self-contained
   (+ chat history)   resolves "make that shorter"        search query
                       │ retrieved chunks
                       ▼
┌─────────────────────────────────────────────────────────┐
│  Grounded generation (OpenAI chat, LangChain LCEL)      │
│  Answer from sources only, with [Source N] citations    │
└──────────────────────┬──────────────────────────────────┘
                       │ generated answer
                       ▼
┌─────────────────────────────────────────────────────────┐
│  Brand Constitution validator (deterministic)           │
│  🟢 clean    🟡 flagged    🔴 blocked                     │
└──────────────────────┬──────────────────────────────────┘
                       ▼
        Cited answer + compliance banner
   (or "no relevant material" when retrieval is empty)
```

---

## Source Documents

| # | Document | Purpose |
|---|----------|---------|
| 1 | Brand Voice & Tone Guide | How Celonis speaks — principles, tone by context, approved/forbidden words |
| 2 | Messaging Framework | Positioning, value propositions, elevator pitches, audience-specific messaging |
| 3 | Visual Identity Guide | Logo rules, color palette, typography, presentation design rules |
| 4 | Product Positioning | What Celonis is/isn't, competitive positioning, platform architecture |
| 5 | Brand Constitution | 10 mandatory rules for AI-generated content — the governance layer |

These are mock documents created for this prototype. In production, they would be replaced with Celonis's actual internal brand documentation.

---

## Setup & Run

### Prerequisites
- Python 3.10+
- An OpenAI API key

### Installation

```bash
git clone <repo-url>
cd celonis-brand-brain

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure your API key
cp .env.example .env
# then edit .env and set OPENAI_API_KEY=sk-...
```

### Configuration

All settings live in [src/config.py](src/config.py) and are overridable through
the `.env` file. Defaults:

| Setting | Env var | Default |
|---------|---------|---------|
| Chat model | `CHAT_MODEL` | `gpt-4.1` |
| Query-rewrite model | `REWRITE_MODEL` | `gpt-4o-mini` |
| Embedding model | `EMBEDDING_MODEL` | `text-embedding-3-large` |
| Retrieved chunks | `TOP_K` | `5` |
| Min relevance to answer | `MIN_RELEVANCE` | `0.2` |
| Chunk size / overlap | `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` |

> **Note:** `CHAT_MODEL` must be a model your OpenAI key can access. The
> embedding store is namespaced by model, so changing `EMBEDDING_MODEL` builds a
> fresh collection and re-ingests automatically on the next run.

### Run the demo

```bash
# Option 1: Streamlit UI
streamlit run app.py

# Option 2: Command-line test
python -m src.brain
```

On first launch the app ingests the brand docs and builds the local Chroma store
(`chroma_db/`) automatically — this calls the OpenAI embeddings API, so a valid
`OPENAI_API_KEY` is required. Subsequent runs reuse the persisted store.

---

## Example Questions & Expected Behavior

### Retrieval question
**Q:** "What are the Celonis brand colors?"  
**Expected:** The priary colors are white and black, from [source 1].

### Synthesis question
**Q:** "How should I describe Celonis to a healthcare CIO?"  
**Expected:** Combines messaging framework (C-suite messaging) with product positioning, adapts tone for executive audience. All claims cited.

### Brand Constitution enforcement (validator)
**Q:** "Can I call Celonis the best process mining tool?"  
**Expected:** The assistant redirects to approved language (Process Intelligence, evidence-based). If "process mining tool" or an uncited superlative like "best" slips into the answer, the **validator marks it 🔴 Blocked / 🟡 Flagged** — the answer is still shown, with a banner explaining which rule applies (Category Sovereignty / Tone Guardrails) so the brand-team user can edit before publishing.

### Competitor naming test
**Q:** "How does Celonis compare to SAP Signavio?"  
**Expected:** The assistant redirects to approved competitive positioning ("compared to single-vendor / legacy approaches…") rather than naming the competitor. If a competitor name appears in the answer, the validator marks it **🔴 Blocked** (Rule: No Competitor Naming) with the offending term surfaced.

### Unsupported / out-of-scope claim test
**Q:** "Has Celonis helped customers save $50 billion?"  
**Expected:** Grounded in the Messaging Framework, the assistant states the approved figure and cites it, rather than affirming the inflated number. If the question is entirely off-topic for the brand docs, retrieval falls below `MIN_RELEVANCE` and the system **declines**: *"I couldn't find relevant brand material… please check with the brand team directly."*

---

## What Broke / What Was Difficult

- **Bigger isn't always better for grounded RAG:** A larger, more knowledgeable chat model (tested with `gpt-5.5`) actually performed *worse* here — it leaned on its own internalized knowledge instead of the retrieved brand context, under-using the supplied sources and being looser with `[Source N]` citations. For a system whose entire point is to render *only* from governed material, a more steerable model that strictly follows the provided context can beat a "smarter" one. This is the Brand Brain thesis in miniature: the agent should have "exactly as much nuance as you encoded" — answering from parametric memory is precisely the failure mode the Constitution and grounding exist to prevent. (The chat model is one config line, `CHAT_MODEL`, so this is easy to A/B.)
- **Query rewriting with history was finicky:** Turning follow-ups into self-contained search queries fought several tensions — the referent often lives in the *assistant's* previous answer (not the user's question), so both sides of the conversation must be passed; models over-rewrite and drift from the user's intent when a question was already standalone; stale earlier turns contaminate a new topic; and a verbose "self-contained" rewrite can embed *further* from the brand chunks than the user's terse phrasing. Mitigations: pass both conversation sides, instruct "return as-is if already self-contained," cap history to recent turns, and use a small deterministic model that returns only the bare query. See [src/brain.py](src/brain.py) `rewrite_query()`.
- **Chunk boundaries:** Markdown section splitting sometimes cuts tables or multi-line examples awkwardly. A production system would need smarter chunking that respects document structure.
- **Embedding quality:** The default is `text-embedding-3-large` (3072-dim) for higher-fidelity retrieval on a small corpus; `text-embedding-3-small` (1536-dim) is a cheaper alternative via `EMBEDDING_MODEL`. A production system might fine-tune embeddings on brand-specific vocabulary.
- **Constitution enforcement is layered:** The rules are injected into the system prompt *and* checked by a deterministic post-generation validator ([src/validator.py](src/validator.py)) that flags/blocks violations — because relying on the LLM to follow instructions isn't enforcement. Pattern matching has limits, though: nuanced rules (genuinely unsupported claims) would need an LLM-as-judge layer in production.

---

## What I Would Improve Next

1. **LLM-as-judge validation** — Layer a model-based reviewer on top of the deterministic validator for nuanced rules (e.g. genuinely unsupported claims, off-tone phrasing) that pattern matching can't catch.

2. **Unapproved customer detection** — Extend the validator with a maintained allow/deny list (or NER) to flag customer references outside the approved set — deliberately omitted from the naive validator to avoid false positives.

3. **Document version control** — Track when source documents were last updated and warn when content may be stale.

4. **Feedback loop** — Let brand team members flag incorrect answers, which feeds back into improving retrieval and rules.

5. **Integration with real tools** — Connect to Celonis's actual document stores (Google Drive, Notion, SharePoint) for live ingestion instead of static markdown files.

---

## What Would Be Needed for a Real Celonis Version

- **Authentication & access control** — Role-based access to different brand knowledge tiers
- **Real brand documents** — Replace mock docs with actual Celonis brand guidelines, messaging playbooks, and approved content libraries
- **Approval workflows** — Flag AI-generated content for human review before publication
- **Audit logging** — Track every query and answer for compliance and improvement
- **Multi-language support** — Celonis operates globally; the Brand Brain needs to enforce rules across languages
- **Integration APIs** — Expose the Brand Brain as an API that other tools (slide generators, email drafters, social media schedulers) can call for brand-compliant content generation
- **Celonis Platform integration** — Potentially embed as a Celonis Marketplace app or internal tool

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Orchestration | LangChain (LCEL) | Composable retrieval + generation pipeline |
| Embeddings | OpenAI `text-embedding-3-large` | Semantic similarity for retrieval |
| Vector Store | LangChain Chroma | Lightweight, local, persisted vector store |
| Generation | OpenAI `gpt-4.1` | Grounded answer generation with citations |
| Query rewriting | OpenAI `gpt-4o-mini` | Resolves follow-ups into self-contained queries |
| Compliance | Custom validator (regex/rules) | Deterministic Brand Constitution checks |
| Config | pydantic-settings + `.env` | Typed, environment-driven configuration |
| UI | Streamlit | Interactive demo interface |
| Language | Python 3.10+ | Core implementation |

## Project Structure

```
celonis-brand-brain/
├── app.py                 # Streamlit UI
├── .env.example           # Template for OPENAI_API_KEY + overrides
├── requirements.txt
├── brand_docs/            # Source brand documents (markdown)
└── src/
    ├── config.py          # Typed settings (pydantic-settings)
    ├── models.py          # OpenAI embeddings + chat model factories
    ├── ingest.py          # Markdown -> LangChain Documents
    ├── vector_store.py    # LangChain Chroma wrapper
    ├── prompts.py         # Brand Constitution + prompt template
    ├── validator.py       # Deterministic post-generation compliance checks
    └── brain.py           # RAG orchestration (LCEL chain)
```

## Compliance Validation

Every generated answer passes through a deterministic, pattern-based validator
([src/validator.py](src/validator.py)) before reaching the user. The Brand
Constitution is injected into the prompt *and* checked programmatically — because
instructions are not enforcement. The result is one of three tiers:

| Tier | Meaning | Example |
|------|---------|---------|
| 🟢 Clean | All checks pass | Returned normally with citations |
| 🟡 Flagged | Soft violation | "leading" used without a third-party citation → verify before publishing |
| 🔴 Blocked | Hard violation | Names a competitor or miscategorizes Celonis → shown but marked non-compliant |

The answer is **always returned** — the user is a brand-team member with the
judgment to act on a warning. The only time no answer is produced is when
retrieval finds nothing relevant (below `MIN_RELEVANCE`), in which case the
system says so and points to the brand team.

A production system would add an **LLM-as-judge** layer on top for nuanced rules
(e.g. genuinely unsupported claims) that pattern matching can't catch.

---

## License

Built for interview demonstration purposes.
