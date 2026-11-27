# API and Configuration Reference

## Overview

All configuration is managed through environment variables loaded from the `.env` file at startup. The file `config/settings.py` is the single source of truth for all settings.

---

## Environment Variables Reference

### LLM Provider Configuration

| Variable | Type | Default | Required | Description |
|---|---|---|---|---|
| `LLM_PROVIDER` | string | `groq` | Yes | Active LLM provider. Must be exactly `groq`, `gemini`, or `openai` (case-insensitive). |
| `GROQ_API_KEY` | string | `""` | If using Groq | Groq API key. Obtain from [console.groq.com](https://console.groq.com). |
| `GEMINI_API_KEY` | string | `""` | If using Gemini | Google AI Studio API key. Obtain from [aistudio.google.com](https://aistudio.google.com). |
| `OPENAI_API_KEY` | string | `""` | If using OpenAI | OpenAI platform API key. Obtain from [platform.openai.com](https://platform.openai.com). |
| `GROQ_MODEL` | string | `llama-3.3-70b-versatile` | No | Groq model identifier. |
| `GEMINI_MODEL` | string | `gemini-2.0-flash` | No | Gemini model identifier. |
| `OPENAI_MODEL` | string | `gpt-4o-mini` | No | OpenAI model identifier. |

### Embedding Configuration

| Variable | Type | Default | Required | Description |
|---|---|---|---|---|
| `EMBEDDING_MODEL_NAME` | string | `all-MiniLM-L6-v2` | No | Sentence Transformers model name. Downloaded from HuggingFace on first run. |

### Chunking Hyperparameters

| Variable | Type | Default | Required | Description |
|---|---|---|---|---|
| `CHUNK_SIZE` | integer | `500` | No | Approximate word count per text chunk. Larger values = less chunking, broader context per chunk. |
| `CHUNK_OVERLAP` | integer | `100` | No | Word overlap between adjacent chunks. Prevents information loss at chunk boundaries. |

### Storage Paths

| Variable | Type | Default | Required | Description |
|---|---|---|---|---|
| `UPLOAD_DIR` | path | `data/uploaded_papers` | No | Directory where uploaded PDFs are saved to disk. |
| `PROCESSED_DIR` | path | `data/processed` | No | Directory for processed text artifact caching. |
| `CHROMA_DIR` | path | `database/chroma_db` | No | ChromaDB persistent storage directory. |

---

## LLM Provider Switching Guide

### How to Switch Providers

1. Open your `.env` file
2. Change `LLM_PROVIDER` to your desired provider
3. Ensure the corresponding API key is set
4. Restart the Streamlit application

```env
# Switch to Groq (free tier, fast)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_actual_key_here

# Switch to Gemini (free tier, capable)
LLM_PROVIDER=gemini
GEMINI_API_KEY=AIza_your_actual_key_here

# Switch to OpenAI (paid, highest quality)
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your_actual_key_here
```

### Provider Comparison

| Provider | Cost | Speed | Context Window | Recommended For |
|---|---|---|---|---|
| **Groq (Llama 3.3 70B)** | Free tier (rate limited) | Very fast (< 1s) | 128K tokens | Development, testing, free usage |
| **Gemini (gemini-2.0-flash)** | Free tier (rate limited) | Fast (1–2s) | 1M tokens | Large papers, free usage |
| **OpenAI (gpt-4o-mini)** | Paid (~$0.15/1M tokens) | Moderate (1–3s) | 128K tokens | Production, highest accuracy |

### SDK Used Per Provider

| Provider | SDK / Library | Import |
|---|---|---|
| Groq | `groq` Python SDK | `import groq` |
| Gemini | `google-genai` Python SDK | `from google import genai` |
| OpenAI | `requests` (direct REST) | `import requests` |

> **Note:** The deprecated `google-generativeai` package is not used. The project uses `google-genai` (the new unified Google AI SDK).

### API Key Validation

The `LLMService.is_configured()` method checks:
```python
def is_configured(self) -> bool:
    return bool(self.api_key and not self.api_key.startswith("your_"))
```

A key is considered **unconfigured** if:
- It is empty (`""`)
- It starts with `"your_"` (placeholder value from `.env.example`)

---

## Hyperparameter Tuning Guide

### CHUNK_SIZE

Controls the word count per text chunk. This is a critical parameter that affects both retrieval quality and LLM context usage.

| Setting | Chunks per Page | Context Detail | Use Case |
|---|---|---|---|
| `CHUNK_SIZE=200` | Many small chunks | Very granular, specific | Precise fact lookup |
| `CHUNK_SIZE=500` *(default)* | Moderate | Balanced | General research Q&A |
| `CHUNK_SIZE=1000` | Few large chunks | Broad context | Summarization tasks |

**Rule of thumb:** Smaller chunks = higher precision per chunk but fewer context words. Larger chunks = more context but may dilute relevance.

### CHUNK_OVERLAP

Controls how many words are shared between adjacent chunks. Prevents the "edge problem" where a sentence is split across two chunks and neither chunk contains the full meaning.

| Setting | Effect |
|---|---|
| `CHUNK_OVERLAP=0` | No overlap. Fast but may miss cross-boundary information. |
| `CHUNK_OVERLAP=100` *(default)* | 20% overlap at default chunk size. Balanced. |
| `CHUNK_OVERLAP=200` | 40% overlap. Better continuity but more redundant chunks. |

**Rule of thumb:** Overlap should be 10–25% of `CHUNK_SIZE`.

### Retrieval Top-K

Configured in the Streamlit UI (not via `.env`). Controls how many chunks are retrieved per query.

| K Value | Context Size | Use Case |
|---|---|---|
| K=3 | Small, focused | Simple factual questions |
| K=5 *(default)* | Moderate | Standard research questions |
| K=10 | Large | Complex multi-part questions |

**Warning:** High K values may exceed LLM context window limits for providers with smaller context windows.

---

## `config/settings.py` Internals

```python
from pathlib import Path
from dotenv import load_dotenv
import os

ROOT_DIR = Path(__file__).resolve().parent.parent  # Project root
load_dotenv(ROOT_DIR / ".env")                      # Load .env file

# Directory paths — resolved to absolute Paths from ROOT_DIR
UPLOAD_DIR  = ROOT_DIR / os.getenv("UPLOAD_DIR",  "data/uploaded_papers")
PROCESSED_DIR = ROOT_DIR / os.getenv("PROCESSED_DIR", "data/processed")
CHROMA_DIR  = ROOT_DIR / os.getenv("CHROMA_DIR",  "database/chroma_db")

# Auto-create required directories on import
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters
CHUNK_SIZE   = int(os.getenv("CHUNK_SIZE",   500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY  = os.getenv("GROQ_API_KEY",  "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

GROQ_MODEL   = os.getenv("GROQ_MODEL",   "llama-3.3-70b-versatile")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ChromaDB collection name (not user-configurable via .env)
CHROMA_COLLECTION_NAME = "research_papers"
EMBEDDING_MODEL_NAME   = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
```

---

## Security Notes

1. **Never commit `.env`** — it is listed in `.gitignore`. Only `.env.example` (with placeholder values) should be committed.
2. **API keys are never logged** — the application never prints, logs, or displays API key values.
3. **API keys are never embedded in source code** — all keys are read exclusively from environment variables at runtime.
4. **API key validation** — `is_configured()` checks for placeholder values before making API calls, preventing accidental use of placeholder keys.

---

## Troubleshooting

### "API key for GROQ is not configured"
**Cause:** `GROQ_API_KEY` is empty or still set to `your_groq_api_key_here`.  
**Fix:** Open `.env`, set a real API key for the active provider.

### "Unsupported LLM provider 'xyz'"
**Cause:** `LLM_PROVIDER` is set to a value other than `groq`, `gemini`, or `openai`.  
**Fix:** Check `.env` for typos. Valid values: `groq`, `gemini`, `openai`.

### "Could not reach the Hub" (HuggingFace warning)
**Cause:** No internet connection when Sentence Transformers tries to check for model updates.  
**Effect:** Non-fatal. The locally cached model is used automatically.  
**Fix:** None needed. The model loads from cache.

### ChromaDB collection empty after restart
**Cause:** `CHROMA_DIR` path changed between runs, or the `database/chroma_db/` directory was deleted.  
**Fix:** Verify `CHROMA_DIR` in `.env` matches the directory where the database was originally created. Re-upload papers if needed.

### Streamlit port conflict
**Cause:** Another process is using port 8501.  
**Fix:** `streamlit run app.py --server.port 8502`
