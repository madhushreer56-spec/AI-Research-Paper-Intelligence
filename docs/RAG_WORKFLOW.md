# RAG Workflow — Detailed Technical Walkthrough

## What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that improves LLM responses by providing relevant document context retrieved from a database before generating an answer.

Without RAG, an LLM relies entirely on what it learned during training — it cannot access your specific research papers, may hallucinate facts, and cannot provide verifiable citations.

With RAG:
1. The user's question is used to **retrieve** relevant passages from uploaded documents
2. Those passages are **injected into the LLM prompt** as grounding context
3. The LLM is **explicitly instructed** to answer only from that context
4. Every claim in the answer is **backed by a cited page number** in a real document

---

## Full Pipeline — Step by Step

### Phase A: Offline Indexing (runs when you upload a paper)

This phase runs once per paper and builds the searchable knowledge base.

```
Step A1: PDF Upload
─────────────────
User uploads research_paper.pdf (e.g., "Attention Is All You Need")
                    │
                    ▼
Step A2: Validation & Extraction  [src/pdf_processor.py]
──────────────────────────────────
PDFProcessor.validate_pdf_bytes():
  - Check .pdf extension
  - Check non-empty bytes
  - Check %PDF- magic header
  - Try opening with PyMuPDF
  - Check not encrypted
  - Check page_count > 0

PDFProcessor.extract_pages_from_bytes():
  - Open PDF with pymupdf.open(stream=bytes, filetype="pdf")
  - For each page (0-indexed internally, 1-indexed for output):
      text = page.get_text("text")
      pages.append({"page_number": i+1, "text": text, ...})
  - Returns: {doc_id, filename, total_pages, pages: [...]}
                    │
                    ▼
Step A3: Text Cleaning  [src/text_cleaner.py]
──────────────────────
For each page's text:
  - Remove control characters (ASCII < 32, except \n \t)
  - Repair hyphenated line breaks: "sci-\nentific" → "scientific"
  - Collapse multiple spaces to single space
  - Reduce 3+ consecutive blank lines to 2
  - Preserve: mathematical symbols, code snippets, compound words
                    │
                    ▼
Step A4: Chunking  [src/text_chunker.py]
─────────────────
For each cleaned page text:
  words = text.split()
  while position < len(words):
      chunk_words = words[position : position + CHUNK_SIZE]
      chunk_text = " ".join(chunk_words)
      chunks.append({
          "chunk_id":    f"{doc_id}_p{page_number}_c{idx}",
          "text":        chunk_text,
          "document_id": doc_id,
          "paper_title": filename,
          "page_number": page_number,       ← Always this page only
          "chunk_index": idx,
          "total_pages": total_pages,
      })
      position += CHUNK_SIZE - CHUNK_OVERLAP  ← Sliding window

DEFAULT: CHUNK_SIZE=500 words, CHUNK_OVERLAP=100 words
                    │
                    ▼
Step A5: Embedding Generation  [src/embeddings.py]
─────────────────────────────
model = SentenceTransformer("all-MiniLM-L6-v2")  ← Loaded once (singleton)
for chunk in chunks:
    vector = model.encode(chunk["text"],
                          normalize_embeddings=True)  ← L₂ normalize
    # vector.shape = (384,)  — 384 float32 values
    chunk["embedding"] = vector
                    │
                    ▼
Step A6: ChromaDB Storage  [src/vector_store.py]
──────────────────────────
collection.add(
    ids        = [chunk["chunk_id"]],
    documents  = [chunk["text"]],
    embeddings = [chunk["embedding"].tolist()],
    metadatas  = [{
        "document_id": chunk["document_id"],
        "paper_title": chunk["paper_title"],
        "page_number": chunk["page_number"],
        "chunk_index": chunk["chunk_index"],
        "total_pages": chunk["total_pages"],
    }]
)
# Persisted to disk at: database/chroma_db/
# Survives application restart ✓
```

---

### Phase B: Online Query (runs when you ask a question)

This phase runs for every user query in real time.

```
Step B1: User Query
───────────────────
User types: "What attention mechanism does the paper propose?"
                    │
                    ▼
Step B2: Query Embedding  [src/embeddings.py]
──────────────────────────
query_vector = model.encode(query, normalize_embeddings=True)
# query_vector.shape = (384,)
# Same model, same normalization — ensures compatible vector space
                    │
                    ▼
Step B3: Vector Similarity Search  [src/retriever.py]
──────────────────────────────────
results = collection.query(
    query_embeddings=[query_vector.tolist()],
    n_results=top_k,              # default: 5
    include=["documents", "metadatas", "distances"]
)
# ChromaDB uses HNSW cosine distance internally
# distance = 1 - cosine_similarity  (so distance=0 is perfect match)
# similarity_score = 1 - distance

for each result:
    if similarity_score >= threshold:    # default threshold: 0.0
        keep result
sort by similarity_score descending
                    │
                    ▼
Step B4: Context Assembly  [utils/citations.py]
──────────────────────────
context = ""
for i, chunk in enumerate(ranked_chunks, start=1):
    context += f"""
--- [Passage {i}] ---
Source Document: {chunk["paper_title"]}
Page Number: {chunk["page_number"]} (Chunk #{chunk["chunk_index"]})
Content:
{chunk["text"]}
"""
                    │
                    ▼
Step B5: Prompt Construction  [src/rag_pipeline.py]
─────────────────────────────
system_prompt = """
You are a precise research paper analysis assistant.
Your task is to answer the user's research question using ONLY the provided context passages.

RULES:
1. Base your answer EXCLUSIVELY on the context passages provided below.
2. For every factual claim, cite the source as [Paper Title, Page N].
3. If the information is not present in the context, clearly state:
   "This information is not available in the provided document excerpts."
4. Do NOT use external knowledge or prior training data to fill gaps.
5. Be precise, academic, and factual.
"""

user_prompt = f"""
Context from Research Papers:
{context}

Research Question: {user_query}

Provide a detailed, well-cited answer based strictly on the context above.
"""
                    │
                    ▼
Step B6: LLM Generation  [src/llm_service.py]
─────────────────────────
# temperature=0.0 — deterministic, no creative extrapolation

if provider == "groq":
    client = groq.Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user",   "content": user_prompt}],
        temperature=0.0
    )
    answer = response.choices[0].message.content

elif provider == "gemini":
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=user_prompt,
        config={"system_instruction": system_prompt, "temperature": 0.0}
    )
    answer = response.text

elif provider == "openai":
    # REST call via requests library
    resp = requests.post("https://api.openai.com/v1/chat/completions", ...)
    answer = resp.json()["choices"][0]["message"]["content"]
                    │
                    ▼
Step B7: Citation Extraction  [utils/citations.py]
──────────────────────────────
citations = {}
for chunk in ranked_chunks:
    key = (chunk["paper_title"], chunk["page_number"])
    if key not in citations:
        citations[key] = {
            "paper_title":    chunk["paper_title"],
            "page_number":    chunk["page_number"],
            "document_id":    chunk["document_id"],
            "similarity_score": chunk["similarity_score"],
        }
    else:
        # Keep highest similarity score for this page
        if chunk["similarity_score"] > citations[key]["similarity_score"]:
            citations[key]["similarity_score"] = chunk["similarity_score"]

citation_list = list(citations.values())
                    │
                    ▼
Step B8: Final Response
───────────────────────
{
    "answer":         "The paper proposes a multi-head self-attention mechanism... [Attention Is All You Need, Page 3]",
    "citations":      [{"paper_title": "Attention Is All You Need", "page_number": 3, ...}],
    "context_chunks": [<all 5 retrieved chunks with metadata>],
    "query":          "What attention mechanism does the paper propose?"
}
```

---

## Prompt Engineering Details

### Why a Separate System Prompt?

System prompts set the LLM's behavioral role before the user message arrives. The research assistant system prompt enforces:
1. **Context exclusivity** — prevents the LLM from mixing training knowledge with retrieved context
2. **Citation mandate** — forces `[Paper Title, Page N]` format on every factual claim
3. **Explicit uncertainty expression** — requires acknowledging when context is insufficient

### Why Temperature = 0.0?

Temperature controls the randomness of token selection during generation:
- `temperature=0.0` → Always pick the most probable token → Deterministic output
- `temperature=1.0` → Sample from full probability distribution → Creative but inconsistent

For academic grounding, determinism is preferred: the same question on the same context should always produce the same answer. This makes answers reproducible and independently verifiable.

### Zero Fabrication Guard

The system prompt explicitly includes:
```
"If the answer cannot be found in the provided context passages,
 clearly state that the information is not available in the uploaded documents."
```

This guard prevents the LLM from using its training knowledge to fill gaps. All higher-order modules (summarizer, comparator, insights) add a parallel dimension-level guard:
```
"If this dimension is not discussed in the retrieved context, write exactly:
 'Not explicitly stated in the paper.'"
```

---

## Citation Grounding vs Hallucination

| Aspect | What We Do | What We Cannot Do Automatically |
|---|---|---|
| Citation structure | Verify title exists in DB, page in bounds | — |
| Lexical grounding | Check token overlap between answer and chunk | — |
| Semantic accuracy | — | Verify LLM faithfully represents the source |
| Factual correctness | — | Fact-check against external ground truth |

The automated citation audit in `src/benchmark.py` covers only structural validity. Semantic accuracy requires human expert review of each answer against the original paper text.
