If you put this RAG chatbot on your resume or explain it in an interview, most questions will challenge **why you chose each piece** and **what breaks at scale**. Every question below maps directly to the script you built, with a short answer you can say out loud.

---

## 1. Architecture & Tool Choices (OpenAI, LangChain, Ollama, ChromaDB)

**Q1. Walk me through your chatbot's pipeline from start to finish.**
It runs in two phases. **Offline (indexing):** it scans the `pdfs` folder, checks each file's modified timestamp (`mtime`) so unchanged files are skipped, splits new/updated pages into overlapping chunks, embeds them with a Sentence Transformer (`all-MiniLM-L6-v2`), saves them in ChromaDB, and builds an in-memory BM25 index. **Online (querying):** it rewrites follow-up questions into standalone search queries, runs vector search + BM25 in parallel, merges the top 20 candidates with Reciprocal Rank Fusion (RRF), re-scores them with a Cross-Encoder reranker, and sends only the top 4 chunks + recent chat history to the LLM to generate a cited answer.

**Q2. Why didn't you use LangChain?**
LangChain is an orchestration wrapper, not an LLM—even with LangChain, you still plug in OpenAI, Gemini, or Ollama. Writing the pipeline in plain Python gave me complete control over custom hybrid search, RRF, `mtime`-based incremental syncing, and query rewriting without heavy framework abstractions or version churn. I would introduce LangChain or LangGraph when a project needs many pre-built enterprise connectors (Slack, Notion, Confluence) or complex multi-agent state graphs.

**Q3. Why OpenAI instead of a local model like Ollama—and what if data privacy is strict?**
I used `gpt-4o-mini` for fast, low-cost, reliable instruction following without needing a strong local GPU. Because the script uses the standard OpenAI SDK, switching to a private local model via Ollama (like Llama or Qwen) takes a two-line change—pointing `base_url` to `http://localhost:11434/v1` and swapping the model name—while the embedding model, BM25, ChromaDB, and reranker already run 100% locally.

**Q4. How do you avoid re-reading and re-embedding all PDFs every time the app restarts?**
I use `chromadb.PersistentClient` to store embeddings on disk and attach each file's last-modified time (`mtime`) to its chunk metadata. On startup, the script compares disk files against stored metadata: unchanged PDFs are skipped, edited PDFs have their old chunks deleted and re-embedded, and deleted PDFs are cleaned out so the bot never cites stale files.

---

## 2. Document Parsing & Chunking

**Q5. Why did you split text into 180-word chunks with a 30-word overlap?**
Embedding models compress text into a fixed-size vector, so embedding an entire PDF page dilutes the meaning and adds noise to the LLM prompt. Smaller ~180-word chunks keep each vector focused on one idea, and the 30-word overlap ensures a sentence or fact sitting at a boundary does not get cut in half.

**Q6. What types of PDFs will break your current script, and how would you fix them?**

* **Scanned image PDFs:** `pypdf`'s `extract_text()` only reads selectable text layers and returns empty strings on scans; I would add an OCR fallback (like Tesseract, PaddleOCR, or a vision LLM).
* **Complex tables and multi-column layouts:** Plain word-splitting scrambles table rows and headers; I would switch to a layout-aware parser (like Docling, Unstructured, or PyMuPDF4LLM) that preserves tables in Markdown.
* **Cross-page sentences:** The script chunks page by page to track page numbers, which can split a paragraph crossing two pages; I would track page character offsets across the full document if cross-page continuity is critical.

---

## 3. Retrieval: Hybrid Search, RRF & Reranking

**Q7. Why combine BM25 with vector search instead of using vector search alone?**
Vector embeddings excel at meaning and paraphrases (e.g., matching *"cancel my plan"* to *"stop recurring billing"*), but they frequently miss exact identifiers like error codes (`E4021`), product SKUs, or rare internal names. BM25 excels at exact rare keywords. Running both together catches both conceptual and exact-match queries.

**Q8. Why use Reciprocal Rank Fusion (RRF) instead of adding BM25 and vector scores together?**
Cosine similarity is bounded between `-1` and `1`, whereas BM25 scores have no upper limit (they can be `15.0` or `30.0`), so adding them lets BM25 drown out vector search. RRF ignores raw scores and combines rank positions using $\frac{1}{60 + \text{rank}}$, so chunks that rank well in both lists rise to the top without needing score normalization.

**Q9. Why add a Cross-Encoder reranker—and why not use it to search all chunks directly?**
A Bi-Encoder (`all-MiniLM-L6-v2`) embeds chunks and queries separately, so you can pre-compute chunk vectors once and search thousands of chunks in milliseconds, though it misses fine word-to-word interactions. A Cross-Encoder reads `(query, chunk)` jointly for much sharper relevance scoring, but it cannot pre-compute embeddings and would be far too slow over the whole database. That is why I use a two-stage pipeline: fast hybrid search for high **recall** (top 20), then Cross-Encoder reranking for high **precision** (top 4).

**Q10. When would you fine-tune the embedding model instead of using an off-the-shelf model?**
Only after clean chunking, hybrid search, and reranking still fail due to a **vocabulary gap**—for example, when users ask in plain English (*"billing sync tool"*) while docs only use internal jargon or medical/legal codes (*"Helios"* or `ICD-10 E11.65`) with zero keyword overlap. In that case, I would fine-tune with **MultipleNegativesRankingLoss (MNRL)** on domain `(query, positive_chunk)` pairs (plus hard negatives) and re-embed the entire ChromaDB index afterward.

---

## 4. Conversation Memory, Hallucinations & Production Readiness

**Q11. Why do you rewrite the user's question before searching ChromaDB?**
Follow-up questions like *"Can unused ones carry over?"* depend on earlier turns and lack the actual keywords (*"paid leave days"*). Searching ChromaDB or BM25 with a vague follow-up pulls irrelevant chunks. Passing chat history to `rewrite_question()` turns it into a standalone query before retrieval runs.

**Q12. Why don't you store the retrieved PDF chunks inside `chat_history`?**
Saving raw chunks in history causes token usage and cost to explode after a few turns, and old chunks from earlier topics can confuse the LLM when the user switches subjects. Storing only clean `(user_question, bot_answer)` pairs with a sliding window (`MAX_HISTORY_TURNS = 6`) keeps context lean while still preserving conversational flow.

**Q13. How do you stop the chatbot from hallucinating? Is `temperature=0` enough?**
No—`temperature=0` makes outputs deterministic, and the system prompt instructs the model to answer only from context, but an LLM can still slip in pretrained facts or misread weak chunks. To harden it for production, I would add a **minimum reranker score threshold** (refuse to answer if the best chunk scores below e.g. `0.25`) and an **output faithfulness guardrail**—like a fast NLI entailment checker or LLM-as-a-Judge—to verify every claim matches the cited chunks.

**Q14. How would you measure whether this chatbot is actually accurate?**
I would evaluate retrieval and generation separately on a golden test set of real questions:

* **Retrieval metrics:** `Recall@K` (did the right chunk make the top 20 before reranking?), `MRR`, and `NDCG@10` (did the reranker put it at the very top?).


* **Generation metrics:** **Faithfulness** (is every claim grounded in the retrieved chunks?) and **Answer Relevance** (did it actually answer the user?), automated with frameworks like RAGAS, DeepEval, or TruLens.

**Q15. What breaks if you scale this from 10 PDFs to 100,000 PDFs and 500 concurrent users?**

* **In-memory BM25 (`rank_bm25`)** loads every chunk into RAM on startup and won't scale; I would move to a search engine with native hybrid search (like Qdrant, Weaviate, Elasticsearch/OpenSearch, or Postgres with `pgvector` + full-text search).
* **Single-process script & `chat_history` list:** I would separate ingestion into a background worker queue, wrap querying in an async API (FastAPI), and store per-user session history in Redis or a database.
* **Latency:** Query rewriting adds an extra LLM call and CPU reranking slows down under load; I would run the reranker on a GPU (or use a fast rerank API) and skip rewriting when a lightweight classifier detects a standalone question.

---

Would you like to do a quick 5-question mock interview where I play the interviewer and give feedback on your answers?