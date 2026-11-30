# RAG learning path

Notebooks for learning Retrieval-Augmented Generation from zero. Everything runs locally: Ollama (`nomic-embed-text` for embeddings, `llama3.1:8b` for answers) and the `vdd` conda environment.

## Order

| # | Notebook | What it covers | Run time on CPU |
|---|---|---|---|
| 1 | `01_RAG_basics.ipynb` | The whole pipeline built by hand with numpy: load, chunk, embed, store, retrieve, build the prompt, generate. Then the same thing in LangChain. | about 2 min |
| 2 | `02_RAG_where_people_get_stuck.ipynb` | Seven common problems, each reproduced, fixed and measured: no evaluation, chunk size, exact codes (BM25 + hybrid), ranking (reranker), old documents (metadata filter), follow-up questions (query rewriting), score thresholds. | about 5 min |

## Data

`data/` holds three small files about a made-up company, Zentro Technologies. They are invented so that no LLM can know the answers from memory.

- `zentro_handbook.md` - the current employee handbook (used in both notebooks)
- `zentro_it_codes.md` - 40 helpdesk error codes (Part 2: exact-match problems)
- `zentro_handbook_2023_old.md` - an outdated edition (Part 2: wrong answers from old documents)

## Results from Part 2

Retrieval quality on 42 test questions, as each fix is added:

| Retriever | Right chunk ranked first | Right chunk in top 3 |
|---|---|---|
| Vector search only (Part 1) | 64% | 90% |
| + keyword search (hybrid) | 71% | 95% |
| + reranker | 86% | 98% |
| + metadata filter | 90% | 98% |

## Checklist: what someone who "knows RAG" can do

- [ ] Explain the two phases (indexing, answering) and every step in them
- [ ] Build the pipeline without a framework
- [ ] Explain why we chunk and compare chunking strategies with numbers
- [ ] Say when vector search fails and when keyword search fails
- [ ] Combine them (hybrid search, RRF)
- [ ] Explain what a reranker is and where it sits in the pipeline
- [ ] Use metadata to filter
- [ ] Handle follow-up questions in a chat
- [ ] Make the system say "I don't know"
- [ ] Build a golden set and measure hit@k
- [ ] Debug a bad answer by looking at the retrieved chunks first

Parts 1 and 2 cover all of these.

## Next

- A real vector database (Chroma): saving to disk, filters in the query, adding and deleting documents
- Real files: PDFs and Word documents, and what loaders really extract
- RAG as a LangGraph graph: rewrite -> retrieve -> grade -> generate, with a retry loop
- Judging answers with an LLM (faithfulness, answer relevance)
