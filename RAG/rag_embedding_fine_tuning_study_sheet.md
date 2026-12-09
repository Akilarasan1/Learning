# RAG Embedding Fine-Tuning — Simple Study Sheet

A quick, plain-English guide to the core loss functions, data techniques, and evaluation methods used to fine-tune embedding models for RAG.

## 1. Choosing the Right Loss Function (Quick Decision Guide)

| What your data looks like | Best loss to pick | Why | 
| ----- | ----- | ----- | 
| `(question, right chunk)` | **MNRL** | Needs no negative labels; borrows other chunks in the batch as free wrong answers. | 
| `(question, right chunk, wrong chunk)` | **MNRL** (best) or **TripletLoss** | MNRL uses your hard negative *plus* all free in-batch negatives; TripletLoss only uses that 1 wrong chunk. | 
| `(sentence1, sentence2, score 0–1)` | **CoSENTLoss** | Ranks higher-scored pairs above lower-scored ones without being hurt by slightly noisy scores. | 

## 2. MultipleNegativesRankingLoss (MNRL) — The Industry Standard

* **Data:** `(anchor, positive)` pairs, or `(anchor, positive, negative)` triplets.

* **Main idea:** Turns every training batch into a multiple-choice quiz. Inside one batch, every *other* row's right answer automatically acts as a wrong answer for free (**in-batch negatives**). The model must pick its own matching chunk out of the whole batch (graded with cross-entropy over similarity scores).

* **Key rules for interviews:**

  * **Bigger batch = more negatives = smarter model.** Batch size matters much more here than in normal training (use `CachedMultipleNegativesRankingLoss` if GPU memory is tight).

  * **Duplicates hurt training.** If the same chunk appears twice in one batch, the model mistakenly pushes away a valid answer (**false negative**). Always use `BatchSamplers.NO_DUPLICATES`.

  * **Why it wins for RAG:** RAG search is about picking 1 right chunk out of thousands of wrong ones—MNRL practices that exact skill on every step.

## 3. TripletLoss

* **Data:** `(anchor, positive, negative)` triplets for every row.

* **Main idea:** Keep the positive close to the anchor and push the negative farther away by at least a safety gap called the **margin**:
  

  $$
  distance(\text{anchor}, \text{positive}) + \text{margin} < distance(\text{anchor}, \text{negative})
  $$

* **Why the margin matters:** Without a margin, the model could barely separate right and wrong answers (or collapse all vectors to the same point).

* **Main drawback:** If the negative is too easy, the rule is already satisfied, the loss becomes $0$, and the model stops learning. You need **hard negatives** for TripletLoss to work well.

## 4. CoSENTLoss vs. CosineSimilarityLoss

* **Data:** `(sentence1, sentence2, score)` where the score is a graded number from $0$ (unrelated) to $1$ (identical meaning).

* **CosineSimilarityLoss (older baseline):** Uses MSE to force the model's cosine similarity to match the **exact** label number. Sensitive to noisy human/LLM labels.

* **CoSENTLoss (preferred default):** Only cares about **ranking order**. If Pair A has a higher label than Pair B, Pair A's cosine score must be higher than Pair B's. Usually trains faster and produces stronger embeddings than plain MSE.

## 5. Hard Negative Mining

* **What is a hard negative?** A wrong chunk that *looks* very similar to the question (shares keywords or topic) but does not answer it.

  * *Question:* "How do I reset my password?"

  * *Easy negative:* "Returns are accepted within 30 days." (Teaches almost nothing)

  * *Hard negative:* "Wait 15 minutes for a locked account to unlock automatically." (Forces the model to learn fine details)

* **How to mine them:** Use a base embedding model (or `mine_hard_negatives()` in Sentence Transformers) to search your corpus for each question and pick high-scoring wrong chunks.

* **How to avoid false negatives:** Skip the very top ranks (`range_min`) and filter out candidates whose similarity score is too close to the right chunk's score (`relative_margin`), or verify them with a Cross-Encoder.

## 6. InformationRetrievalEvaluator (Measuring RAG Accuracy)

Validation loss alone does not tell you if your RAG search actually improved. `InformationRetrievalEvaluator` tests real retrieval quality using three dictionaries:

1. **`queries`:** Test question ID $\rightarrow$ question text (unseen eval questions).

2. **`corpus`:** Document ID $\rightarrow$ chunk text (include *all* chunks so it feels like a real vector DB).

3. **`relevant_docs`:** Question ID $\rightarrow$ set of matching Document IDs.

**Core RAG Metrics (all range from** $0.0$ **to** $1.0$**, higher is better):**

| Metric | Plain Meaning | 
| ----- | ----- | 
| **`Accuracy@1`** | How often the single top-1 chunk is the right answer. | 
| **`Recall@5`** | How often the right chunk appears anywhere in the top 5 results (critical when passing top-5 chunks to an LLM). | 
| **`MRR@10`** | Rewards putting the first right chunk as close to rank #1 as possible. | 
| **`NDCG@10`** | Overall ranking quality across the top 10 results—the standard metric for picking the best checkpoint. | 

## 7. MatryoshkaLoss (Shrinking Vector Sizes)

* **Main idea:** Named after Russian nesting dolls. It is a **wrapper** around another loss (like MNRL) that forces the model to pack the most important meaning at the **front** of the vector and finer details at the end.

* **How it works:** During training, it slices the full vector into smaller prefixes (for example, `[384, 256, 128, 64]`) and runs MNRL on every slice at once.

* **Why RAG teams use it:** After training, you can load the model with `truncate_dim=128` to cut vector database storage costs by $3\times$ and speed up vector search while keeping most of your retrieval accuracy.

* **Rule to remember:** Always use the same `truncate_dim` for both your stored document chunks and incoming user queries.

## 8. Real-World RAG Production Tips

* **Don't fine-tune first:** Start with a strong off-the-shelf embedding model, clean chunking, and hybrid search (BM25 + vector). Fine-tune when you hit a domain vocabulary gap (medical, legal, internal product names).

* **Always re-embed your database:** A fine-tuned model creates a brand-new vector space. After saving your new model, you must re-embed every chunk in your vector store before going live.


## 9. Common RAG Interview Questions & Model Answers

**Q1: Why is MultipleNegativesRankingLoss (MNRL) preferred over TripletLoss for RAG?**
> **Answer:** MNRL only needs `(question, right chunk)` pairs and automatically uses every other chunk in the batch as a free negative (**in-batch negatives**). Even if you have triplets, MNRL compares each question against its hard negative *plus* every other row in the batch, which closely matches real RAG search. TripletLoss only looks at one negative at a time and stops learning whenever that negative is too easy.

**Q2: Why does batch size matter so much in MNRL, and what if you run out of GPU memory?**
> **Answer:** In MNRL, the batch size controls how many wrong choices (negatives) each question sees. A batch of 64 gives 63 negatives per question, making the ranking task harder and teaching sharper boundaries. If a large batch causes an out-of-memory error, I use `CachedMultipleNegativesRankingLoss` (GradCache), which gives large-batch quality while using a fraction of the GPU memory.

**Q3: What is a false negative in MNRL, and how do you prevent it?**
> **Answer:** A false negative happens when two rows in the same batch share the same (or nearly identical) text. MNRL mistakenly treats the second row's valid answer as a wrong choice and pushes it away. You prevent this by setting `batch_sampler=BatchSamplers.NO_DUPLICATES` so duplicate texts never land in the same batch.

**Q4: When would you choose CoSENTLoss over MNRL?**
> **Answer:** I use CoSENTLoss when my dataset has graded similarity scores from $0$ to $1$ (like human ratings or LLM/cross-encoder relevance scores) instead of simple right/wrong pairs. CoSENTLoss is better than plain `CosineSimilarityLoss` (MSE) because it only enforces the *ranking order* of pairs rather than forcing exact decimals, making it more robust to noisy labels.

**Q5: What are hard negatives, and how do you mine them safely?**
> **Answer:** Hard negatives are wrong chunks that look very similar to the question on the surface (sharing keywords or topics) but do not answer it. You mine them by searching your corpus with a base embedding model and picking high-scoring wrong chunks. To avoid accidentally picking valid answers (false negatives), you skip the very top ranks (`range_min`), enforce a `relative_margin` below the positive's score, or filter them with a Cross-Encoder.

**Q6: How do you know if fine-tuning actually improved your RAG retriever?**
> **Answer:** Validation loss alone is not enough. I use `InformationRetrievalEvaluator` on unseen test questions against the full document corpus, measuring baseline scores *before* training and comparing them *after* training using metrics like `Recall@5` (if passing top-5 chunks to an LLM) and `NDCG@10` (overall ranking quality).

**Q7: How does MatryoshkaLoss reduce vector database costs?**
> **Answer:** `MatryoshkaLoss` wraps a loss like MNRL and trains the model on multiple vector prefixes at once (such as 384, 256, 128, and 64 dimensions). This packs the most important meaning at the front of the vector, allowing you to truncate embeddings at inference time (for example, to 128 dimensions) to cut vector database storage and speed up search while keeping most of your accuracy.

**Q8: After fine-tuning an embedding model, can you just swap it into your live RAG app?**
> **Answer:** No. A fine-tuned model maps text into a completely different vector space than the old model. You must re-embed every document chunk in your vector database with the new model before serving live user queries.


## 10. What Is BM25? (Smart Keyword Search)
  *  ** BM25 - (Best Matching 25) is a fast, classic keyword matching algorithm(an upgraded version of TF-IDF) ** . 
    1. Word Frequency (with a cap)
    2. Word rarity
    3. Chunk length balance: shorted, focused chunked are rewarded over gaint pages that only match a word by accident.

    ** Why RAG still needs BM25 **
    Vector embeddings are great at paraphrases and synonyms, like matching "my package is overdue" to a shipping delay doc. However, embeddings frequently fumble exact error codes ("E4021"), product SKUs ("SKU-88421"), and rare acronyms—which is exactly where BM25 excels.

## 11. Hybrid search & RRF  
  ** Hybrid search & RRF (Combining BM25 + vectors) **

  Running BM25 and vector search side by side is called ** Hybrid search **. 
  once both search engines return their top chunks, you have to merge them into single list.

  ** Here is a classic interview trap:**
  you cannot simply add raw BM25 scores and cosine similarity scores together. 
  Cosine similarity is always bounded between -1 and 1, whereas BM25 has no upper limit (it might return 12.0 or 25.0), so adding them lets BM25 completely overpower the vector score.

  Instead, teams use Reciprocal Rank Fusion (RRF). RRF throws away the raw scores and only looks at each chunk's rank position in both lists:
    $$\text{RRF Score} = \sum \frac{1}{k + \text{rank}}$$
    
    With the standard smoothing constant $k = 60$, any chunk that lands near the top of both the BM25 list and the vector list rises straight to the top of the merged list.

## 12. What Is a Reranker? (The Precision Filter)
    In your RAG notes, you already saw the core difference between a Bi-Encoder and a Cross-Encoder: a Bi-Encoder (like Sentence Transformers) encodes the question and each chunk separately for millisecond search across millions of texts, whereas a Cross-Encoder reads the question and a chunk together at the same time to judge relevance deeply
    .

    A Reranker is usually a Cross-Encoder placed right after retrieval in a two-stage pipeline:

        Stage 1 — Fast Retrieval (High Recall): Hybrid search (BM25 + Vectors + RRF) scans the whole database in milliseconds and grabs a generous batch of top 20–50 candidate chunks.

        Stage 2 — Reranking (High Precision): The reranker reads (user_query, chunk) together for just those 20–50 candidates, re-scores them accurately, and passes only the sharpest top 3–5 chunks to the LLM
        .

    Common production rerankers worth dropping by name in interviews include Cohere Rerank 5 (managed API) and open-weight self-hosted models like BGE Reranker v2-m3, Qwen3 Reranker, and Jina Reranker v3.5.



Component	                    How It Works	                            Speed	Main                     Job in RAG
BM25 (Sparse)	                Exact keyword & rarity matching	          Ultra-fast	                   Catch exact IDs, codes, names, and jargon
Vector Search (Bi-Encoder)	  Compares separate sentence embeddings   	Very fast	                      Catch meaning, synonyms, and paraphrases

Reranker (Cross-Encoder)	    Reads (query, chunk) jointly with          Slower                         Re-order top 20–50 candidates so the best 3–5 reach the LLM
                              full attention		


** Q1: Why use BM25 if vector embeddings already understand meaning? **

Embeddings compress text into fixed vectors, which works well for conceptual queries and paraphrases but often loses precision on exact identifiers like error codes, SKUs, or rare internal terms. Combining BM25 with vector search gives you both exact-match reliability and semantic understanding. 

** Q2: Why do we use RRF instead of averaging BM25 and vector scores? **

BM25 scores are unbounded while cosine similarity stays between -1 and 1, so their scales are incompatible. RRF fuses the lists using rank positions ($\frac{1}{60 + \text{rank}}$) instead of raw scores, avoiding scale mismatch without needing manual score normalization.

** Q3: If Cross-Encoder rerankers are more accurate, why not use one to search the whole database? **

You cannot pre-compute embeddings for a Cross-Encoder because it must run the full neural network on every (query, chunk) pair live at search time. Running it over 100,000 chunks would take way too long, so we use fast retrieval first to narrow the pool to 20–50 chunks and only rerank that shortlist.

** Q4: What can a reranker fix—and what can it not fix? ** 

A reranker fixes ranking precision (pushing the right chunk from rank #18 up to rank #1 so the LLM sees it). It cannot fix recall: if Stage 1 (BM25 + vector search) completely missed the right chunk and didn't include it in the top candidates, the reranker never sees it and cannot rescue the answer.

  



