# Enterprise Multi-Agent RAG Pipeline

An autonomous, self-correcting Retrieval-Augmented Generation (RAG) architecture built to process highly complex financial filings (SEC 10-K) while strictly mitigating hallucinations through programmatic evaluation.

## Architectural Highlights

* **Semantic Document Parsing:** Bypassed standard naive chunking. Utilized `BeautifulSoup` to extract and semantically chunk raw SGML/HTML EDGAR filings, preserving tabular financial structures.
* **Hybrid Search (Dense + Sparse):** Integrated Pinecone with `all-MiniLM-L6-v2` for semantic dense embeddings and `BM25` for sparse exact-keyword matching.
* **Hypothetical Document Embeddings (HyDE):** Implemented LLM-generated hypothetical responses to bridge the semantic gap between short user queries and formal financial nomenclature.
* **Corrective RAG (CRAG) via LangGraph:** Orchestrated a cyclical, stateful multi-agent graph. Documents retrieved from the vector database are graded for relevance; failures dynamically trigger a fallback to a live web search (Tavily API) before generation.
* **Custom LLM-as-a-Judge Evaluation:** Engineered a strict, dual-metric evaluation suite completely replacing black-box metrics.
    * **Faithfulness Penalty System:** Extracts individual claims and mathematically penalizes hallucinations against the retrieved context.
    * **Relevancy Verification:** Ensures the final generation explicitly answers the core query rather than merely echoing contextual facts.

## Tech Stack
* **Orchestration:** LangGraph, LangChain
* **Vector Database:** Pinecone (Serverless)
* **Embedding Models:** HuggingFace `sentence-transformers`
* **LLMs:** Groq (Llama 3.1 8b)
* **Tools:** Tavily Search API, BeautifulSoup4

## The Agentic Workflow
1. **User Query** ➡️ Vector Database (Hybrid Search + HyDE).
2. **Evaluation Node** ➡️ Grades the retrieved context.
3. **Routing** ➡️ If context is irrelevant, Agent autonomously executes a Web Search.
4. **Generation** ➡️ Context injected into the Writer Agent.
5. **Observability** ➡️ Pipeline output is scored for Faithfulness (Truth) and Relevancy.
