# Local RAG Document Intelligence Engine 🔬

An end-to-end Retrieval-Augmented Generation (RAG) pipeline built to privately query complex academic research without relying on heavy local compute or public AI servers. 

### Architecture
* **Frontend:** Streamlit Chat Interface
* **Embeddings:** Hugging Face (`all-MiniLM-L6-v2`)
* **Vector Database:** ChromaDB
* **LLM Engine:** Meta Llama-3.1-8B (via Groq API)
* **Orchestration:** LangChain

### Features
* **Zero Hallucination:** Forces the LLM to answer strictly from the retrieved vector context.
* **Source Transparency:** UI expands to display the exact mathematical text chunks used to generate the answer.
* **High-Speed Inference:** Utilizes Groq's LPU architecture for near-instant text generation.

### How to Run Locally
1. Clone the repo.
2. Run `pip install -r requirements.txt`.
3. Add your Groq API key to `app.py`.
4. Add your target PDF and run `python document_processor.py` to build the ChromaDB.
5. Launch the UI with `streamlit run app.py`.