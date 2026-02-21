# 🧠 RAG Research Agent

**LangGraph + Oracle Tool Routing + Pinecone + ArXiv**

A modular Research Assistant powered by **LangGraph**, implementing an
advanced **Oracle-driven multi-tool architecture** with
Retrieval-Augmented Generation (RAG), ArXiv integration, and Web search
capabilities.

This project demonstrates a production-style LLM agent with dynamic
decision-making and controlled reasoning loops.

------------------------------------------------------------------------

## 🏗️ Architecture Overview

**start** → oracle → (tool routing loop) → final_answer → **end**

### Nodes

-   **oracle** → Decides which tool to call\
-   **rag_search_filter** → Filtered semantic vector search\
-   **rag_search** → Standard semantic retrieval\
-   **fetch_arxiv** → Fetch papers via ArXiv API\
-   **web_search** → Perform live web search\
-   **final_answer** → Synthesize final response\
-   ****end**** → Terminates execution

------------------------------------------------------------------------

## ⚙️ Features

-   Oracle-based dynamic tool routing\
-   ArXiv API ingestion\
-   Automatic PDF download and chunking\
-   Recursive document splitting\
-   OpenAI embeddings\
-   Pinecone vector database\
-   Metadata-aware retrieval\
-   Intermediate step tracing\
-   Mermaid graph visualization

------------------------------------------------------------------------

## 📂 Project Structure

. ├── rag_engine.py ├── config.yaml ├── data/ │ └── arxiv_dataset.json
├── files/ │ └── downloaded PDFs ├── graph.png └── README.md

------------------------------------------------------------------------

## 🚀 Installation

``` bash
git clone https://github.com/your-username/rag-research-agent.git
cd rag-research-agent

conda create -n genai python=3.11
conda activate genai

pip install -r requirements.txt
```

------------------------------------------------------------------------

## 🔑 Environment Variables

Create a `.env` file in the project root:

    OPENAI_API_KEY=your_openai_key
    PINECONE_API_KEY=your_pinecone_key

------------------------------------------------------------------------

## 🧠 How It Works

### 1️⃣ Data Ingestion Pipeline

1.  Fetch papers from ArXiv API\
2.  Save metadata as JSON\
3.  Download PDFs\
4.  Chunk documents\
5.  Generate embeddings\
6.  Store vectors in Pinecone

------------------------------------------------------------------------

### 2️⃣ Agent Execution

``` python
output = runnable.invoke({
    "input": user_prompt,
    "chat_history": [],
    "intermediate_steps": []
})
```

The oracle node decides which tool to call next based on reasoning
context.

------------------------------------------------------------------------

## 🔄 Intermediate Step Structure

Each reasoning step follows:

(action, observation)

Where:

-   `action.tool` → Tool name\
-   `action.tool_input` → Tool input\
-   `observation` → Tool output

------------------------------------------------------------------------

## 📊 Visualizing the Graph

``` python
png_bytes = runnable.get_graph().draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(png_bytes)
```

------------------------------------------------------------------------

## 🛠️ Tools Implemented

  Tool Name           Description
  ------------------- ---------------------------
  rag_search_filter   Filtered vector retrieval
  rag_search          Standard semantic RAG
  fetch_arxiv         Query ArXiv API
  web_search          Live web retrieval
  final_answer        LLM synthesis node

------------------------------------------------------------------------

## 📌 Example Usage

``` bash
python rag_engine.py
```

Example:

> What is Dynamic Backtracking in LLM agents?

------------------------------------------------------------------------

## 🧩 Configuration

All runtime parameters are controlled via `config.yaml`:

``` yaml
max_results: 20
chunk_size: 1000
chunk_overlap: 200
batch_size: 32
encoder_model_name: text-embedding-3-small
similarity_func: cosine
```

------------------------------------------------------------------------

## 🎯 Design Philosophy

-   Explicit reasoning flow\
-   Deterministic tool control\
-   Avoiding uncontrolled recursion\
-   Debuggable intermediate steps\
-   Modular and scalable architecture

------------------------------------------------------------------------

## 📈 Future Improvements

-   Tool confidence scoring\
-   Multi-hop citation grounding\
-   Async tool execution\
-   Persistent memory integration\
-   Agent self-reflection loop\
-   Evaluation & benchmarking framework

------------------------------------------------------------------------

## 🧑‍💻 Author

**Abdulaziz Al-Tayar**\
AI Engineer \| Applied Artificial Intelligence\
University of Ottawa

------------------------------------------------------------------------

## 📜 License

MIT License
