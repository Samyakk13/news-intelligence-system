# AI News Intelligence System

A multi-chain LangChain pipeline that ingests news articles, classifies them by category, extracts structured intelligence, analyses sentiment and bias, generates an executive briefing, and answers questions about the content — all in one automated workflow.

---

## What It Does

```
Article text → Router classifies category → Chain 1 extracts structured info
→ Chain 2 analyses sentiment and bias → Chain 3 writes executive briefing
→ ChromaDB stores articles → Conversational Q&A with memory
```

Given a news article, the system:

- Classifies it as Technical, Business, or Political using a few-shot router
- Extracts headline, topic, key people, key facts, and article type
- Analyses sentiment, bias score, tone, and objectivity
- Generates a 3-section executive briefing — what happened, why it matters, what to watch
- Stores all articles in a vector database for semantic search
- Answers follow-up questions across all articles with conversation memory

---

## Sample Output

```
==================================================
INTELLIGENCE REPORT
==================================================
Category  : Technical
Headline  : OpenMind Technologies Launches NovaMind-3 Language Model
Topic     : Artificial Intelligence
Type      : Technology News

Key People:
  1. Dr. Sarah Chen

Key Facts:
  1. NovaMind-3 achieves 94% accuracy on standardised reasoning tests
  2. Model trained on 2 trillion parameters
  3. OpenMind shares rose 12% following the announcement
  4. Company valued at approximately 8 billion dollars

Sentiment : Mixed  |  Bias Score : 6/10
Tone      : Enthusiastic
Bias Indicators:
  1. Dismissal of environmental concerns
  2. Heavy focus on positive financial metrics

==================================================
Executive Briefing
==================================================
What happened  : OpenMind Technologies launched NovaMind-3...
Why it matters : The release signals a significant shift...
Watch for      : Regulatory response and competitor reactions...

==================================================
Conversational Q&A
==================================================
You: What did OpenMind announce?
AI:  OpenMind Technologies launched NovaMind-3, a large language model...

You: What concerns were raised?
AI:  Critics raised concerns about the energy consumption...
```

---

## Tech Stack

- **LangChain** — chains, prompts, parsers, memory
- **Groq API** — Llama 3.3-70B as the LLM
- **ChromaDB** — vector store for semantic search
- **HuggingFace Embeddings** — all-MiniLM-L6-v2 for local embeddings
- **Pydantic** — structured output schemas
- **Python** — 3.12+

---

## Project Structure

```
news_intelligence/
│
├── main.py          # orchestrates the full pipeline and prints reports
├── chains.py        # router + 3 chain definitions + LLM initialisation
├── prompts.py       # all 4 prompt templates
├── schemas.py       # 3 Pydantic classes for structured output
├── RAG.py           # vector store setup, retriever, conversational Q&A
├── articles.py      # 3 sample news articles as strings
├── secret_key.py    # API keys — never pushed to GitHub
├── requirements.txt # all dependencies
└── README.md
```

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/news-intelligence.git
cd news-intelligence
```

**2. Create and activate a virtual environment**
```bash
python -m venv news-env

# Mac/Linux
source news-env/bin/activate

# Windows
news-env\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your API key**

Create a `secret_key.py` file in the root directory:
```python
groq_key = "your_groq_api_key_here"
```

Get a free Groq API key at [console.groq.com](https://console.groq.com)

**5. Run the pipeline**
```bash
python main.py
```

---

## How It Works

### Router
A few-shot prompt classifies each article into a category. Based on the category, Chain 1 receives a specialist system message — a technology journalist persona for tech articles, a financial analyst for business articles, and a political correspondent for politics articles.

### Chain 1 — Article Extraction
Extracts structured information from the article using a Pydantic schema and `JsonOutputParser`. Returns headline, topic, key people, key facts, source credibility, and article type.

### Chain 2 — Sentiment and Bias Analysis
Receives the article text and Chain 1 output. Returns sentiment, bias score (0-10), bias indicators, tone, and objectivity rating.

### Chain 3 — Executive Briefing
Receives the outputs of both Chain 1 and Chain 2 as JSON strings. Returns a plain text briefing with three clearly labelled sections.

### RAG Pipeline
All 3 articles are split into chunks, embedded using HuggingFace sentence transformers, and stored in ChromaDB. A conversational retrieval chain with `MessagesPlaceholder` enables multi-turn Q&A with memory across all articles.

---

## Key Concepts Demonstrated

- Sequential multi-chain architecture with `json.dumps()` between chains
- Few-shot router with dynamic system message selection
- Structured output using Pydantic models and `get_format_instructions()`
- `RunnablePassthrough` for parallel context and question routing
- Conversational memory with `HumanMessage` and `AIMessage` history
- Multi-document RAG with source metadata tagging

---

## Future Improvements

- Add RAG layer on top of processed chain outputs for richer Q&A
- Integrate `WebBaseLoader` to process live URLs instead of hardcoded articles
- Add a Streamlit UI for interactive use
- Extend router to support additional categories — science, sport, entertainment
- Add evaluation metrics using RAGAS to measure retrieval quality

---

## Author

Samyak Sharma — MSc Business Analytics, University of Birmingham  
[LinkedIn](https://www.linkedin.com/in/samyaksharma13/) · [GitHub](https://github.com/Samyakk13)
