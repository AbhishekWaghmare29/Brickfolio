# 🧠 DataMind AI — Enterprise Conversational Analytics Platform

> **Chat with your customer data in plain English. Zero hallucination. Enterprise-grade.**

---

## 🎯 Overview

Brickfolio is a production-grade AI-powered analytics platform that lets users upload Excel/CSV datasets and ask any natural language question. It functions as a **ChatGPT + Data Analyst + PowerBI** hybrid — powered by Gemini (intent parsing) and OpenAI (summarization), with Pandas as the infallible source of truth.

**Critical design principle:** The LLM _never_ generates data. It only interprets intent and formats summaries. All numbers, records, and statistics come directly from Pandas computations on the uploaded dataset.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│  Context Resolver (SemanticMemory)           │
│  Detects "them", "those", "their" refs      │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  LLM Orchestrator                           │
│  ├── Gemini: Intent + Entity Extraction     │
│  └── Rule-based fallback (no API needed)    │
└─────────────────────────────────────────────┘
    │
    ▼ (structured plan)
┌─────────────────────────────────────────────┐
│  DataFrameQueryExecutor                     │
│  ├── count / filter / aggregate             │
│  ├── top_n / compare / distribution        │
│  ├── summary / trend / correlation          │
│  └── All backed by Pandas — NO hallucination│
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  Result Formatter + OpenAI Summarizer       │
│  ├── OpenAI formats the REAL computed data  │
│  └── Local fallback if no API key           │
└─────────────────────────────────────────────┘
    │
    ▼
Structured Response {tables, scalars, summary, confidence}
```

---

## 🧠 AI Workflow

### Dual Model Architecture

| Model | Role |
|-------|------|
| **Gemini 1.5 Flash** | Intent classification, entity extraction, multi-query decomposition, context resolution |
| **GPT-4o Mini** | Professional summary generation, insight formatting, analytical explanations |
| **Pandas (always)** | Source of truth for ALL numbers, filters, aggregations, statistics |

### Why this split?
- Gemini excels at fast, cheap structured JSON extraction
- OpenAI GPT-4o-mini excels at professional prose generation
- Pandas is deterministic — eliminates hallucination

---

## 🧠 Context Memory System

DataMind uses **compressed slot-based memory** instead of sending full conversation history to the LLM:

```python
# Instead of sending 10 messages (expensive):
messages = [...full history...]

# We send only:
context = "Previous filter: Buyers from Pune (45 rows) | Active entities: {location: Pune}"
```

**What's stored per slot:**
- Filter conditions (e.g., `{"location": "Pune"}`)
- Row count of the subset
- Key entities (locations, property types, ranges)
- Subset key for DataFrame cache lookup

**What's NOT stored:**
- Full conversation text
- Full dataframes
- LLM responses

This enables follow-up questions like "Among them, who has highest budget?" without re-sending history.

---

## ⚡ Token Optimization Strategy

| Technique | Saving |
|-----------|--------|
| Local Pandas first, LLM only for formatting | 60–80% |
| Compressed memory (slots vs full history) | 70–90% |
| Query result caching (MD5 keyed) | Eliminates repeat calls |
| Schema sent once, cached | Saves ~200 tokens/query |
| Minimal prompts (structured JSON) | Gemini prompt < 500 tokens |

**Token budget per query:**
- Schema summary: ~80 tokens
- Context: ~40 tokens
- Query: ~30 tokens
- **Total LLM input: ~150–300 tokens** (vs 2000+ naive approach)

---

## 📁 Project Structure

```
chat_with_data/
├── app.py                   # Main Streamlit application
├── requirements.txt
├── README.md
│
├── config/
│   └── settings.py          # LLMConfig, AppConfig, UIConfig, column synonyms
│
├── analytics/
│   ├── schema.py            # SchemaIntelligence: auto-detection, fuzzy matching
│   └── pipeline.py          # AnalyticsPipeline: main orchestrator
│
├── query_engine/
│   └── executor.py          # DataFrameQueryExecutor: all Pandas operations
│
├── llm/
│   └── orchestrator.py      # GeminiClient + OpenAIClient + LLMOrchestrator
│
├── memory/
│   └── context.py           # SemanticMemory + DataFrameSubsetCache
│
├── cache/
│   └── query_cache.py       # TTL-based query result cache
│
├── summarizer/
│   └── formatter.py         # Response formatting + confidence scoring
│
├── charts/
│   └── plotly_charts.py     # Plotly chart generators (dark theme)
│
└── tests/
    └── test_pipeline.py     # 37 unit tests
```

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10+
- pip

### 1. Clone and install

```bash
git clone <repo-url>
cd chat_with_data
pip install -r requirements.txt
```

### 2. Set API keys

```bash
# Option A: Environment variables
export GEMINI_API_KEY="AIza..."
export OPENAI_API_KEY="sk-..."

# Option B: Enter in the sidebar UI at runtime
# (No environment variables needed — keys are set live in the app)
```

### 3. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔑 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | Optional* | Google AI Studio key for intent parsing |
| `OPENAI_API_KEY` | Optional* | OpenAI key for professional summaries |

*Both are optional. The system runs fully offline using the rule-based parser and local summaries. LLM keys only enhance the experience.

Get API keys:
- Gemini: https://aistudio.google.com/app/apikey
- OpenAI: https://platform.openai.com/api-keys

---

## 💬 Sample Queries

### Basic
```
How many customers have budget above 90 lakhs?
List buyers looking for 3BHK in Pune
What is the average budget?
Show top 10 premium buyers
```

### Advanced Multi-Question
```
Give me:
- Most preferred location
- Most preferred property type  
- Average customer budget
- Top 5 premium buyers by budget
```

### Comparison
```
Compare Pune vs Mumbai:
- Total customer count
- Average budget
- Most preferred property type
```

### Contextual Follow-Ups
```
Q1: Show buyers from Bangalore looking for 3BHK
Q2: Among them, who has the highest budget?
Q3: What is their average budget?
Q4: Compare them with Pune buyers
```

### Analytics
```
Analyze customer demand trends
Show budget distribution for 2BHK vs 3BHK
Which location has the highest premium demand?
Give a complete dataset summary with insights
```

---

## 🧪 Running Tests

```bash
# All 37 tests
python -m unittest tests.test_pipeline -v

# Specific test class
python -m unittest tests.test_pipeline.TestQueryExecutor -v
```

**Test coverage:**
- Schema detection (6 tests)
- Query execution — all intent types (11 tests)
- Semantic memory (5 tests)
- Subset cache (2 tests)
- Query cache (4 tests)
- Rule-based parser (6 tests)
- Confidence scoring (3 tests)

---

## 📊 Response Format

Every response includes:

```
Direct Answer: [computed from Pandas]

Supporting Data: [table or scalar]

Summary: [AI-formatted prose, grounded in computed data]

Insights:
• [bullet 1]
• [bullet 2]

Confidence: 96% (Data-grounded) · 142ms
```

---

## 🔥 Key Features

| Feature | Implementation |
|---------|---------------|
| Multi-question queries | Query decomposition → parallel execution → unified summary |
| Context continuity | Slot-based SemanticMemory, subset caching |
| Zero hallucination | Pandas is sole data source; LLM only formats |
| Graceful degradation | Works with no API keys (rule-based + local summaries) |
| Column fuzzy matching | Levenshtein similarity → "budget" maps to "Budget(INR)" |
| Query caching | MD5-keyed TTL cache eliminates redundant API calls |
| Auto visualization | Chart type auto-selected based on data shape |
| Confidence scoring | Data-grounded vs inference penalty system |

---

## 🚀 Deployment

### Streamlit Cloud

```bash
# requirements.txt is ready
# Push to GitHub, connect to share.streamlit.io
# Set secrets: GEMINI_API_KEY, OPENAI_API_KEY
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Environment (production)
```bash
streamlit run app.py \
  --server.maxUploadSize=50 \
  --server.enableCORS=false \
  --browser.gatherUsageStats=false
```

---

## 🔮 Future Improvements

- [ ] Vector similarity search for semantic column matching (replace difflib)
- [ ] Streaming LLM responses via SSE
- [ ] Multi-dataset joins
- [ ] Scheduled analytics reports (email/Slack)
- [ ] SQL export of generated queries
- [ ] Role-based access control
- [ ] Dataset versioning and diff analysis
- [ ] LangChain agent integration for complex reasoning
- [ ] Redis-backed distributed cache for multi-instance deployment
- [ ] Async parallel sub-query execution

---

## 🏗️ Scalability

The architecture scales horizontally:

- **Stateless pipeline**: each query is self-contained with session state in Streamlit
- **Cache layer**: Redis drop-in for `QueryCache` in multi-instance setup
- **Async execution**: sub-queries can be parallelized with `asyncio` or `concurrent.futures`
- **DataFrames**: chunked Parquet support for datasets > 1M rows
- **LLM routing**: model swapping via config change, no code changes

---

## 📄 License

MIT License. Built for enterprise analytics internship submission.

---

*DataMind AI — Zero hallucination, maximum insight.*
