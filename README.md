# ClaimLens: Multimodal Visual Assessment & Insurance Intelligence AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/Gemini%20Vision-3.6%20Flash-4285F4.svg)](https://ai.google.dev/)
[![RAG Grounding](https://img.shields.io/badge/FAISS-Vector%20Retrieval-green.svg)](https://github.com/facebookresearch/faiss)
[![Fine-Tuning](https://img.shields.io/badge/DPO%20%2F%20SFT-Training%20Pipeline-purple.svg)](https://huggingface.co/docs/trl)
[![CI](https://github.com/ranjanaashish/ClaimLens/actions/workflows/ci.yml/badge.svg)](https://github.com/ranjanaashish/ClaimLens/actions)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](Dockerfile)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/ranjanaashish/claimlens/main/streamlit_app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Live Web Application**: Open and use ClaimLens directly in your browser on **[Streamlit Community Cloud](https://share.streamlit.io/ranjanaashish/claimlens/main/streamlit_app.py)**.

ClaimLens is a multimodal insurance intelligence application for automated visual damage inspection, policy clause grounding, and relational claims querying. It combines pluggable Vision-Language Models (VLMs), FAISS vector retrieval, and InsQABench iterative ReAct loops (**RAG-ReAct** and **SQL-ReAct**) inside one persona-adaptive Streamlit workspace.

---

## Key Highlights

- **Multi-Domain Visual Assessment**: Routes automotive collisions, crop disease leaves, structural property damage, and general artifacts cleanly without cross-domain policy bleed.
- **InsQABench ReAct Grounding**: Combines 3-hop **RAG-ReAct** over `111` parsed policy paragraphs (`[Para ID | Source]` citations, $\cos < 0.80$ distractor filtering) with read-only **SQL-ReAct** (`LIKE` fuzzy recovery on `data/feedback.db`).
- **Persona-Adaptive Output**: Adjusts tone, depth, and structured card formatting across four operational roles (`Adjuster`, `Underwriter`, `Customer Service`, `Researcher / Demo`) in both chat and vision inference.
- **Pluggable VLM & LLM Routing**: Supports Google Gemini (defaulting to low-latency `gemini-3.5-flash-lite` with fallback to 3.6/3.7 Flash), OpenRouter, OpenAI, local Ollama, custom REST endpoints, and zero-dependency Stub mode.
- **DPO / SFT Feedback Capture**: Logs role-tagged feedback pairs into `data/fine_tuning_feedback.jsonl` for downstream LoRA/DPO fine-tuning.
- **Benchmarking Ready**: Includes evaluation scripts for **INS-MMBench**, **InsQABench** (`Clause QA`, `Database QA`, Dual-Objective Loss), and **RAGAS** (`scripts/run_insqa_eval.py`, `scripts/run_ragas_eval.py`).

---

## System Architecture

```mermaid
flowchart TD
    subgraph ClientLayer [Client Interface]
        UI[Streamlit Clean UI / Dark & Light Theme]
        Input[Prompt Input & Image Uploader]
        Batch[INS-MMBench TSV / CSV Importer]
    end

    subgraph RouterLayer [Orchestration, Domain Gate & Security]
        Router[Chat Engine & Turn Dispatcher]
        PersonaSel[Persona Directives: Adjuster / Underwriter / CS / Researcher]
        DomainGate[Domain Classifier: Vehicle / Agri / Property / General]
        Creds[Server-Side Secret Isolation & Token Redaction]
    end

    subgraph VisionLayer [Vision-Language Engine]
        VLM_Adapter[VLM Adapter Interface]
        Gemini[Google Gemini 3.5 Flash-Lite / 3.6 & 3.7 Fallback]
        OpenRouter[OpenRouter Vision / Llama 3.2 / Qwen 2.5 VL / OpenAI]
        Ollama[Local Ollama / LLaVA]
        REST[Custom REST / FastAPI]
        StubVLM[Deterministic Stub Evaluator]
    end

    subgraph GroundingLayer [Domain Grounding, ReAct & SQL Recovery]
        KB[(Knowledge Base: 8 Policy Docs / 111 Clauses)]
        FAISS[(FAISS Vector Index)]
        RAGReAct[Single-Shot RAG + 3-Hop RAG-ReAct & Para IDs]
        FeedbackDB[(SQLite Store: data/feedback.db)]
        SQLReAct[Read-Only SQL-ReAct & Fuzzy LIKE Recovery]
    end

    subgraph OutputLayer [Structured Delivery & Fine-Tuning]
        Renderer[4-Section Card Renderer & Expandable ReAct Trace]
        DPO_Logger[Human-in-the-Loop Feedback Logger]
        TrainingJSONL[(data/fine_tuning_feedback.jsonl)]
    end

    Input --> Router
    Batch --> Router
    Creds -.-> Router
    Router --> DomainGate
    Router --> PersonaSel
    DomainGate --> VLM_Adapter
    VLM_Adapter --> Gemini & OpenRouter & Ollama & REST & StubVLM
    VLM_Adapter --> Router
    DomainGate --> RAGReAct
    RAGReAct <--> FAISS
    RAGReAct <--> KB
    Router --> SQLReAct
    SQLReAct <--> FeedbackDB
    RAGReAct --> Renderer
    SQLReAct --> Renderer
    Router --> Renderer
    Renderer --> UI
    UI --> DPO_Logger
    DPO_Logger --> TrainingJSONL
```

---

## Domain Capabilities

ClaimLens automatically infers the operational domain from the visual context and input prompt:

| Domain | Core Focus | Metrics & KPIs | Action Plan Output |
|---|---|---|---|
| **Automotive & Collision** | Panel intrusion, bumper crush, sheet metal buckling, glass fracture, frame alignment | Severity Badge, Repair Cost Range, Labor Hours, Anomaly Risk | Component breakdown, OEM repair procedures, sub-cost estimates |
| **Agricultural & Crops** | Crop blight, leaf lesions, canopy defoliation, fungal discoloration, growth stage | Foliage Impact %, Yield Risk %, Treatment Cost, Confidence | Affected foliage area, recommended biofungicide/sanitation actions |
| **Property & Structural** | Roof shingle loss, water ingress, wall fractures, siding degradation | Structural Risk Rating, Remediated Area, Sub-Cost | Structural element status, remediation procedure, building code alignment |
| **General Inspection** | Physical equipment defect classification, wear detection, object verification | Confidence Gauge, Observed State, Metric Status | Inspection findings, follow-up recommendations, status checklist |

---

## Persona Modes & Human-in-the-Loop Feedback

ClaimLens dynamically tailors reasoning and feedback criteria according to the selected user role:

- **Adjuster**: Technical damage inspection, repair procedures, parts replacement vs. repair trade-offs, labor hour realism, and damage codes.
- **Underwriter**: Risk exposure, policy exclusions, deductible calculation, total loss thresholds, and fraud/anomaly flags.
- **Customer Service**: Reassuring, empathetic tone, non-technical explanations, and clear next steps for policyholders.
- **Researcher / Demo**: Benchmark comparison, citation grounding, metric calculation consistency, and error rate tracking.

### Fine-Tuning Dataset Generation (SFT & DPO)

Every feedback submission records structured preference pairs directly into `data/fine_tuning_feedback.jsonl`:

```json
{
  "id": "ft_e192f93eca",
  "timestamp": "2026-09-05T07:06:18.520054Z",
  "persona": "Adjuster",
  "domain": "vehicle",
  "user_prompt": "Assess front bumper collision",
  "has_image": true,
  "response_text": "Front bumper crushed, repair cost $1,200 - $2,500.",
  "preference": "Accurate / Aligned",
  "tags": ["Accurate damage codes", "Fair labor / cost estimation"],
  "remarks": "Codes match OEM guide exactly.",
  "training_data": {
    "instruction": "Role: Adjuster. Query: Assess front bumper collision",
    "response": "Front bumper crushed, repair cost $1,200 - $2,500.",
    "chosen": "Front bumper crushed, repair cost $1,200 - $2,500.",
    "rejected": null,
    "critique": "Codes match OEM guide exactly.",
    "quality_rating": 1.0
  }
}
```

This dataset can be downloaded directly from the UI Settings panel and fed into fine-tuning frameworks such as Hugging Face `trl` (DPO / SFT) or Axolotl.

---

## Installation & Setup

### Prerequisites

- Python 3.10, 3.11, 3.12, or 3.13
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/ranjanaashish/ClaimLens.git
cd ClaimLens
```

### 2. Set Up Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment (Optional for Live Models)

Copy the environment template:

```bash
cp .env.example .env
```

To run with live Google Gemini models, obtain a free API key from [Google AI Studio](https://aistudio.google.com/) and paste it into `.env` or directly into the web UI Settings panel:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_VLM_MODEL=gemini-3.6-flash
LLM_MODEL=gemini-3.6-flash
```

*(Note: If no API key is supplied, ClaimLens runs in Stub mode with full interactive functionality.)*

### 5. Launch Application

```bash
streamlit run streamlit_app.py
```

Navigate to `http://localhost:8501` in your browser.

---

## Benchmark Integration (INS-MMBench)

ClaimLens supports evaluating large-scale datasets from **INS-MMBench**, the first multimodal benchmark for insurance intelligence:

1. **Batch Evaluation via Web UI**:
   - Open the **Import from Dataset File** drawer at the bottom of the chat interface.
   - Upload any `.tsv`, `.csv`, or `.xlsx` file containing an image column (supports Base64, URLs, or local file paths).
   - Select the number of rows to evaluate and click **Load & Assess All Rows**.

2. **Download Benchmark Datasets**:
   Run the automated Hugging Face downloader:
   ```bash
   python scripts/download_dataset.py
   ```

3. **Explore Quantitative Metrics**:
   Navigate to the **Eval Metrics** page to view interactive Plotly radar charts, confusion matrices, and category-level F1 scores compared against GPT-4V baselines.

---

## Project Structure

```
ClaimLens/
├── streamlit_app.py              # Application entry point & theme orchestrator
├── pages/
│   ├── chat.py                   # Primary chat interface & feedback engine
│   ├── 1_assessment.py           # Single-claim adjuster inspection workstation
│   ├── 2_knowledge_agent.py      # Standalone RAG conversational assistant
│   ├── 3_metrics.py              # Quantitative evaluation & radar charts
│   └── 4_batch_view.py           # Table review & batch evaluation dashboard
├── core/
│   ├── chat_engine.py              # Domain gating, SQL grounding & turn routing
│   ├── insqa_tools.py              # RAG-ReAct, SQL-ReAct, QAE distractors & losses
│   ├── vlm_adapter.py              # Vision backend adapter (Gemini, OpenRouter, Ollama, REST)
│   ├── rag_agent.py                # FAISS vector retriever & knowledge grounding
│   ├── response_renderer.py        # Domain-adaptive cards & expandable ReAct traces
│   ├── feedback_store.py           # SQLite store & DPO/SFT JSONL logger
│   ├── tsv_loader.py               # Batch TSV/CSV/Excel dataset loader
│   ├── llm_router.py               # Multi-provider LLM API router
│   └── schema.py                   # Dataclasses, taxonomies & PERSONA_DIRECTIVES
├── assets/
│   └── style_chat.css              # Custom CSS styling
├── data/
│   ├── knowledge_base/             # 8 domain policy, rubric & taxonomy files
│   ├── sample_images/              # Reference inspection images
│   ├── eval_results.json           # INS-MMBench evaluation results
│   ├── insqa_eval_results.json     # Clause QA & Database QA ReAct metrics
│   ├── ragas_eval_results.json     # Progressive RAGAS evaluation metrics
│   ├── feedback.db                 # SQLite claims & feedback store
│   └── fine_tuning_feedback.jsonl  # Logged DPO/SFT preference pairs
├── docs/
│   ├── figures/                    # System architecture & evaluation charts
│   └── PRD.md                      # Product Requirements Document
├── scripts/
│   ├── download_dataset.py         # INS-MMBench Hugging Face dataset downloader
│   ├── run_insqa_eval.py           # InsQABench Clause/SQL/Loss evaluation script
│   └── run_ragas_eval.py           # Staged RAGAS benchmark script
├── tests/
│   ├── test_chat_ui.py             # UI rendering & layout verification
│   ├── test_feedback_integration.py # DPO logging & feedback tests
│   ├── test_insqa_tools.py         # InsQABench ReAct & math unit suite
│   ├── test_rag_integration.py     # Vector retrieval & domain gating tests
│   └── test_tsv_loader.py          # Dataset ingestion unit tests
├── .env.example                    # Environment variable template
├── .gitignore                      # Git exclude rules
├── LICENSE                         # MIT License
└── requirements.txt                # Dependencies
```

---

## Automated Verification & Testing

To execute the CI test suites:

```bash
python tests/test_chat_ui.py
python tests/test_rag_integration.py
python tests/test_feedback_integration.py
python tests/test_tsv_loader.py
python tests/test_insqa_tools.py
```

---

## Security & Credential Hygiene

- **Server-Side Secret Isolation**: Host API keys resolve strictly inside backend modules (`core/llm_router.py`, `core/vlm_adapter.py`), while browser API inputs default to empty strings on the client.
- **Error Sanitization**: Exception messages strip key/token patterns before rendering in the UI.
- **Excluded Artifacts**: `.gitignore` excludes `.env`, virtual environments, and large binary artifacts.

---

## License

Distributed under the [MIT License](LICENSE). Copyright (c) 2026 Aashish Ranjan.
