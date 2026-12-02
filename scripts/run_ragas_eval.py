"""
scripts/run_ragas_eval.py
=========================
Computes canonical RAGAS metrics (Es et al., 2023):
  - Faithfulness (claim grounding in retrieved context)
  - Answer Relevancy (reverse-question cosine similarity via all-MiniLM-L6-v2)
  - Context Precision (rank-weighted chunk relevance)
  - Context Recall (ground-truth statement attribution in context)
  - Mean RAGAS Composite Score

Evaluates 4 progressive stages of ClaimLens on the 10-query insurance Clause QA benchmark:
  Stage 0: Base LLM (Zero-Shot Gemini 3.5 Flash-Lite, No RAG)
  Stage 1: Initial ClaimLens Baseline (Single-Shot RAG, top_k=3)
  Stage 2: ClaimLens + InsQABench RAG-ReAct (Multi-Hop Engine)
  Stage 3: ClaimLens Full Hybrid (RAG-ReAct + Single-Shot + Persona Directives)
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Load .env
env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import google.generativeai as genai
from sentence_transformers import SentenceTransformer

from core import chat_engine, rag_agent
from core.insqa_tools import RAGReActEngine
from core.llm_router import chat

KB_DIR = ROOT / "data" / "knowledge_base"
OUT_JSON = ROOT / "data" / "ragas_eval_results.json"

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = "gemini-3.5-flash-lite"

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is required in .env to run live RAGAS evaluation.")

genai.configure(api_key=API_KEY)
EMBED_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def _load_clause_benchmark() -> list[dict[str, str]]:
    src = (ROOT / "scripts" / "run_insqa_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "CLAUSE_BENCHMARK":
                    return ast.literal_eval(node.value)
    raise RuntimeError("CLAUSE_BENCHMARK not found in scripts/run_insqa_eval.py")


CLAUSE_BENCHMARK = _load_clause_benchmark()


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _call_chat_retry(messages: list[dict[str, str]]) -> str:
    for attempt in range(4):
        try:
            ans = chat(messages=messages, model=MODEL_NAME, provider="gemini", api_key=API_KEY, temperature=0.1)
            return str(ans)
        except Exception as exc:
            if attempt == 3:
                raise exc
            wait = 2.5 * (attempt + 1)
            print(f"  [Retry chat {attempt+1}/3 after {wait}s] {str(exc)[:80]}")
            time.sleep(wait)
    return ""


def _judge_json(prompt: str) -> dict[str, Any]:
    """Unified Gemini RAGAS evaluator call with retries and safe JSON parsing."""
    model = genai.GenerativeModel(MODEL_NAME)
    cfg = genai.types.GenerationConfig(
        temperature=0.0,
        max_output_tokens=1024,
        response_mime_type="application/json",
    )
    for attempt in range(4):
        try:
            resp = model.generate_content(prompt, generation_config=cfg, request_options={"timeout": 25})
            raw = (resp.text or "").strip()
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                return json.loads(m.group(0))
            return json.loads(raw)
        except Exception as exc:
            if attempt == 3:
                print(f"  [Judge fallback] {str(exc)[:80]}")
                return {}
            time.sleep(2.0 * (attempt + 1))
    return {}


def _generate_answer_stage0(query: str) -> tuple[str, list[dict[str, str]]]:
    """Stage 0: Pure LLM without RAG context."""
    messages = [
        {
            "role": "system",
            "content": "You are an insurance QA assistant. Answer concisely and factually based on your general knowledge.",
        },
        {"role": "user", "content": query},
    ]
    return _call_chat_retry(messages), []


def _generate_answer_stage1(query: str) -> tuple[str, list[dict[str, str]]]:
    """Stage 1: Initial ClaimLens Single-Shot RAG baseline."""
    ctx_text, ctx_cits = rag_agent.retrieve_context(query, top_k=3)
    contexts = [{"source": c.source, "text": c.snippet} for c in ctx_cits]
    messages = [
        {
            "role": "system",
            "content": (
                "You are ClaimLens initial RAG assistant. Use ONLY the provided excerpts to answer the question.\n\n"
                f"Context:\n{ctx_text}"
            ),
        },
        {"role": "user", "content": query},
    ]
    return _call_chat_retry(messages), contexts


def _generate_answer_stage2(query: str, rr_engine: RAGReActEngine) -> tuple[str, list[dict[str, str]]]:
    """Stage 2: ClaimLens + InsQABench RAG-ReAct multi-hop retrieval."""
    res = None
    for attempt in range(3):
        try:
            res = rr_engine.run(query, llm_provider="gemini", llm_model=MODEL_NAME, llm_api_key=API_KEY)
            break
        except Exception:
            time.sleep(2.5 * (attempt + 1))
    if res is None:
        res = rr_engine.run(query)
    para_map = {p.para_id: p for p in rr_engine.paragraphs}
    contexts = []
    for pid in res.cited_para_ids:
        p = para_map.get(pid)
        if p:
            contexts.append({"source": p.source, "text": p.text})
    return res.answer, contexts


def _generate_answer_stage3(query: str) -> tuple[str, list[dict[str, str]]]:
    """Stage 3: Current Full Hybrid ClaimLens (RAG-ReAct + Single-Shot + PERSONA_DIRECTIVES)."""
    for attempt in range(3):
        resp = chat_engine.process_turn(
            prompt=query,
            image=None,
            history=[],
            settings={
                "llm_provider": "gemini",
                "llm_model": MODEL_NAME,
                "llm_api_key": API_KEY,
                "enable_rag": True,
                "rag_persona": "Researcher / Demo",
            },
        )
        if not resp.text.startswith("I couldn't reach the LLM"):
            contexts = [{"source": c.get("source", ""), "text": c.get("snippet", "")} for c in (resp.citations or [])]
            return resp.text, contexts
        time.sleep(2.5 * (attempt + 1))
    contexts = [{"source": c.get("source", ""), "text": c.get("snippet", "")} for c in (resp.citations or [])]
    return resp.text, contexts


def _score_ragas_item(
    query: str,
    answer: str,
    contexts: list[dict[str, str]],
    target_source: str,
    reference: str,
) -> dict[str, float]:
    """Compute the 4 canonical RAGAS metrics for one QA sample."""
    # 1. Context Precision@K (rank-weighted relevance)
    if not contexts:
        ctx_precision = 0.0
    else:
        ref_emb = EMBED_MODEL.encode(reference, normalize_embeddings=True)
        rel_flags = []
        for c in contexts:
            src_match = target_source.lower() in c["source"].lower()
            c_emb = EMBED_MODEL.encode(c["text"], normalize_embeddings=True)
            sim = _cosine(ref_emb, c_emb)
            rel_flags.append(1 if (src_match and sim >= 0.30) or sim >= 0.45 else 0)
        if sum(rel_flags) == 0:
            ctx_precision = 0.0
        else:
            prec_at_k = [sum(rel_flags[: k + 1]) / (k + 1) for k in range(len(rel_flags)) if rel_flags[k] == 1]
            ctx_precision = float(sum(prec_at_k) / sum(rel_flags))

    # 2. Combined RAGAS Judge (NLI Faithfulness + Context Recall + Reverse Questions for Answer Relevancy)
    if not contexts:
        faithfulness = 0.0
        ctx_recall = 0.0
        j_prompt = (
            "Generate 3 concise candidate user questions directly answered by ANSWER.\n"
            'Return ONLY valid JSON: {"questions": ["q1", "q2", "q3"]}.\n\n'
            f"ANSWER:\n{answer[:2000]}"
        )
        verdict = _judge_json(j_prompt)
    else:
        ctx_joined = "\n\n".join(f"[{i+1}] ({c['source']}): {c['text']}" for i, c in enumerate(contexts))
        j_prompt = (
            "Perform strict RAGAS evaluation in one JSON object:\n"
            "1. Faithfulness: break ANSWER into atomic factual statements (max 8); count how many are strictly supported by RETRIEVED_CONTEXT.\n"
            "2. Context Recall: break REFERENCE into atomic statements (max 6); count how many are attributable to RETRIEVED_CONTEXT.\n"
            "3. Questions: generate 3 concise questions directly answered by ANSWER.\n"
            'Return ONLY JSON: {"ans_total": int, "ans_supported": int, "ref_total": int, "ref_supported": int, "questions": ["q1","q2","q3"]}.\n\n'
            f"RETRIEVED_CONTEXT:\n{ctx_joined}\n\n"
            f"ANSWER:\n{answer[:2200]}\n\n"
            f"REFERENCE:\n{reference}"
        )
        verdict = _judge_json(j_prompt)
        at = max(int(verdict.get("ans_total", 1) or 1), 1)
        asup = min(max(int(verdict.get("ans_supported", 0) or 0), 0), at)
        rt = max(int(verdict.get("ref_total", 1) or 1), 1)
        rsup = min(max(int(verdict.get("ref_supported", 0) or 0), 0), rt)
        faithfulness = asup / at
        ctx_recall = rsup / rt

    gen_qs = [str(x).strip() for x in (verdict.get("questions") or []) if str(x).strip()][:3]
    q_emb = EMBED_MODEL.encode(query, normalize_embeddings=True)
    if gen_qs:
        g_embs = EMBED_MODEL.encode(gen_qs, normalize_embeddings=True)
        ans_relevancy = float(np.mean([max(0.0, _cosine(q_emb, ge)) for ge in g_embs]))
    else:
        a_emb = EMBED_MODEL.encode(answer[:1000], normalize_embeddings=True)
        ans_relevancy = max(0.0, _cosine(q_emb, a_emb))

    ragas_mean = (faithfulness + ans_relevancy + ctx_precision + ctx_recall) / 4.0
    return {
        "faithfulness": round(faithfulness * 100, 2),
        "answer_relevancy": round(ans_relevancy * 100, 2),
        "context_precision": round(ctx_precision * 100, 2),
        "context_recall": round(ctx_recall * 100, 2),
        "ragas_score": round(ragas_mean * 100, 2),
    }


def main():
    rr_engine = RAGReActEngine(KB_DIR, max_iterations=3, top_k_per_hop=3)

    stages = [
        ("Stage 0: Base LLM (No RAG)", lambda q: _generate_answer_stage0(q)),
        ("Stage 1: Initial ClaimLens (Single-Shot RAG)", lambda q: _generate_answer_stage1(q)),
        ("Stage 2: ClaimLens + InsQABench (RAG-ReAct)", lambda q: _generate_answer_stage2(q, rr_engine)),
        ("Stage 3: Full Hybrid ClaimLens (RAG-ReAct + Persona)", lambda q: _generate_answer_stage3(q)),
    ]

    results: dict[str, Any] = {
        "n_queries": len(CLAUSE_BENCHMARK),
        "judge_model": MODEL_NAME,
        "embedder": "all-MiniLM-L6-v2",
        "stages": [],
    }

    for stage_name, fn in stages:
        print(f"\n=== Running {stage_name} ===")
        rows = []
        for idx, item in enumerate(CLAUSE_BENCHMARK, 1):
            ans, ctxs = fn(item["query"])
            time.sleep(0.8)
            sc = _score_ragas_item(item["query"], ans, ctxs, item["target_source"], item["reference"])
            rows.append(sc)
            print(
                f"  [{idx}/10] F={sc['faithfulness']:.1f} AR={sc['answer_relevancy']:.1f} "
                f"CP={sc['context_precision']:.1f} CR={sc['context_recall']:.1f} -> RAGAS={sc['ragas_score']:.1f}"
            )
            time.sleep(0.8)

        summary = {
            "stage": stage_name,
            "faithfulness": round(float(np.mean([r["faithfulness"] for r in rows])), 2),
            "answer_relevancy": round(float(np.mean([r["answer_relevancy"] for r in rows])), 2),
            "context_precision": round(float(np.mean([r["context_precision"] for r in rows])), 2),
            "context_recall": round(float(np.mean([r["context_recall"] for r in rows])), 2),
            "ragas_score": round(float(np.mean([r["ragas_score"] for r in rows])), 2),
            "per_query": rows,
        }
        results["stages"].append(summary)
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"  SUMMARY: {summary['stage']} -> F={summary['faithfulness']} AR={summary['answer_relevancy']} "
            f"CP={summary['context_precision']} CR={summary['context_recall']} | RAGAS={summary['ragas_score']}"
        )

    print(f"\nSaved RAGAS evaluation results to: {OUT_JSON}")


if __name__ == "__main__":
    main()
