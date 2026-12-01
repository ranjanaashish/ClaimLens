"""
core/chat_engine.py
===================
Routes a user prompt + optional image to the right backend
and returns a ChatResponse.

Routing logic:
  image attached → VLM assessment (Gemini Vision / stub / REST)
  no image + Q about damage/policy/claims → RAG knowledge agent
  no image + general → LLM free-form answer
"""
from __future__ import annotations

import re
import time
from typing import Any

from PIL import Image

from core.response_renderer import ChatResponse
from core.schema import get_persona_directive


# ---------------------------------------------------------------------------
# Keyword sets & helpers for routing
# ---------------------------------------------------------------------------

_DAMAGE_KEYWORDS = {
    "assess", "damage", "repair", "cost", "severity", "dent", "scratch",
    "bumper", "hood", "crash", "collision", "accident", "vehicle", "car",
    "claim", "claim code", "estimate", "insurance", "total loss", "fraud",
}

_POLICY_KEYWORDS = {
    "policy", "coverage", "deductible", "premium", "exclusion", "clause",
    "liability", "comprehensive", "collision coverage", "underwrite",
    "adjuster", "settlement", "subrogation", "indemnity",
}

_DB_QUERY_RE = re.compile(
    r"\b(?:feedback\s+(?:database|db|records?|entries|rows?|stats?|summary|logs?)|"
    r"(?:how\s+many|count|number\s+of|list|show|summarize)\s+(?:human\s+)?(?:feedback|overrides?|entries|records)|"
    r"overrides?\s+(?:in|from)\s+(?:the\s+)?(?:database|db|feedback)|"
    r"sqlite|sql-react|database\s+summary)\b",
    re.IGNORECASE,
)


def _trace_to_dicts(trace_steps: list[Any]) -> list[dict[str, Any]]:
    """Serialize ReActStep dataclass instances into UI-friendly dicts."""
    return [
        {
            "step": getattr(s, "step", idx + 1),
            "action_type": getattr(s, "action_type", "Step"),
            "thought": getattr(s, "thought", ""),
            "observation": getattr(s, "observation", ""),
        }
        for idx, s in enumerate(trace_steps or [])
    ]


def _has_keywords(text: str, kw_set: set[str]) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in kw_set)


def _sanitize_error(text: str) -> str:
    """Scrub sensitive API key patterns from error strings."""
    import re
    cleaned = str(text)
    cleaned = re.sub(r'(?:AQ\.[a-zA-Z0-9_-]{15,}|AIzaSy[a-zA-Z0-9_-]{20,}|sk-[a-zA-Z0-9_-]{20,})', '[REDACTED_API_KEY]', cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# VLM assessment turn
# ---------------------------------------------------------------------------

def _run_vlm(
    prompt: str,
    image: Image.Image,
    settings: dict[str, Any],
) -> ChatResponse:
    from core import vlm_adapter
    from core.schema import DAMAGE_CODES

    backend = settings.get("vlm_backend", "stub")
    gemini_key = settings.get("gemini_api_key") or None
    gemini_model = settings.get("gemini_vlm_model") or settings.get("gemini_model") or None
    openrouter_key = settings.get("openrouter_vlm_key") or settings.get("llm_api_key") or None
    openrouter_model = settings.get("openrouter_vlm_model") or "meta-llama/llama-3.2-11b-vision-instruct:free"
    openai_key = settings.get("openai_vlm_key") or settings.get("llm_api_key") or None
    openai_model = settings.get("openai_vlm_model") or "gpt-4o-mini"
    ollama_url = settings.get("ollama_base_url", "http://localhost:11434")
    ollama_model = settings.get("ollama_vlm_model") or "llava"
    rest_ep = settings.get("vlm_rest_endpoint") or None
    persona_label, _ = get_persona_directive(settings.get("rag_persona", "Adjuster"))

    try:
        result = vlm_adapter.assess_damage(
            image=image,
            backend=backend,
            gemini_api_key=gemini_key,
            gemini_model=gemini_model,
            openrouter_api_key=openrouter_key,
            openrouter_model=openrouter_model,
            openai_api_key=openai_key,
            openai_model=openai_model,
            ollama_base_url=ollama_url,
            ollama_model=ollama_model,
            rest_endpoint=rest_ep,
            user_prompt=prompt,
            persona=persona_label,
        )
    except Exception as exc:
        safe_exc = _sanitize_error(str(exc))
        if "429" in safe_exc or "quota" in safe_exc.lower():
            hint = (
                "Google Gemini free-tier quota reached for this model. "
                "In Settings, try switching the Vision Model to another flash model "
                "or switch backend to Stub."
            )
        else:
            hint = "Try switching to Stub mode or checking your API key in Settings."
        return ChatResponse(
            type="error",
            error_msg=f"Assessment failed: {safe_exc}. {hint}",
        )

    # Annotate image with bounding boxes
    try:
        annotated = vlm_adapter.draw_bboxes(image, result)
    except Exception:
        annotated = image

    # Build a domain-adaptive summary text
    domain = getattr(result, "domain", "vehicle") or "vehicle"
    cost = result.cost_range
    lo, hi = (int(cost[0]), int(cost[1])) if len(cost) >= 2 else (1500, 5000)

    if result.summary:
        summary = result.summary
    elif domain == "agriculture":
        summary = (
            f"Visual assessment of **{result.subject or 'plant/crop'}** identified "
            f"**{result.status_label or result.severity}**. "
            f"Estimated treatment cost: **${lo:,}–${hi:,}**."
        )
    elif domain == "vehicle":
        codes = result.damage_codes or []
        code_desc = ", ".join(DAMAGE_CODES.get(c, c) for c in codes[:4])
        summary = (
            f"**{result.severity}** damage detected. "
            f"{'Fraud indicators present. ' if result.fraud_flag else ''}"
            f"{'Low confidence — manual review recommended. ' if result.low_confidence_flag else ''}"
            f"Estimated repair: **${lo:,}–${hi:,}**. "
            f"Damage regions: {code_desc or 'None identified'}."
        )
    else:
        summary = f"Visual assessment of **{result.subject or 'specimen'}**: **{result.status_label or result.severity}**."

    # Ground VLM findings with InsQABench RAG-ReAct + legacy vector RAG when domain is vehicle
    rag_sources: list[str] = []
    rag_citations: list[dict] = []
    react_trace: list[dict[str, Any]] = []
    insqa_mode = ""
    if settings.get("enable_rag", True) and domain == "vehicle":
        damage_str = " ".join(result.damage_codes or [])
        rag_query = f"{damage_str} {result.severity} {prompt}"
        try:
            rr_engine = _get_rag_react_engine()
            rr_hits = rr_engine.run(rag_query)
            para_map = {p.para_id: p for p in rr_engine.paragraphs}
            for pid in rr_hits.cited_para_ids[:3]:
                para = para_map.get(pid)
                if para:
                    src_tag = f"{para.source} [Para ID {para.para_id}]"
                    rag_sources.append(src_tag)
                    rag_citations.append({
                        "source": f"{para.source} — {para.heading} [Para ID {para.para_id}]",
                        "snippet": para.text[:280] + ("…" if len(para.text) > 280 else ""),
                        "page": None,
                    })
            if rr_hits.trace:
                react_trace = _trace_to_dicts(rr_hits.trace)
                insqa_mode = f"RAG-ReAct ({rr_hits.iterations} hop{'s' if rr_hits.iterations != 1 else ''})"
        except Exception as e:
            print(f"[RAG-ReAct] VLM grounding notice: {e}")

        if not rag_citations:
            try:
                from core.rag_agent import retrieve_context
                _, cits = retrieve_context(rag_query, top_k=3)
                rag_sources = [c.source for c in cits]
                rag_citations = [c.to_dict() for c in cits]
            except Exception as e:
                print(f"[RAG] VLM grounding error: {e}")

    return ChatResponse(
        type="assessment",
        text=summary,
        result=result,
        annotated_image=annotated,
        sources=rag_sources,
        citations=rag_citations,
        metadata={
            "persona": persona_label,
            "insqa_mode": insqa_mode,
            "react_trace": react_trace,
        },
    )


# ---------------------------------------------------------------------------
# RAG / LLM text turn
# ---------------------------------------------------------------------------

_RAG_REACT_ENGINE = None


def _get_rag_react_engine():
    global _RAG_REACT_ENGINE
    if _RAG_REACT_ENGINE is None:
        from pathlib import Path
        from core.insqa_tools import RAGReActEngine
        kb_dir = Path(__file__).parent.parent / "data" / "knowledge_base"
        _RAG_REACT_ENGINE = RAGReActEngine(kb_dir, max_iterations=3, top_k_per_hop=3)
    return _RAG_REACT_ENGINE


def _run_llm(
    prompt: str,
    history: list[dict],
    settings: dict[str, Any],
) -> ChatResponse:
    from pathlib import Path
    provider = settings.get("llm_provider", "stub")
    model = settings.get("llm_model", "stub")
    api_key = settings.get("llm_api_key") or None
    ollama_url = settings.get("ollama_base_url", "http://localhost:11434")
    enable_rag = settings.get("enable_rag", True)
    persona_label, p_dir = get_persona_directive(settings.get("rag_persona", "Adjuster"))

    sources: list[str] = []
    citations_data: list[dict] = []
    react_trace: list[dict[str, Any]] = []
    insqa_modes: list[str] = []
    context = ""
    rr_answer = ""

    # 1. Retrieve domain knowledge via single-shot RAG + multi-hop RAG-ReAct
    if enable_rag:
        try:
            from core.rag_agent import retrieve_context
            context, cits = retrieve_context(prompt, top_k=3)
            sources = [c.source for c in cits]
            citations_data = [c.to_dict() for c in cits]
        except Exception as exc:
            print(f"[RAG] Context retrieval error: {exc}")

        if _has_keywords(prompt, _DAMAGE_KEYWORDS | _POLICY_KEYWORDS):
            try:
                rr_engine = _get_rag_react_engine()
                rr_hits = rr_engine.run(prompt)
                para_map = {p.para_id: p for p in rr_engine.paragraphs}
                existing_snips = {c.get("snippet", "")[:80] for c in citations_data}
                react_cits: list[dict[str, Any]] = []
                for pid in rr_hits.cited_para_ids[:3]:
                    para = para_map.get(pid)
                    if not para:
                        continue
                    src_tag = f"{para.source} [Para ID {para.para_id}]"
                    if src_tag not in sources:
                        sources.insert(0, src_tag)
                    snip = para.text[:280] + ("…" if len(para.text) > 280 else "")
                    if snip[:80] not in existing_snips:
                        react_cits.append({
                            "source": f"{para.source} — {para.heading} [Para ID {para.para_id}]",
                            "snippet": snip,
                            "page": None,
                        })
                if react_cits:
                    citations_data = react_cits + citations_data
                if rr_hits.answer:
                    rr_answer = rr_hits.answer
                    context = (context + "\n\n---\n\nInsQABench Multi-Hop Clause Trace:\n" + rr_hits.answer).strip()
                if rr_hits.trace:
                    react_trace.extend(_trace_to_dicts(rr_hits.trace))
                    insqa_modes.append(f"RAG-ReAct ({rr_hits.iterations} hop{'s' if rr_hits.iterations != 1 else ''})")
            except Exception as exc:
                print(f"[RAG-ReAct] Multi-hop retrieval notice: {exc}")

    # Optional structured Database QA augmentation via SQL-ReAct on feedback.db
    sql_context = ""
    db_path = Path(__file__).parent.parent / "data" / "feedback.db"
    if db_path.exists() and _DB_QUERY_RE.search(prompt):
        try:
            from core.insqa_tools import SQLReActEngine
            sql_eng = SQLReActEngine(db_path, max_iterations=2, preview_k=5)
            sql_res = sql_eng.run(prompt)
            if sql_res.row_count > 0:
                sql_context = (
                    f"Executed SQL: {sql_res.executed_sql}\n"
                    f"{sql_res.answer}"
                )
                if "feedback.db (SQL-ReAct)" not in sources:
                    sources.insert(0, "feedback.db (SQL-ReAct)")
                citations_data.insert(0, {
                    "source": f"feedback.db [SQL-ReAct · {sql_res.row_count} row(s)]",
                    "snippet": f"SQL: {sql_res.executed_sql} -> {sql_res.answer[:220]}",
                    "page": None,
                })
                if sql_res.trace:
                    react_trace.extend(_trace_to_dicts(sql_res.trace))
                insqa_modes.append(f"SQL-ReAct ({sql_res.iterations} iter)")
        except Exception as exc:
            print(f"[SQL-ReAct] DB lookup notice: {exc}")

    meta = {
        "persona": persona_label,
        "insqa_mode": " + ".join(insqa_modes),
        "react_trace": react_trace,
    }

    # In stub mode, surface real SQL-ReAct / RAG-ReAct output or persona-aware stub fallback
    if provider == "stub" or model == "stub":
        if sql_context:
            return ChatResponse(
                type="text",
                text=f"**[{persona_label}] Feedback Database Query Result (`feedback.db`)**\n\n{sql_context}",
                sources=sources or ["feedback.db"],
                citations=citations_data,
                metadata=meta,
            )
        if rr_answer and "No directly supporting insurance clause" not in rr_answer:
            return ChatResponse(
                type="text",
                text=f"**[{persona_label} View — InsQABench Grounded Answer]**\n\n{rr_answer}",
                sources=sources,
                citations=citations_data,
                metadata=meta,
            )
        try:
            from core.rag_agent import query
            answer_rag, stub_cits = query(
                question=prompt,
                persona=persona_label,
                llm_provider="stub",
                llm_model="stub",
            )
            return ChatResponse(
                type="text",
                text=f"**[{persona_label} Mode]** {answer_rag}",
                sources=sources or [c.source for c in stub_cits],
                citations=citations_data or [c.to_dict() for c in stub_cits],
                metadata=meta,
            )
        except Exception:
            pass

    # 2. Build persona-distinct, domain-aware system prompt
    system = (
        f"You are ClaimLens acting strictly as a {p_dir['role']} (Persona: {persona_label}).\n"
        f"TONE & VOICE: {p_dir['tone']}.\n"
        f"ANALYTICAL PRIORITY: {p_dir['focus']}.\n"
        f"REQUIRED FORMAT FOR THIS PERSONA:\n{p_dir['format_rule']}\n\n"
        "You cover vehicles/collision claims, agriculture/crops, and property/structural assessments. "
        "Stay factually accurate, never fabricate figures, and honor the persona's voice and structure."
    )
    if context and _has_keywords(prompt, _DAMAGE_KEYWORDS | _POLICY_KEYWORDS):
        system += (
            "\n\n--- VERIFIED INSURANCE KNOWLEDGE BASE EXCERPTS (with InsQABench Multi-Hop Para IDs) ---\n"
            f"{context}\n"
            "--- END KNOWLEDGE BASE EXCERPTS ---\n"
            "Ground your answer in these excerpts and reference the source filenames or [Para ID ...] where appropriate for this persona."
        )
    if sql_context:
        system += (
            "\n\n--- VERIFIED FEEDBACK DATABASE QUERY RESULT (feedback.db) ---\n"
            f"{sql_context}\n"
            "--- END FEEDBACK DATABASE RESULT ---\n"
            "Report ONLY the exact figures, counts, and breakdown returned above from feedback.db. Do not invent or extrapolate statistics not shown above."
        )

    messages = []
    messages.append({"role": "system", "content": system})
    for msg in history[-6:]:
        if msg.get("role") in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg.get("text", "")})
    messages.append({"role": "user", "content": prompt})

    try:
        from core.llm_router import chat
        full_key = api_key if provider in ("gemini", "openai", "openrouter", "anthropic") else None

        resp = chat(
            messages=messages,
            model=model,
            provider=provider,
            api_key=full_key,
            ollama_base_url=ollama_url,
        )

        if hasattr(resp, "__iter__") and not isinstance(resp, str):
            text = "".join(resp)
        else:
            text = str(resp)

    except Exception as exc:
        safe_exc = _sanitize_error(str(exc))
        text = (
            f"I couldn't reach the LLM ({provider}). "
            f"Error: {safe_exc}\n\n"
            "**Try switching to Stub mode** in the settings panel, "
            "or check your API key in Settings."
        )

    return ChatResponse(
        type="text",
        text=text,
        sources=sources,
        citations=citations_data,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def process_turn(
    prompt: str,
    image: Image.Image | None,
    history: list[dict],
    settings: dict[str, Any],
) -> ChatResponse:
    """
    Route a user turn to the correct backend and return a ChatResponse.

    Parameters
    ----------
    prompt   : User's text message
    image    : Uploaded PIL image (or None)
    history  : Previous messages [{"role":..., "text":..., "type":...}]
    settings : dict with vlm_backend, gemini_api_key, llm_provider, etc.
    """
    prompt = (prompt or "").strip()

    if not prompt and image is None:
        return ChatResponse(type="error", error_msg="Please type a message or attach an image.")

    # ── Image attached → always assess ──────────────────────────────────────
    if image is not None:
        if not prompt:
            prompt = "Assess this image and provide a factual breakdown with key figures and summary."
        return _run_vlm(prompt, image, settings)

    # ── No image, damage keywords → ask to attach image ─────────────────────
    if _has_keywords(prompt, _DAMAGE_KEYWORDS) and "what" not in prompt.lower():
        # If user says "assess this" with no image, nudge them
        short_words = len(prompt.split()) < 8
        imperative = any(
            prompt.lower().startswith(v)
            for v in ("assess", "check", "analyse", "analyze", "evaluate")
        )
        if short_words and imperative:
            return ChatResponse(
                type="text",
                text=(
                    "To assess vehicle damage, please **attach an image** using the 📎 button below.\n\n"
                    "You can upload:\n"
                    "- A photo of the damaged vehicle\n"
                    "- A row from the INS-MMBench TSV dataset\n"
                    "- Any JPEG / PNG image"
                ),
            )

    # ── Everything else → LLM / RAG ──────────────────────────────────────────
    return _run_llm(prompt, history, settings)
