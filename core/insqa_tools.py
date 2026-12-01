"""
core/insqa_tools.py
===================
Additive mathematical, retrieval, structured-query, and evaluation tools
derived from:
    "InsQABench: Benchmarking Chinese Insurance Domain Question Answering
     with Large Language Models" (Ding et al., 2025, arXiv:2501.10943v1).

Designed as a strictly non-invasive extension to ClaimLens:
  1. Rule-enhanced insurance clause parser (`parse_clause_paragraphs`)
  2. Cosine-similarity hard-negative distractor selector (`select_distractor_candidates`)
  3. RAG-ReAct iterative retrieval-reasoning engine (`RAGReActEngine`)
  4. SQL-ReAct iterative database QA engine over SQLite (`SQLReActEngine`)
  5. Mathematical evaluation metrics (`token_precision_recall_f1`, `rouge_1`,
     `rouge_l`, `evidence_hit_mrr`, `dual_objective_loss`,
     `rubric_model_score`)

Works cleanly both offline (deterministic heuristic mode) and with live LLMs
via `core.llm_router` without modifying any existing project files.
"""
from __future__ import annotations

import math
import random
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ClauseParagraph:
    """Structured paragraph chunk parsed from an insurance document."""

    para_id: int
    source: str
    heading: str
    text: str
    char_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QAEExample:
    """Clause QAE candidate pool item matching InsQABench (x_i, c_i | y_i, e_i)."""

    question: str
    reference_answer: str
    ground_truth_id: int
    ground_truth_source: str
    candidates: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReActStep:
    """Single step trace in SQL-ReAct or RAG-ReAct."""

    step: int
    thought: str
    action_type: str  # "SQL" | "Retrieve" | "AnswerReady" | "Answer"
    action_payload: str
    observation: str


@dataclass
class SQLReActResult:
    """Structured output from SQLReActEngine."""

    question: str
    answer: str
    executed_sql: list[str]
    row_count: int
    rows_preview: list[dict[str, Any]]
    iterations: int
    trace: list[ReActStep] = field(default_factory=list)


@dataclass
class RAGReActResult:
    """Structured output from RAGReActEngine."""

    question: str
    answer: str
    cited_para_ids: list[int]
    cited_sources: list[str]
    iterations: int
    answer_ready: bool
    trace: list[ReActStep] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Rule-enhanced Clause Parsing & Cosine Hard-Negative Mining
# ---------------------------------------------------------------------------

_NOISE_HEADING_PATTERNS = (
    "table of contents",
    "appendix",
    "index of terms",
    "revision history",
)


def parse_clause_paragraphs(
    kb_dir: str | Path,
    min_chars: int = 80,
) -> list[ClauseParagraph]:
    """
    Parse insurance KB documents into coherent paragraph-level chunks with
    traceable IDs (`para_id`), section headings, and rule-based filtering of
    table-of-contents / separator noise (Section 4.3 & Fig. 4 Step 1).
    """
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        return []

    paragraphs: list[ClauseParagraph] = []
    next_id = 1

    for doc_file in sorted(kb_path.glob("*.txt")):
        raw = doc_file.read_text(encoding="utf-8", errors="ignore")
        blocks = re.split(r"\n\s*\n+", raw)
        current_heading = doc_file.stem.replace("_", " ").title()

        for blk in blocks:
            cleaned = re.sub(r"\s+", " ", blk).strip()
            if not cleaned:
                continue
            # Skip divider bars or table-of-contents/appendix metadata
            if set(cleaned) <= {"=", "-", "_", "*", "#"}:
                continue
            lower = cleaned.lower()
            if any(pat in lower for pat in _NOISE_HEADING_PATTERNS) and len(cleaned) < 120:
                continue

            # Track short all-caps / numbered headings to attach context
            if len(cleaned) < min_chars and (
                cleaned.endswith(":")
                or re.match(r"^(\d+(\.\d+)*|[A-Z][A-Z0-9\s\-/]{3,})$", cleaned)
            ):
                current_heading = cleaned.rstrip(":")
                continue

            if len(cleaned) < min_chars:
                continue

            paragraphs.append(
                ClauseParagraph(
                    para_id=next_id,
                    source=doc_file.name,
                    heading=current_heading,
                    text=cleaned,
                    char_count=len(cleaned),
                )
            )
            next_id += 1

    return paragraphs


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric word tokenizer."""
    return re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?", text.lower())


def cosine_text_similarity(text_a: str, text_b: str) -> float:
    """Compute TF cosine similarity in [0, 1] between two text passages."""
    toks_a = _tokenize(text_a)
    toks_b = _tokenize(text_b)
    if not toks_a or not toks_b:
        return 0.0

    ca = Counter(toks_a)
    cb = Counter(toks_b)
    common = set(ca.keys()) & set(cb.keys())
    dot = sum(ca[t] * cb[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def select_distractor_candidates(
    ground_truth: ClauseParagraph,
    corpus: list[ClauseParagraph],
    num_distractors: int = 5,
    max_cosine_sim: float = 0.8,
    min_chars: int = 80,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Construct a shuffled Clause QAE candidate pool containing the ground-truth
    paragraph plus `num_distractors` paragraphs whose cosine similarity to the
    ground truth is strictly below `max_cosine_sim` (tau = 0.8 in InsQABench Fig. 4).
    """
    eligible = [
        p
        for p in corpus
        if p.para_id != ground_truth.para_id
        and p.char_count >= min_chars
        and cosine_text_similarity(ground_truth.text, p.text) < max_cosine_sim
    ]

    rng = random.Random(seed + ground_truth.para_id)
    chosen_distractors = rng.sample(eligible, min(num_distractors, len(eligible)))

    pool = [
        {
            "id": ground_truth.para_id,
            "source": ground_truth.source,
            "heading": ground_truth.heading,
            "text": ground_truth.text,
            "is_ground_truth": True,
        }
    ]
    for d in chosen_distractors:
        pool.append(
            {
                "id": d.para_id,
                "source": d.source,
                "heading": d.heading,
                "text": d.text,
                "is_ground_truth": False,
            }
        )

    rng.shuffle(pool)
    return pool


# ---------------------------------------------------------------------------
# 2. RAG-ReAct Iterative Clause Retrieval & Reasoning Engine
# ---------------------------------------------------------------------------

class RAGReActEngine:
    """
    Iterative Retrieval-Augmented Generation with ReAct feedback
    (InsQABench Section 3.3):
      <Thought> -> <Retrieve> -> <RetrieveResult> -> ... -> <AnswerReady>
    """

    def __init__(
        self,
        kb_dir: str | Path,
        max_iterations: int = 3,
        top_k_per_hop: int = 3,
    ) -> None:
        self.paragraphs = parse_clause_paragraphs(kb_dir)
        self.max_iterations = max_iterations
        self.top_k_per_hop = top_k_per_hop
        self._idf = self._compute_idf(self.paragraphs)

    @staticmethod
    def _compute_idf(paragraphs: list[ClauseParagraph]) -> dict[str, float]:
        n_docs = max(len(paragraphs), 1)
        df: Counter[str] = Counter()
        for p in paragraphs:
            df.update(set(_tokenize(p.text + " " + p.heading + " " + p.source)))
        return {
            term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }

    def _score_paragraph(self, query_tokens: list[str], p: ClauseParagraph) -> float:
        doc_tokens = _tokenize(p.text + " " + p.heading + " " + p.source)
        if not doc_tokens or not query_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        score = 0.0
        for qt in set(query_tokens):
            if qt in tf:
                tf_norm = 1.0 + math.log(tf[qt])
                score += tf_norm * self._idf.get(qt, 1.0)
        # Mild boost if query terms match section heading
        heading_tokens = set(_tokenize(p.heading))
        overlap_h = len(set(query_tokens) & heading_tokens)
        score += 0.75 * overlap_h
        return score

    def retrieve(self, query_text: str, top_k: int | None = None) -> list[tuple[float, ClauseParagraph]]:
        k = top_k or self.top_k_per_hop
        q_toks = [t for t in _tokenize(query_text) if len(t) > 2]
        if not q_toks:
            q_toks = _tokenize(query_text)
        scored = [(self._score_paragraph(q_toks, p), p) for p in self.paragraphs]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [(s, p) for s, p in scored[:k] if s > 0.0]

    @staticmethod
    def _expand_query(question: str, retrieved: list[ClauseParagraph]) -> str:
        """
        Extract salient domain terms from top retrieved chunks when a second
        retrieval hop is needed to capture cross-referenced rules/clauses.
        """
        q_set = set(_tokenize(question))
        freq: Counter[str] = Counter()
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "are", "was",
            "were", "will", "shall", "under", "must", "not", "all", "any", "into",
            "policy", "claim", "damage", "insurance",
        }
        for p in retrieved:
            for tok in _tokenize(p.text):
                if len(tok) > 3 and tok not in q_set and tok not in stop:
                    freq[tok] += 1
        expansions = [term for term, _ in freq.most_common(4)]
        return (question + " " + " ".join(expansions)).strip()

    @staticmethod
    def _coverage_ratio(question: str, evidence: list[ClauseParagraph]) -> float:
        q_terms = {t for t in _tokenize(question) if len(t) > 3}
        if not q_terms or not evidence:
            return 0.0
        ev_terms: set[str] = set()
        for p in evidence:
            ev_terms.update(_tokenize(p.text + " " + p.heading))
        return len(q_terms & ev_terms) / len(q_terms)

    def run(
        self,
        question: str,
        llm_provider: str = "stub",
        llm_model: str = "stub",
        llm_api_key: str | None = None,
    ) -> RAGReActResult:
        """
        Execute multi-hop RAG-ReAct loop, yielding traceable chunk IDs
        and grounded answer text.
        """
        trace: list[ReActStep] = []
        collected: dict[int, ClauseParagraph] = {}
        current_query = question
        answer_ready = False
        used_iterations = 0

        for step_idx in range(1, self.max_iterations + 1):
            used_iterations = step_idx
            thought = (
                f"Hop {step_idx}: Retrieve clause evidence for '{current_query[:80]}'."
            )
            hits = self.retrieve(current_query, top_k=self.top_k_per_hop)
            for _, para in hits:
                collected[para.para_id] = para

            obs_summary = "; ".join(
                f"[ID:{p.para_id} {p.source}] {p.text[:90]}..." for _, p in hits
            ) or "No matching chunks found."
            trace.append(
                ReActStep(
                    step=step_idx,
                    thought=thought,
                    action_type="Retrieve",
                    action_payload=current_query,
                    observation=obs_summary,
                )
            )

            cov = self._coverage_ratio(question, list(collected.values()))
            if cov >= 0.65 and len(collected) >= 2:
                answer_ready = True
                trace.append(
                    ReActStep(
                        step=step_idx,
                        thought=f"Term coverage {cov:.2f} satisfies sufficiency threshold; emitting <AnswerReady>.",
                        action_type="AnswerReady",
                        action_payload="<AnswerReady>",
                        observation=f"{len(collected)} grounded paragraphs collected.",
                    )
                )
                break

            if hits:
                current_query = self._expand_query(question, [p for _, p in hits])

        ordered_evidence = sorted(
            collected.values(),
            key=lambda p: self._score_paragraph(_tokenize(question), p),
            reverse=True,
        )[:4]
        cited_ids = [p.para_id for p in ordered_evidence]
        cited_sources = list(dict.fromkeys(p.source for p in ordered_evidence))

        # Optional live LLM synthesis grounded strictly on collected evidence
        if llm_provider != "stub" and llm_model != "stub" and ordered_evidence:
            try:
                from core.llm_router import chat
                ev_block = "\n\n".join(
                    f"[Para ID {p.para_id} | {p.source} | {p.heading}]\n{p.text}"
                    for p in ordered_evidence
                )
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are ClaimLens Clause QA (RAG-ReAct mode). Answer strictly using "
                            "the retrieved paragraphs and cite [Para ID <id>] for every claim."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Evidence:\n{ev_block}\n\nQuestion: {question}",
                    },
                ]
                resp = chat(
                    messages=messages,
                    model=llm_model,
                    provider=llm_provider,
                    api_key=llm_api_key,
                    stream=False,
                )
                answer = str(resp).strip()
                if answer:
                    return RAGReActResult(
                        question=question,
                        answer=answer,
                        cited_para_ids=cited_ids,
                        cited_sources=cited_sources,
                        iterations=used_iterations,
                        answer_ready=answer_ready,
                        trace=trace,
                    )
            except Exception:
                pass

        # Deterministic grounded synthesis (zero external dependency)
        if not ordered_evidence:
            answer = (
                "No directly supporting insurance clause was retrieved from the current "
                "knowledge base for this query."
            )
        else:
            lead = ordered_evidence[0]
            supporting = " ".join(
                f"[Para ID {p.para_id} | {p.source}] {p.text}"
                for p in ordered_evidence[:2]
            )
            answer = (
                f"<AnswerReady> Based on {lead.source} ({lead.heading}), "
                f"{supporting}"
            )

        return RAGReActResult(
            question=question,
            answer=answer,
            cited_para_ids=cited_ids,
            cited_sources=cited_sources,
            iterations=used_iterations,
            answer_ready=answer_ready,
            trace=trace,
        )


# ---------------------------------------------------------------------------
# 3. SQL-ReAct Iterative Database QA Engine (over SQLite)
# ---------------------------------------------------------------------------

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


class SQLReActEngine:
    """
    Safe iterative Text-to-SQL ReAct engine (InsQABench Section 3.2):
      <Thought> -> <SQL>SELECT ...</SQL> -> <ExecuteResult> -> ... -> <Answer>
    Includes:
      - Read-only SELECT enforcement (prevents SQL mutation/injection)
      - Bounded row post-processing (returns total row count + first k rows)
      - Automatic fuzzy LIKE refinement when an exact filter returns empty []
    """

    def __init__(
        self,
        db_path: str | Path,
        max_iterations: int = 3,
        preview_k: int = 5,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_iterations = max_iterations
        self.preview_k = preview_k

    @staticmethod
    def validate_readonly_sql(sql: str) -> str:
        cleaned = sql.strip().rstrip(";")
        if not cleaned.upper().startswith("SELECT"):
            raise ValueError(f"Only SELECT statements are permitted in SQL-ReAct: {sql!r}")
        if _FORBIDDEN_SQL_RE.search(cleaned):
            raise ValueError(f"Forbidden SQL keyword detected: {sql!r}")
        if ";" in cleaned:
            raise ValueError("Multiple semicolon-separated statements are disallowed.")
        return cleaned

    def execute_sql(self, sql: str) -> tuple[int, list[dict[str, Any]]]:
        """Execute validated SELECT SQL and apply Section 3.2 bounded post-processing."""
        safe_sql = self.validate_readonly_sql(sql)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            cur.execute(safe_sql)
            all_rows = [dict(r) for r in cur.fetchall()]
            return len(all_rows), all_rows[: self.preview_k]
        finally:
            conn.close()

    def get_schema_summary(self) -> dict[str, list[str]]:
        """Inspect table names and columns from the SQLite database."""
        if not self.db_path.exists():
            return {}
        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cur.fetchall() if not r[0].startswith("sqlite_")]
            schema: dict[str, list[str]] = {}
            for tbl in tables:
                cur.execute(f"PRAGMA table_info({tbl})")
                schema[tbl] = [col[1] for col in cur.fetchall()]
            return schema
        finally:
            conn.close()

    @staticmethod
    def _relax_exact_equals_to_like(sql: str) -> str | None:
        """
        Convert exact equality predicates (`col = 'Value'`) into fuzzy
        `LOWER(col) LIKE '%value%'` when exact matching yields empty results
        (InsQABench Fig. 2 Database QA refinement).
        """
        pattern = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*'([^']+)'")
        matches = pattern.findall(sql)
        if not matches:
            return None

        relaxed = sql
        for col, val in matches:
            tokens = [t for t in re.split(r"\s+", val.strip()) if len(t) >= 2]
            fuzzy_pat = "%".join(tokens) if tokens else val.strip()
            relaxed = pattern.sub(f"LOWER({col}) LIKE LOWER('%{fuzzy_pat}%')", relaxed, count=1)
        return relaxed

    def run(
        self,
        question: str,
        initial_sql: str | None = None,
    ) -> SQLReActResult:
        """
        Execute an iterative SQL-ReAct query cycle with automatic fuzzy fallback
        if initial exact matching returns zero rows.
        """
        schema = self.get_schema_summary()
        trace: list[ReActStep] = []
        executed: list[str] = []

        if initial_sql is None:
            # Build default schema-grounded exploratory SQL
            if "feedback" in schema:
                q_lower = question.lower()
                if "count" in q_lower or "how many" in q_lower:
                    initial_sql = (
                        "SELECT persona, accepted, COUNT(*) AS record_count "
                        "FROM feedback GROUP BY persona, accepted"
                    )
                elif "severity" in q_lower:
                    initial_sql = (
                        "SELECT claim_id, persona, adjuster_severity, adjuster_cost_low, adjuster_cost_high "
                        "FROM feedback ORDER BY id DESC"
                    )
                else:
                    initial_sql = (
                        "SELECT id, claim_id, persona, accepted, adjuster_severity, override_reason "
                        "FROM feedback ORDER BY id DESC"
                    )
            elif schema:
                first_tbl = next(iter(schema))
                initial_sql = f"SELECT * FROM {first_tbl}"
            else:
                return SQLReActResult(
                    question=question,
                    answer="No relational tables found in the target SQLite database.",
                    executed_sql=[],
                    row_count=0,
                    rows_preview=[],
                    iterations=0,
                    trace=[],
                )

        candidate_sql = initial_sql
        final_count = 0
        final_rows: list[dict[str, Any]] = []

        for step_idx in range(1, self.max_iterations + 1):
            thought = (
                f"Step {step_idx}: Execute read-only SQL query against schema tables "
                f"{list(schema.keys())} and verify row count."
            )
            try:
                executed.append(candidate_sql)
                row_count, rows_preview = self.execute_sql(candidate_sql)
                obs = f"row_count={row_count}; preview={rows_preview[:2]}"
            except Exception as exc:
                trace.append(
                    ReActStep(
                        step=step_idx,
                        thought=thought,
                        action_type="SQL",
                        action_payload=candidate_sql,
                        observation=f"SQL Error: {exc}",
                    )
                )
                break

            trace.append(
                ReActStep(
                    step=step_idx,
                    thought=thought,
                    action_type="SQL",
                    action_payload=candidate_sql,
                    observation=obs,
                )
            )

            if row_count > 0:
                final_count = row_count
                final_rows = rows_preview
                trace.append(
                    ReActStep(
                        step=step_idx,
                        thought="Query returned non-empty structured records; ready to synthesize answer.",
                        action_type="Answer",
                        action_payload=f"<Answer>Found {row_count} matching records.</Answer>",
                        observation="Terminated successfully.",
                    )
                )
                break

            # Empty result set -> apply InsQABench fuzzy entity refinement
            relaxed = self._relax_exact_equals_to_like(candidate_sql)
            if relaxed and relaxed != candidate_sql:
                candidate_sql = relaxed
            else:
                break

        if final_count > 0:
            answer = (
                f"SQL-ReAct retrieved {final_count} matching record(s) "
                f"(top {len(final_rows)} shown): {final_rows}"
            )
        else:
            answer = "No matching records found in the structured database after iterative SQL refinement."

        return SQLReActResult(
            question=question,
            answer=answer,
            executed_sql=executed,
            row_count=final_count,
            rows_preview=final_rows,
            iterations=len(executed),
            trace=trace,
        )


# ---------------------------------------------------------------------------
# 4. Mathematical Evaluation Metrics & Dual-Objective Loss (InsQABench Sec. 5 & App. B.1)
# ---------------------------------------------------------------------------

def token_precision_recall_f1(prediction: str, reference: str) -> dict[str, float]:
    """Compute token-level Precision, Recall, and F1 (0–100 scale)."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks or not ref_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    common = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    prec = num_same / len(pred_toks)
    rec = num_same / len(ref_toks)
    f1 = (2.0 * prec * rec) / (prec + rec)
    return {
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
    }


def rouge_1(prediction: str, reference: str) -> float:
    """Compute unigram ROUGE-1 F1 score on a 0–100 scale."""
    return token_precision_recall_f1(prediction, reference)["f1"]


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Exact dynamic programming Longest Common Subsequence length."""
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n]


def rouge_l(prediction: str, reference: str, beta: float = 1.0) -> float:
    """Compute exact LCS-based ROUGE-L score on a 0–100 scale."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks or not ref_toks:
        return 0.0

    lcs = _lcs_length(pred_toks, ref_toks)
    if lcs == 0:
        return 0.0
    p_lcs = lcs / len(pred_toks)
    r_lcs = lcs / len(ref_toks)
    beta_sq = beta * beta
    f_lcs = ((1.0 + beta_sq) * p_lcs * r_lcs) / (r_lcs + beta_sq * p_lcs)
    return round(f_lcs * 100.0, 2)


def evidence_hit_mrr(
    predicted_para_ids: list[int],
    ground_truth_para_id: int,
) -> dict[str, float]:
    """Compute Hit@1, Hit@k, and Mean Reciprocal Rank (MRR) for evidence IDs e_i."""
    if not predicted_para_ids:
        return {"hit_at_1": 0.0, "hit_at_k": 0.0, "mrr": 0.0}
    hit_at_1 = 1.0 if predicted_para_ids[0] == ground_truth_para_id else 0.0
    if ground_truth_para_id in predicted_para_ids:
        rank = predicted_para_ids.index(ground_truth_para_id) + 1
        return {"hit_at_1": hit_at_1, "hit_at_k": 1.0, "mrr": round(1.0 / rank, 4)}
    return {"hit_at_1": 0.0, "hit_at_k": 0.0, "mrr": 0.0}


def dual_objective_loss(
    answer_probs: list[float],
    evidence_probs: list[float] | None = None,
    eps: float = 1e-9,
) -> dict[str, float]:
    """
    Compute the negative log-likelihood objectives from InsQABench Appendix B.1:
      - Eq. (1) Single-objective loss: L_ans = -sum log p(y_i | x_i)
      - Eq. (2) Dual-objective Clause QA loss:
            L(D_pair) = -sum_i [log p_LM(y_i | x_i, c_i) + log p_LM(e_i | x_i, c_i)]
    """
    if not answer_probs:
        return {"answer_nll": 0.0, "evidence_nll": 0.0, "total_loss": 0.0, "mean_loss": 0.0}

    ans_nll = -sum(math.log(max(min(p, 1.0), eps)) for p in answer_probs)
    ev_nll = 0.0
    if evidence_probs:
        ev_nll = -sum(math.log(max(min(p, 1.0), eps)) for p in evidence_probs)

    total = ans_nll + ev_nll
    return {
        "answer_nll": round(ans_nll, 4),
        "evidence_nll": round(ev_nll, 4),
        "total_loss": round(total, 4),
        "mean_loss": round(total / len(answer_probs), 4),
    }


def rubric_model_score(
    prediction: str,
    reference: str,
    cited_ids: list[int] | None = None,
    ground_truth_id: int | None = None,
    mode: str = "clause",
) -> dict[str, float]:
    """
    Deterministic 1–100 rubric scorer aligning with InsQABench Sections 5.1 & 5.3:
      - Commonsense mode: Accuracy (ACC), Professionalism (PRO), Similarity (SIM), AVG
      - Clause mode:      Accuracy (ACC), Completeness (CPL), Clarity (CLR), AVG
    Uses semantic overlap, factual entity/number preservation, citation correctness,
    and structural clarity without requiring an external proprietary judge API.
    """
    prf = token_precision_recall_f1(prediction, reference)
    rl = rouge_l(prediction, reference)
    cos = cosine_text_similarity(prediction, reference) * 100.0

    # Check preservation of quantitative figures/codes (e.g., percentages, IDs, currencies)
    ref_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", reference))
    pred_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", prediction))
    num_match = (len(ref_nums & pred_nums) / len(ref_nums) * 100.0) if ref_nums else 85.0

    cit_bonus = 0.0
    if cited_ids is not None and ground_truth_id is not None:
        if ground_truth_id in cited_ids:
            cit_bonus = 18.0 if cited_ids[0] == ground_truth_id else 12.0
        else:
            cit_bonus = -10.0

    acc = max(1.0, min(100.0, 0.45 * cos + 0.30 * num_match + 0.25 * prf["f1"] + cit_bonus))

    if mode == "commonsense":
        # Domain terminology density for Professionalism (PRO)
        domain_terms = {
            "deductible", "subrogation", "indemnity", "severity", "comprehensive",
            "liability", "exclusion", "endorsement", "depreciation", "salvage",
            "structural", "underwriting", "coverage", "claimant", "oem",
        }
        used_domain = len(set(_tokenize(prediction)) & domain_terms)
        pro = max(1.0, min(100.0, 62.0 + min(used_domain * 6.0, 28.0) + 0.1 * cos))
        sim = max(1.0, min(100.0, 0.65 * cos + 0.35 * rl))
        avg = (acc + pro + sim) / 3.0
        return {
            "ACC": round(acc, 2),
            "PRO": round(pro, 2),
            "SIM": round(sim, 2),
            "AVG": round(avg, 2),
        }

    # Clause mode: ACC, Completeness (CPL), Clarity (CLR), AVG
    cpl = max(1.0, min(100.0, 0.55 * prf["recall"] + 0.25 * num_match + 0.20 * cos + (10.0 if cit_bonus > 0 else 0.0)))
    has_citation = bool(cited_ids) or ("para id" in prediction.lower())
    word_count = len(_tokenize(prediction))
    clarity_base = 74.0 if 15 <= word_count <= 260 else 58.0
    clr = max(1.0, min(100.0, clarity_base + (12.0 if has_citation else 0.0) + 0.12 * rl))
    avg = (acc + cpl + clr) / 3.0
    return {
        "ACC": round(acc, 2),
        "CPL": round(cpl, 2),
        "CLR": round(clr, 2),
        "AVG": round(avg, 2),
    }
