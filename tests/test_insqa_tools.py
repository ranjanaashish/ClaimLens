"""
tests/test_insqa_tools.py
=========================
Unit & integration tests for core/insqa_tools.py (InsQABench extensions).
Verifies:
  - Rule-enhanced clause segmentation (`parse_clause_paragraphs`)
  - Cosine-similarity distractor mining (sim < 0.8 invariant)
  - RAG-ReAct iterative retrieval and traceable ID citation
  - SQL-ReAct read-only safety guardrails & fuzzy LIKE refinement
  - Mathematical metrics: Precision, Recall, F1, ROUGE-1, ROUGE-L, MRR, Dual Loss, Rubric Scorer
"""
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.insqa_tools import (
    RAGReActEngine,
    SQLReActEngine,
    cosine_text_similarity,
    dual_objective_loss,
    evidence_hit_mrr,
    parse_clause_paragraphs,
    rouge_1,
    rouge_l,
    rubric_model_score,
    select_distractor_candidates,
    token_precision_recall_f1,
)

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "knowledge_base"


def test_clause_parsing_and_distractor_mining():
    paras = parse_clause_paragraphs(KB_DIR, min_chars=80)
    assert len(paras) >= 15, f"Expected >= 15 parsed paragraphs, got {len(paras)}"
    gt = paras[0]
    pool = select_distractor_candidates(gt, paras, num_distractors=5, max_cosine_sim=0.8)
    assert len(pool) >= 4
    gt_items = [item for item in pool if item["is_ground_truth"]]
    assert len(gt_items) == 1
    for item in pool:
        if not item["is_ground_truth"]:
            sim = cosine_text_similarity(gt.text, item["text"])
            assert sim < 0.8, f"Distractor exceeded cosine threshold 0.8: {sim}"
    print(f"[OK] Parsed {len(paras)} clause paragraphs and verified cos < 0.8 distractor pool.")


def test_rag_react_engine():
    engine = RAGReActEngine(KB_DIR, max_iterations=3, top_k_per_hop=3)
    res = engine.run("What percentage of Actual Cash Value triggers a total loss declaration and what is the excess?")
    assert res.iterations >= 1
    assert len(res.cited_para_ids) >= 1
    assert len(res.cited_sources) >= 1
    assert "75%" in res.answer or "policy_clauses.txt" in res.cited_sources
    print(f"[OK] RAG-ReAct completed in {res.iterations} hop(s), cited sources={res.cited_sources}")


def test_sql_react_engine_and_safety():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_claims.db"
        conn = sqlite3.connect(str(db_file))
        conn.execute(
            "CREATE TABLE claims (claim_id TEXT, company_name TEXT, severity TEXT, est_cost INTEGER)"
        )
        conn.executemany(
            "INSERT INTO claims VALUES (?, ?, ?, ?)",
            [
                ("CLM-101", "National Treasure Life Insurance Company Limited", "Moderate", 3200),
                ("CLM-102", "Apex Shield Auto Insurance Co", "Severe", 11500),
            ],
        )
        conn.commit()
        conn.close()

        engine = SQLReActEngine(db_file, max_iterations=3, preview_k=5)
        # Test exact failure -> automatic fuzzy fallback (mirroring InsQABench Fig. 2)
        res = engine.run(
            "Find claims for National Treasure Life Insurance Company",
            initial_sql="SELECT claim_id, company_name, est_cost FROM claims WHERE company_name = 'National Treasure Life Insurance Company'",
        )
        assert res.row_count == 1
        assert len(res.executed_sql) == 2, "Expected 2 iterations (exact miss + fuzzy LIKE recovery)"
        assert res.rows_preview[0]["claim_id"] == "CLM-101"

        # Verify read-only SQL enforcement blocks DDL/DML
        blocked = False
        try:
            engine.validate_readonly_sql("DROP TABLE claims")
        except ValueError:
            blocked = True
        assert blocked, "SQL-ReAct failed to block destructive DDL statement"
    print("[OK] SQL-ReAct fuzzy entity fallback and read-only guardrails verified.")


def test_mathematical_metrics_and_dual_loss():
    ref = "The vehicle is declared a total loss when repair cost exceeds 75% of Actual Cash Value."
    pred = "Total loss occurs when repair cost exceeds 75% of Actual Cash Value under standard policy."

    prf = token_precision_recall_f1(pred, ref)
    r1 = rouge_1(pred, ref)
    rl = rouge_l(pred, ref)
    assert 40.0 <= prf["f1"] <= 100.0
    assert r1 == prf["f1"]
    assert 40.0 <= rl <= 100.0

    mrr_res = evidence_hit_mrr([14, 7, 2], ground_truth_para_id=7)
    assert mrr_res["hit_at_1"] == 0.0
    assert mrr_res["hit_at_k"] == 1.0
    assert mrr_res["mrr"] == 0.5

    loss_res = dual_objective_loss([0.85, 0.75], [0.90, 0.80])
    assert loss_res["answer_nll"] > 0.0
    assert loss_res["evidence_nll"] > 0.0
    assert abs(loss_res["total_loss"] - (loss_res["answer_nll"] + loss_res["evidence_nll"])) < 1e-3

    clause_scores = rubric_model_score(pred, ref, cited_ids=[7, 2], ground_truth_id=7, mode="clause")
    common_scores = rubric_model_score(pred, ref, mode="commonsense")
    assert 1.0 <= clause_scores["AVG"] <= 100.0
    assert 1.0 <= common_scores["AVG"] <= 100.0
    print(f"[OK] Metrics verified: ROUGE-L={rl}, MRR={mrr_res['mrr']}, DualLoss={loss_res['mean_loss']}, ClauseAVG={clause_scores['AVG']}")


if __name__ == "__main__":
    test_clause_parsing_and_distractor_mining()
    test_rag_react_engine()
    test_sql_react_engine_and_safety()
    test_mathematical_metrics_and_dual_loss()
    print("\nALL INSQABENCH TOOL TESTS PASSED")
