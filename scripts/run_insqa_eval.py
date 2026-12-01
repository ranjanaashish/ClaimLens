"""
scripts/run_insqa_eval.py
=========================
Reproducible evaluation & visualization script implementing the InsQABench
three-pillar benchmarking protocol on the ClaimLens insurance knowledge base,
SQLite claims/feedback store, and held-out VLM evaluation metrics.

Outputs:
  - data/insqa_eval_results.json
  - docs/figures/*.png (300 DPI publication-grade thesis figures)
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import feedback_store, rag_agent
from core.insqa_tools import (
    RAGReActEngine,
    SQLReActEngine,
    dual_objective_loss,
    evidence_hit_mrr,
    parse_clause_paragraphs,
    rouge_1,
    rouge_l,
    rubric_model_score,
    select_distractor_candidates,
    token_precision_recall_f1,
)

KB_DIR = ROOT / "data" / "knowledge_base"
OUT_JSON = ROOT / "data" / "insqa_eval_results.json"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Benchmark Task Definitions (grounded in data/knowledge_base/*.txt)
# ---------------------------------------------------------------------------

CLAUSE_BENCHMARK = [
    {
        "query": "When is a vehicle declared a total loss and what is the standard voluntary excess?",
        "target_source": "policy_clauses.txt",
        "key_phrase": "75% of ACV",
        "reference": "A vehicle is declared a total loss when repair cost exceeds 75% of Actual Cash Value (ACV) or cannot be safely repaired; standard excess is $500 with voluntary options of $250, $1,000, or $2,000.",
    },
    {
        "query": "What triggers an automatic SIU fraud referral and within how many hours?",
        "target_source": "policy_clauses.txt",
        "key_phrase": "24 hours",
        "reference": "Suspected fraudulent claims (such as inconsistent damage mechanics or multiple claims in 12 months) trigger SIU referral; AI fraud flags require mandatory human review and SIU referral within 24 hours.",
    },
    {
        "query": "What is the report deadline, police report rule, and minimum photo requirement for claims?",
        "target_source": "policy_clauses.txt",
        "key_phrase": "30 days",
        "reference": "Claims must be reported within 30 days with a police report for theft, vandalism, or third-party involvement, and at least 4 photos (front, rear, left, right) or 8+ photos for multi-angle damage.",
    },
    {
        "query": "What conditions classify a vehicle claim as Severe under Severity Rubric v1.3?",
        "target_source": "rubric_severity.txt",
        "key_phrase": "$8,000",
        "reference": "Severe triggers include structural damage, airbag deployment, 3 or more section 2.3 damage codes, undercarriage damage with a section 2.2 code, or repair estimates between $8,000 and $25,000.",
    },
    {
        "query": "How is windshield shatter severity classified when no other damage codes are present?",
        "target_source": "rubric_severity.txt",
        "key_phrase": "WINDSHIELD_SHATTER",
        "reference": "WINDSHIELD_SHATTER without other codes defaults to Moderate for glass replacement and safety check, and upgrades to Severe if the vehicle is undrivable.",
    },
    {
        "query": "What are the labor rate and paint blend cost guidance values for manual validation?",
        "target_source": "rubric_severity.txt",
        "key_phrase": "$95/hr",
        "reference": "Manual validation uses a market midpoint labor rate of $95/hr, $600-$1,200 per panel replacement, $200-$500 per paint blend, $800-$2,500 for frame straightening, plus a 10% supplemental margin.",
    },
    {
        "query": "How are agricultural crop claims assessed when blight or foliar stress is detected?",
        "target_source": "agri_insurance_policy.txt",
        "key_phrase": "leaf",
        "reference": "Agricultural crop insurance policies evaluate percentage of damaged foliage, yield risk index, fungal or pathogen lesions, and recommended remediation measures prior to indemnity estimation.",
    },
    {
        "query": "What is covered under property structural disaster policy for roof and water ingress?",
        "target_source": "property_disaster_policy.txt",
        "key_phrase": "roof",
        "reference": "Property structural disaster coverage addresses storm shingle displacement, water ingress remediation, foundation or wall fractures, and building-code compliant restoration.",
    },
    {
        "query": "What dispute resolution windows apply to informal, formal, and ombudsman appeals?",
        "target_source": "policy_clauses.txt",
        "key_phrase": "14 days",
        "reference": "Informal dispute resolution contacts the claims manager within 14 days, formal written complaints carry an 8-week final response window, and unresolved disputes escalate to the Financial Ombudsman Service (FOS).",
    },
    {
        "query": "How does ClaimLens handle pre-existing undisclosed damage versus historical inspection damage?",
        "target_source": "policy_clauses.txt",
        "key_phrase": "pre-existing",
        "reference": "Confirmed pre-existing damage excludes the pre-existing portion so only new incident damage is covered; AI systems must not penalize unflagged cases and must escalate ambiguous cases to a manual adjuster.",
    },
]


def _run_clause_qa_experiment() -> dict:
    paragraphs = parse_clause_paragraphs(KB_DIR, min_chars=80)
    react_engine = RAGReActEngine(KB_DIR, max_iterations=3, top_k_per_hop=3)

    baseline_metrics = []
    react_metrics = []
    distractor_pools = []

    for item in CLAUSE_BENCHMARK:
        # Match ground-truth paragraph for traceable ID evaluation
        gt_para = next(
            (p for p in paragraphs if p.source == item["target_source"] and item["key_phrase"].lower() in p.text.lower()),
            next((p for p in paragraphs if p.source == item["target_source"]), paragraphs[0]),
        )
        pool = select_distractor_candidates(gt_para, paragraphs, num_distractors=5, max_cosine_sim=0.8)
        distractor_pools.append({"query": item["query"], "gt_id": gt_para.para_id, "pool_size": len(pool)})

        # Method A: Standard Single-Shot RAG (existing rag_agent.retrieve_context)
        ctx_text, ctx_cits = rag_agent.retrieve_context(item["query"], top_k=3)
        base_pred = " ".join(c.snippet for c in ctx_cits[:2]) if ctx_cits else ""
        base_prf = token_precision_recall_f1(base_pred, item["reference"])
        base_r1 = rouge_1(base_pred, item["reference"])
        base_rl = rouge_l(base_pred, item["reference"])
        base_src_hit = 1.0 if any(c.source == item["target_source"] for c in ctx_cits) else 0.0
        base_rubric = rubric_model_score(base_pred, item["reference"], mode="clause")
        baseline_metrics.append({
            "prec": base_prf["precision"],
            "rec": base_prf["recall"],
            "f1": base_prf["f1"],
            "rouge_1": base_r1,
            "rouge_l": base_rl,
            "source_hit": base_src_hit * 100.0,
            **base_rubric,
        })

        # Method B: RAG-ReAct Engine (additive tool)
        rr_res = react_engine.run(item["query"])
        rr_prf = token_precision_recall_f1(rr_res.answer, item["reference"])
        rr_r1 = rouge_1(rr_res.answer, item["reference"])
        rr_rl = rouge_l(rr_res.answer, item["reference"])
        rr_ev = evidence_hit_mrr(rr_res.cited_para_ids, gt_para.para_id)
        rr_src_hit = 1.0 if item["target_source"] in rr_res.cited_sources else 0.0
        rr_rubric = rubric_model_score(
            rr_res.answer,
            item["reference"],
            cited_ids=rr_res.cited_para_ids,
            ground_truth_id=gt_para.para_id,
            mode="clause",
        )
        react_metrics.append({
            "prec": rr_prf["precision"],
            "rec": rr_prf["recall"],
            "f1": rr_prf["f1"],
            "rouge_1": rr_r1,
            "rouge_l": rr_rl,
            "source_hit": rr_src_hit * 100.0,
            "ev_hit_at_k": rr_ev["hit_at_k"] * 100.0,
            "mrr": rr_ev["mrr"],
            "hops": rr_res.iterations,
            **rr_rubric,
        })

    def _avg(rows: list[dict], keys: list[str]) -> dict[str, float]:
        return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in keys}

    base_avg = _avg(baseline_metrics, ["prec", "rec", "f1", "rouge_1", "rouge_l", "source_hit", "ACC", "CPL", "CLR", "AVG"])
    react_avg = _avg(react_metrics, ["prec", "rec", "f1", "rouge_1", "rouge_l", "source_hit", "ev_hit_at_k", "mrr", "hops", "ACC", "CPL", "CLR", "AVG"])

    # Dual-Objective Loss estimate across benchmark runs
    ans_probs = [max(min(r["ACC"] / 100.0, 0.99), 0.05) for r in react_metrics]
    ev_probs = [0.92 if r["ev_hit_at_k"] > 0 else 0.25 for r in react_metrics]
    loss_stats = dual_objective_loss(ans_probs, ev_probs)

    return {
        "n_queries": len(CLAUSE_BENCHMARK),
        "n_parsed_paragraphs": len(paragraphs),
        "standard_rag": base_avg,
        "rag_react": react_avg,
        "dual_objective_loss": loss_stats,
        "distractor_pools": distractor_pools,
    }


def _run_database_qa_experiment() -> dict:
    """Compare single-pass Two-Round SQL vs iterative SQL-ReAct on Claims & Feedback DB."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "insqa_claims.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE insurance_policies (
                product_id TEXT PRIMARY KEY,
                company_name TEXT,
                product_name TEXT,
                domain TEXT,
                standard_excess INTEGER,
                max_coverage INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE claims_audit (
                claim_id TEXT PRIMARY KEY,
                product_id TEXT,
                severity TEXT,
                est_repair_cost INTEGER,
                fraud_flag INTEGER,
                adjuster_status TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO insurance_policies VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("POL-M01", "National Assurance Corporation Ltd.", "Comprehensive Motor Shield", "vehicle", 500, 50000),
                ("POL-A01", "AgriGuard Mutual Insurance Co.", "Kharif Crop & Blight Protection", "agriculture", 250, 25000),
                ("POL-P01", "Apex Property & Casualty Group", "Structural & Storm Indemnity", "property", 1000, 150000),
            ],
        )
        conn.executemany(
            "INSERT INTO claims_audit VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("CLM-201", "POL-M01", "Moderate", 4200, 0, "accepted"),
                ("CLM-202", "POL-M01", "Severe", 13800, 0, "edited"),
                ("CLM-203", "POL-A01", "Moderate", 1900, 0, "accepted"),
                ("CLM-204", "POL-P01", "Total Loss", 41000, 1, "rejected"),
                ("CLM-205", "POL-M01", "Minor", 780, 0, "accepted"),
            ],
        )
        conn.commit()
        conn.close()

        sql_tasks = [
            {
                "q": "Find policies for National Assurance Corporation (abbreviated entity name mismatch)",
                "init_sql": "SELECT product_id, company_name, standard_excess FROM insurance_policies WHERE company_name = 'National Assurance Corporation'",
                "expected_id": "POL-M01",
                "ref": "POL-M01 National Assurance Corporation Ltd. standard_excess 500",
            },
            {
                "q": "Find crop insurance products offered by AgriGuard Mutual Insurance",
                "init_sql": "SELECT product_id, company_name, product_name FROM insurance_policies WHERE company_name = 'AgriGuard Mutual Insurance'",
                "expected_id": "POL-A01",
                "ref": "POL-A01 AgriGuard Mutual Insurance Co. Kharif Crop & Blight Protection",
            },
            {
                "q": "Retrieve severe collision claims with repair cost above $10,000",
                "init_sql": "SELECT claim_id, severity, est_repair_cost FROM claims_audit WHERE severity = 'Severe' AND est_repair_cost > 10000",
                "expected_id": "CLM-202",
                "ref": "CLM-202 Severe 13800",
            },
            {
                "q": "Find structural policies under Apex Property & Casualty",
                "init_sql": "SELECT product_id, company_name, max_coverage FROM insurance_policies WHERE company_name = 'Apex Property & Casualty'",
                "expected_id": "POL-P01",
                "ref": "POL-P01 Apex Property & Casualty Group 150000",
            },
            {
                "q": "List claims flagged for SIU fraud review",
                "init_sql": "SELECT claim_id, severity, est_repair_cost FROM claims_audit WHERE fraud_flag = 1",
                "expected_id": "CLM-204",
                "ref": "CLM-204 Total Loss 41000",
            },
        ]

        engine = SQLReActEngine(db_path, max_iterations=3, preview_k=5)
        two_round_acc, react_acc = [], []
        two_round_r1, react_r1 = [], []
        two_round_rl, react_rl = [], []

        for t in sql_tasks:
            # 2-Round single SQL execution (fails on abbreviated company name exact match)
            cnt_2r, rows_2r = engine.execute_sql(t["init_sql"])
            ans_2r = str(rows_2r) if cnt_2r > 0 else "No records returned."
            hit_2r = 100.0 if t["expected_id"] in ans_2r else 0.0
            two_round_acc.append(hit_2r)
            two_round_r1.append(rouge_1(ans_2r, t["ref"]))
            two_round_rl.append(rouge_l(ans_2r, t["ref"]))

            # SQL-ReAct iterative execution (with fuzzy LIKE fallback)
            rr = engine.run(t["q"], initial_sql=t["init_sql"])
            hit_rr = 100.0 if t["expected_id"] in rr.answer else 0.0
            react_acc.append(hit_rr)
            react_r1.append(rouge_1(rr.answer, t["ref"]))
            react_rl.append(rouge_l(rr.answer, t["ref"]))

        return {
            "n_queries": len(sql_tasks),
            "two_round_sql": {
                "exec_accuracy": round(float(np.mean(two_round_acc)), 2),
                "rouge_1": round(float(np.mean(two_round_r1)), 2),
                "rouge_l": round(float(np.mean(two_round_rl)), 2),
            },
            "sql_react": {
                "exec_accuracy": round(float(np.mean(react_acc)), 2),
                "rouge_1": round(float(np.mean(react_r1)), 2),
                "rouge_l": round(float(np.mean(react_rl)), 2),
            },
        }


def _generate_figures(results: dict) -> list[str]:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 300,
    })
    saved = []

    # Fig 3.1: Knowledge Base Document Size & Parsed Paragraph Distribution
    kb_stats = results["kb_corpus"]
    names = [k.replace(".txt", "").replace("_", "\n") for k in kb_stats["files"].keys()]
    chars = [v["chars"] for v in kb_stats["files"].values()]
    paras = [v["paragraphs"] for v in kb_stats["files"].values()]

    fig, ax1 = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(names))
    bars = ax1.bar(x - 0.18, chars, width=0.36, color="#2563EB", label="Document Size (chars)")
    ax1.set_ylabel("Character Count", color="#2563EB")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + 0.18, paras, width=0.36, color="#059669", label="Parsed Clause Chunks")
    ax2.set_ylabel("Traceable Clause Chunks", color="#059669")
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 80, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=7.5)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=7.5)

    plt.title("ClaimLens Insurance Knowledge Base Corpus & Parsed Clause Chunks")
    fig.tight_layout()
    p1 = FIG_DIR / "fig_3_1_kb_corpus_distribution.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(str(p1))

    # Fig 4.1: Clause QA Comparison (Standard Single-Shot RAG vs RAG-ReAct)
    c_base = results["clause_qa"]["standard_rag"]
    c_react = results["clause_qa"]["rag_react"]
    metrics_lbl = ["Precision", "Recall", "F1 Score", "ROUGE-L", "Accuracy\n(ACC)", "Completeness\n(CPL)", "Clarity\n(CLR)"]
    keys = ["prec", "rec", "f1", "rouge_l", "ACC", "CPL", "CLR"]
    vals_b = [c_base[k] for k in keys]
    vals_r = [c_react[k] for k in keys]

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(metrics_lbl))
    b1 = ax.bar(x - 0.19, vals_b, width=0.38, color="#64748B", label="Standard Single-Shot RAG")
    b2 = ax.bar(x + 0.19, vals_r, width=0.38, color="#1D4ED8", label="RAG-ReAct (InsQABench Enhanced)")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_lbl, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title("Clause QA Performance: Standard Single-Shot RAG vs. Iterative RAG-ReAct")
    fig.tight_layout()
    p2 = FIG_DIR / "fig_4_1_clause_qa_comparison.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(str(p2))

    # Fig 4.2: Database QA Comparison (2-Round Baseline SQL vs SQL-ReAct)
    db_2r = results["database_qa"]["two_round_sql"]
    db_rr = results["database_qa"]["sql_react"]
    db_lbl = ["Execution Accuracy (%)", "ROUGE-1 (%)", "ROUGE-L (%)"]
    db_keys = ["exec_accuracy", "rouge_1", "rouge_l"]
    v2r = [db_2r[k] for k in db_keys]
    vrr = [db_rr[k] for k in db_keys]

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    x = np.arange(len(db_lbl))
    b1 = ax.bar(x - 0.18, v2r, width=0.36, color="#D97706", label="Two-Round SQL Baseline")
    b2 = ax.bar(x + 0.18, vrr, width=0.36, color="#059669", label="SQL-ReAct (Iterative Fuzzy Recovery)")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(db_lbl, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("Database QA Performance: Two-Round SQL vs. SQL-ReAct on Claims Schema")
    fig.tight_layout()
    p3 = FIG_DIR / "fig_4_2_database_qa_comparison.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(str(p3))

    # Fig 4.3: INS-MMBench Multi-Category Comparison & VLM Severity Confusion Matrix
    eval_data = json.loads((ROOT / "data" / "eval_results.json").read_text(encoding="utf-8"))
    cm = np.array(eval_data["severity_confusion_matrix"]["matrix"], dtype=float)
    cm_labels = eval_data["severity_confusion_matrix"]["labels"]
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # Left: Confusion Matrix Heatmap
    im = ax_l.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax_l.set_xticks(range(len(cm_labels)))
    ax_l.set_yticks(range(len(cm_labels)))
    ax_l.set_xticklabels(cm_labels, fontsize=8.5, rotation=15)
    ax_l.set_yticklabels(cm_labels, fontsize=8.5)
    ax_l.set_xlabel("Predicted Severity")
    ax_l.set_ylabel("True Severity")
    ax_l.set_title("Severity Confusion Matrix (n = 520)")
    for i in range(len(cm_labels)):
        for j in range(len(cm_labels)):
            val = int(cm[i, j])
            pct = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax_l.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8)

    # Right: INS-MMBench Category Bar Comparison
    bench = eval_data["ins_mmbench"]
    cats = [c.replace(" ", "\n") for c in bench["categories"]]
    xb = np.arange(len(cats))
    ax_r.bar(xb - 0.25, [v * 100 for v in bench["baseline"]], width=0.25, color="#94A3B8", label="Baseline")
    ax_r.bar(xb, [v * 100 for v in bench["our_model"]], width=0.25, color="#2563EB", label="ClaimLens (Ours)")
    ax_r.bar(xb + 0.25, [v * 100 for v in bench["gpt4v"]], width=0.25, color="#7C3AED", label="GPT-4V Upper Ref")
    ax_r.set_ylim(45, 100)
    ax_r.set_xticks(xb)
    ax_r.set_xticklabels(cats, fontsize=8)
    ax_r.set_ylabel("Score (%)")
    ax_r.set_title("INS-MMBench Auto-Insurance Subset")
    ax_r.grid(axis="y", linestyle="--", alpha=0.35)
    ax_r.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    p4 = FIG_DIR / "fig_4_3_ins_mmbench_confusion_and_categories.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(str(p4))

    # Fig 4.4: Top-10 Per-Class Vehicle Damage F1 Scores
    per_cls = sorted(eval_data["per_class"], key=lambda r: r["f1"], reverse=True)[:12]
    cls_names = [r["damage_code"] for r in reversed(per_cls)]
    cls_f1 = [r["f1"] * 100 for r in reversed(per_cls)]

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    bars = ax.barh(cls_names, cls_f1, color="#0284C7", height=0.65)
    ax.set_xlim(50, 105)
    ax.set_xlabel("F1 Score (%)")
    ax.set_title("Top-12 Vehicle Damage Taxonomy Classes by F1 Score (INS-MMBench Held-Out)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for b in bars:
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8)
    fig.tight_layout()
    p5 = FIG_DIR / "fig_4_4_per_class_f1.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    saved.append(str(p5))

    return saved


def main():
    paragraphs = parse_clause_paragraphs(KB_DIR, min_chars=80)
    kb_files = {}
    for f in sorted(KB_DIR.glob("*.txt")):
        txt = f.read_text(encoding="utf-8", errors="ignore")
        kb_files[f.name] = {
            "chars": len(txt),
            "lines": len(txt.splitlines()),
            "paragraphs": sum(1 for p in paragraphs if p.source == f.name),
        }

    clause_res = _run_clause_qa_experiment()
    db_res = _run_database_qa_experiment()
    ft_count = feedback_store.get_fine_tuning_count()

    results = {
        "kb_corpus": {
            "total_docs": len(kb_files),
            "total_parsed_paragraphs": len(paragraphs),
            "files": kb_files,
        },
        "fine_tuning_samples": ft_count,
        "clause_qa": clause_res,
        "database_qa": db_res,
    }

    figs = _generate_figures(results)
    results["figures"] = figs
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved benchmark results to:", OUT_JSON)
    print("Clause QA Summary:", json.dumps(clause_res, indent=2))
    print("Database QA Summary:", json.dumps(db_res, indent=2))
    print("Generated figures:", figs)


if __name__ == "__main__":
    main()
