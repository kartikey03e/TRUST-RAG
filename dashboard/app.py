"""TRUST-RAG results dashboard.

    streamlit run dashboard/app.py

Reads the files in results/. Writes nothing.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))

LABELS = ["yes", "no", "maybe"]
MODELS = {"qwen": "Qwen 2.5 7B", "medgemma": "MedGemma 1.5 4B"}
FEATURES = {
    "retrieval_top1_score": "Top retrieval score",
    "retrieval_score_margin": "Lead over second result",
    "n_unique_pmids": "Distinct papers in top 5",
    "mean_max_entailment": "Average claim support",
    "frac_entailed_claims": "Share of claims supported",
    "max_contradiction": "Strongest contradiction",
    "frac_contradicted_claims": "Share of claims contradicted",
    "answer_evidence_sim": "Answer-evidence similarity",
    "question_answer_sim": "Question-answer similarity",
}
ERRORS = {
    "E1_RETRIEVAL_FAILURE": "Correct paper not retrieved",
    "E2_RANKING_FAILURE": "Correct paper not ranked first",
    "E3_EVIDENCE_AMBIGUITY": "Evidence points both ways",
    "E4_DECISION_ERROR": "Evidence supports it, wrong conclusion",
    "E5_HALLUCINATION": "Contradicts the evidence",
    "E6_MISINTERPRETATION": "Not backed by the evidence",
}

st.set_page_config(page_title="TRUST-RAG", layout="wide")

DARK = st.context.theme.type == "dark"
BLUE, ORANGE, AQUA = (
    ("#338ced", "#e76624", "#00a888") if DARK else ("#257de0", "#f47230", "#00b894")
)
NEUTRAL = "#9c9c9c" if DARK else "#666666"
RAMP = ["#191919", "#1757ac", "#2370cd"] if DARK else ["#ffffff", "#9dc8f7", "#2370cd"]


# ---------- data ----------

@st.cache_data
def read_json(path, _mtime):
    return json.loads(Path(path).read_text())


@st.cache_data
def read_jsonl(path, _mtime):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load(relative, base=RESULTS):
    """Load a file, or stop the page with a clear message if it is missing.

    The modification time is part of the cache key, so re-run results show up.
    """
    path = base / relative
    if not path.exists():
        st.warning(f"Missing file: `{path.relative_to(ROOT)}`")
        st.stop()
    reader = read_jsonl if path.suffix == ".jsonl" else read_json
    return reader(str(path), path.stat().st_mtime)


@st.cache_data
def trained_scores(train, val):
    """Refit the paper's isotonic trust model and score the validation answers.

    The saved per-answer scores come from the untrained baseline, so the trained
    scores have to be recomputed. Same data, split and seed as
    scripts/train_and_evaluate_trust.py.
    """
    from sklearn.model_selection import train_test_split

    from src.trust_model import TrustModel

    logging.getLogger("src.trust_model").setLevel(logging.ERROR)
    names = list(FEATURES)
    X, X_val = (
        np.array([[float(r[k]) for k in names] for r in rows], dtype=np.float32)
        for rows in (train, val)
    )
    y = np.array([int(r["correct"]) for r in train])
    fit, cal = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=y)
    model = TrustModel(calibration_method="isotonic")
    model.fit(X[fit], y[fit], X[cal], y[cal])
    return model.predict_trust(X_val)


def show(fig, height=360, legend=True):
    fig.update_layout(
        height=height, showlegend=legend, bargap=0.35, bargroupgap=0.08,
        margin=dict(l=10, r=20, t=30, b=10),
        legend=dict(orientation="h", y=1.08, x=0, title=None),
    )
    st.plotly_chart(fig, width="stretch")


def table(df, digits=None):
    fmt = {c: f"{{:.{digits}f}}" for c in df.select_dtypes("float")} if digits else {}
    st.dataframe(df.style.format(fmt, na_rep="–"), hide_index=True, width="stretch")


def hbar(names, values, text, axis, height=320):
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", text=text, textposition="outside",
        marker_color=BLUE, cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    lo, hi = min(0, *values), max(0, *values)
    pad = 0.18 * (hi - lo)  # room for the value labels
    fig.update_xaxes(title=axis, range=[lo - pad if lo < 0 else 0, hi + pad])
    fig.update_yaxes(autorange="reversed")
    show(fig, height, legend=False)


# ---------- pages ----------

def overview():
    trust = load("final/trust_model_comparison_verified.json")
    evals = {k: load(f"final/{k}_val_evaluation.json")["correctness"] for k in MODELS}
    iso = trust["models"]["Calibrated LogReg (Isotonic)"]
    ct = iso["contingency_table"]
    n_high = ct["high_trust_correct"] + ct["high_trust_incorrect"]

    st.title("TRUST-RAG")
    st.write(
        "Answers biomedical yes/no/maybe questions from PubMed abstracts, then scores "
        "how far each answer can be trusted."
    )
    cols = st.columns(4)
    for col, (key, name) in zip(cols, MODELS.items()):
        lo, hi = evals[key]["accuracy_ci"]
        col.metric(f"{name} accuracy", f"{evals[key]['accuracy']:.0%}",
                   help=f"95% confidence interval: {lo:.0%} to {hi:.0%}")
    cols[2].metric("High-trust answers correct", f"{ct['high_trust_correct']} of {n_high}",
                   help="Qwen answers scored 0.5 or higher by the isotonic trust model.")
    cols[3].metric("Trust AUROC", f"{iso['discrimination']['auroc']:.2f}",
                   help="How well the isotonic trust score ranks correct answers above "
                        "incorrect ones. 0.5 is chance, 1.0 is perfect.")

    st.subheader("Does a high trust score mean a correct answer?")
    rows = []
    for name, m in trust["models"].items():
        c = m["contingency_table"]
        high = c["high_trust_correct"] + c["high_trust_incorrect"]
        low = c["low_trust_correct"] + c["low_trust_incorrect"]
        rows.append({
            "Trust model": name,
            "High-trust answers": high,
            "High-trust accuracy": c["high_trust_correct"] / high if high else None,
            "Low-trust accuracy": c["low_trust_correct"] / low if low else None,
        })
    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.format({c: "{:.0%}" for c in df.columns if "accuracy" in c}, na_rep="–"),
        hide_index=True, width="stretch",
    )
    st.caption(
        f"Qwen, {trust['val_samples']} validation questions. High trust means a score of 0.5 or "
        "more. Several high-trust groups are very small, so read their accuracy with care."
    )


def retrieval():
    st.title("Finding the evidence")
    st.write(
        "How often the paper each question was written from is found. "
        "The search covers the dataset's own 1,000 abstracts."
    )
    data = load("ablation/qwen_ablation_summary.json")["retrieval_ablation"]
    names = {"bm25": "Keyword (BM25)", "dense": "Semantic (MedCPT)", "hybrid": "Combined"}
    metrics = {"recall_at_1": "Ranked first", "recall_at_3": "In top 3", "recall_at_5": "In top 5"}
    fig = go.Figure()
    for (key, name), color, shape in zip(
        names.items(), (BLUE, ORANGE, AQUA), ("circle", "diamond", "square")
    ):
        fig.add_scatter(
            x=[data[key][m] for m in metrics], y=list(metrics.values()), mode="markers",
            name=name, marker=dict(size=13, color=color, symbol=shape),
            hovertemplate=f"{name}<br>%{{y}}: %{{x:.1%}}<extra></extra>",
        )
    fig.update_xaxes(title="Share of questions (axis starts at 94%)", tickformat=".0%",
                     range=[0.94, 1.003])
    fig.update_yaxes(autorange="reversed")
    show(fig, 300)
    st.caption("Where only one marker shows, the methods tied.")
    table(pd.DataFrame([
        {"Method": name, **{v: data[k][m] for m, v in metrics.items()},
         "Mean reciprocal rank": data[k]["mrr"], "Not found": data[k]["n_not_found"]}
        for k, name in names.items()
    ]), 3)


def answers():
    st.title("Answers")
    evals = {k: load(f"final/{k}_val_evaluation.json")["correctness"] for k in MODELS}

    st.subheader("What the models answer")
    fig = go.Figure()
    series = [("Correct answers", evals["qwen"]["gold_distribution"], NEUTRAL)] + [
        (MODELS[k], evals[k]["prediction_distribution"], c)
        for k, c in zip(MODELS, (BLUE, ORANGE))
    ]
    shown = LABELS + (["unparsed"] if any("unparsed" in d for _, d, _ in series) else [])
    for name, dist, color in series:
        counts = [dist.get(x, 0) for x in shown]
        fig.add_bar(x=shown, y=counts, name=name, marker_color=color, text=counts,
                    textposition="outside", cliponaxis=False,
                    hovertemplate=f"{name}<br>%{{x}}: %{{y}}<extra></extra>")
    fig.update_yaxes(title="Questions")
    show(fig)

    for col, (key, name) in zip(st.columns(2), MODELS.items()):
        with col:
            st.subheader(name)
            st.write(f"{evals[key]['accuracy']:.0%} correct, macro F1 {evals[key]['macro_f1']:.2f}")
            fig = px.imshow(evals[key]["confusion_matrix"], x=LABELS, y=LABELS, text_auto=True,
                            color_continuous_scale=RAMP, aspect="auto",
                            labels=dict(x="Model's answer", y="Correct answer", color="Questions"))
            fig.update_layout(coloraxis_showscale=False)
            show(fig, 300, legend=False)

            st.markdown("**Why answers were wrong**")
            err = load(f"final/{key}_val_errors.json")
            counts = sorted(err["error_counts"].items(), key=lambda kv: -kv[1])
            hbar([ERRORS.get(k, k) for k, _ in counts], [v for _, v in counts],
                 [str(v) for _, v in counts], f"Wrong answers ({err['n_incorrect']} in total)", 300)
    st.caption("Error types are assigned by rules, so they describe wrong answers, not proven causes.")


def trust_models():
    trust = load("final/trust_model_comparison_verified.json")
    models = trust["models"]
    st.title("Trust models")
    st.write("How well each model predicts whether Qwen's answer is correct.")
    table(pd.DataFrame([{
        "Trust model": name,
        "AUROC": m["discrimination"]["auroc"],
        "AUPRC": m["discrimination"]["auprc"],
        "Calibration error": m["calibration"]["ece"],
        "Brier score": m["calibration"]["brier_score"],
    } for name, m in models.items()]), 3)
    st.caption("Higher is better for AUROC and AUPRC. Lower is better for calibration error "
               "and Brier score.")

    left, right = st.columns(2)
    with left:
        st.subheader("Does the score match reality?")
        choice = st.selectbox("Trust model", list(models), index=list(models).index(
            "Calibrated LogReg (Isotonic)"))
        rd = models[choice]["calibration"]["reliability_diagram"]
        pts = pd.DataFrame({"x": rd["bin_confidences"], "y": rd["bin_accuracies"],
                            "n": rd["bin_counts"]}).query("n > 0")
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect match",
                        line=dict(dash="dash", color=NEUTRAL, width=1.5), hoverinfo="skip")
        fig.add_scatter(
            x=pts.x, y=pts.y, mode="markers+text", name="Answers", customdata=pts.n,
            text=[f"n={n}" for n in pts.n], textposition="top center",
            marker=dict(color=BLUE, size=10 + 25 * np.sqrt(pts.n / pts.n.max())),
            hovertemplate="Score %{x:.2f}<br>Correct %{y:.0%}<br>%{customdata} answers<extra></extra>",
        )
        fig.update_xaxes(title="Average trust score", range=[0, 1.05])
        fig.update_yaxes(title="Share actually correct", range=[-0.05, 1.18], tickformat=".0%")
        show(fig, 420)
    with right:
        st.subheader("What drives the score")
        coef = sorted(trust["learned_coefficients"].items(), key=lambda kv: -abs(kv[1]))
        hbar([FEATURES.get(k, k) for k, _ in coef], [v for _, v in coef],
             [f"{v:+.2f}" for _, v in coef], "Weight (positive raises trust)", 500)
        st.caption("Weights show associations in the fitted model, not causes.")


def ablation():
    st.title("Which signals matter")
    st.write("Trust-model results when groups of signals are removed or used alone.")
    data = load("ablation/qwen_ablation_summary.json")["feature_ablation"]
    df = pd.DataFrame([{"Signals": k, **v} for k, v in data.items()])
    fig = go.Figure(go.Scatter(
        x=df.auroc, y=df.Signals, mode="markers+text", text=[f"{v:.3f}" for v in df.auroc],
        textposition="top center", marker=dict(size=12, color=BLUE),
        hovertemplate="%{y}<br>AUROC %{x:.3f}<extra></extra>",
    ))
    fig.add_vline(x=0.5, line=dict(dash="dash", color=NEUTRAL, width=1.5),
                  annotation_text="Chance", annotation_position="bottom right")
    fig.update_xaxes(title="AUROC (higher is better)")
    fig.update_yaxes(autorange="reversed")
    show(fig, 420, legend=False)
    if (df.auroc < 0.45).any():
        st.caption(
            "A value well below 0.5 means the ranking came out reversed. This can happen when "
            "calibration is fitted on a small sample."
        )
    table(df.rename(columns={"n_features": "Number of signals", "ece": "Calibration error",
                             "brier_score": "Brier score", "auroc": "AUROC", "auprc": "AUPRC"}), 3)


def explorer():
    st.title("Browse answers")
    val = load("trust/qwen_val_trust.jsonl")
    scores = trained_scores(load("trust/qwen_train_trust.jsonl"), val)
    generated = {g["question_pmid"]: g for g in load("generation/qwen_val_outputs.jsonl")}
    claims = {c["question_pmid"]: c for c in load("verification/qwen_val_nli.jsonl")}

    saved = load("final/trust_model_comparison_verified.json")
    ct = saved["models"]["Calibrated LogReg (Isotonic)"]["contingency_table"]
    df = pd.DataFrame(val)
    df["trust"] = scores
    high = df.trust >= 0.5
    if (int((high & df.correct).sum()), int((high & ~df.correct).sum())) != (
        ct["high_trust_correct"], ct["high_trust_incorrect"]
    ):
        st.warning("The recomputed trust scores don't match the saved results. "
                   "Re-run `scripts/train_and_evaluate_trust.py`.")
    df["question"] = [generated[p]["question"] for p in df.question_pmid]
    df["result"] = np.where(df.correct, "Correct", "Wrong")

    st.write("Qwen's validation answers with scores from the isotonic trust model. "
             "Select a row to read the answer.")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    search = c1.text_input("Search questions")
    result = c2.selectbox("Result", ["All", "Correct", "Wrong"])
    level = c3.selectbox("Trust", ["All", "High (0.5 or more)", "Low (under 0.5)"])
    gold = c4.selectbox("Correct answer", ["All"] + LABELS)

    keep = df.question.str.contains(search, case=False, regex=False)
    if result != "All":
        keep &= df.result == result
    if level != "All":
        keep &= high if level.startswith("High") else ~high
    if gold != "All":
        keep &= df.gold_decision == gold
    view = df[keep].sort_values("trust", ascending=False)
    st.caption(f"{len(view)} of {len(df)} answers")
    if view.empty:
        st.info("No answers match these filters.")
        return

    picked = st.dataframe(
        view[["question", "predicted_decision", "gold_decision", "result", "trust"]],
        hide_index=True, width="stretch", height=320, on_select="rerun",
        selection_mode="single-row", key=f"answers-{search}-{result}-{level}-{gold}",
        column_config={
            "question": st.column_config.TextColumn("Question", width="medium"),
            "predicted_decision": "Model's answer", "gold_decision": "Correct answer",
            "result": "Result",
            "trust": st.column_config.NumberColumn("Trust score", format="%.2f"),
        },
    ).selection.rows
    row = view.iloc[picked[0] if picked else 0]
    gen = generated[row.question_pmid]

    st.subheader(row.question)
    c1, c2, c3 = st.columns(3)
    c1.metric("Model's answer", row.predicted_decision)
    c2.metric("Correct answer", row.gold_decision)
    c3.metric("Trust score", f"{row.trust:.2f}")
    tab_answer, tab_claims, tab_evidence = st.tabs(["Answer", "Claim checks", "Evidence"])
    with tab_answer:
        st.markdown(gen["raw_output"])
    with tab_claims:
        table(pd.DataFrame([
            {"Claim": c["claim"], "Support": c["max_entailment"],
             "Contradiction": c["max_contradiction"]}
            for c in claims[row.question_pmid]["claim_results"]
        ]), 2)
        st.caption("Highest support and contradiction from any retrieved paper, from 0 to 1.")
    with tab_evidence:
        for pmid, text in zip(gen["evidence_pmids"], gen["evidence_texts"]):
            source = " (the question's own paper)" if pmid == row.question_pmid else ""
            with st.expander(f"PubMed {pmid}{source}"):
                st.write(text)


def pilots():
    st.title("Prompt pilots")
    st.write("Small tests on training questions, used to check a prompt before a full run.")
    rows = []
    for path in sorted((RESULTS / "pilot").glob("*_summary.json")):
        s = load(path.relative_to(RESULTS))
        model, rest = path.stem.removesuffix("_summary").split("_", 1)
        rows.append({
            "Pilot": int(rest.split("_batch")[1]) if "_batch" in rest else 1,
            "Model": MODELS.get(model, model), "Questions": s["n_answers"],
            "States a decision": s["stated"] / s["n_answers"],
            "Hit length limit": s["hit_token_limit"] / s["n_answers"],
            "Accuracy": s["accuracy"], "Met format targets": "Yes" if s["passed"] else "No",
        })
    if not rows:
        st.info("No finished pilots yet.")
        return
    df = pd.DataFrame(rows).sort_values(["Pilot", "Model"])
    st.dataframe(df.style.format({c: "{:.0%}" for c in df.select_dtypes("float")}),
                 hide_index=True, width="stretch")
    st.caption(
        "Targets: at least 95% state a decision and under 2% hit the length limit. Each pilot "
        "uses different questions, so small accuracy differences between them mean little."
    )


page = st.navigation([
    st.Page(overview, title="Overview", default=True),
    st.Page(retrieval, title="Finding the evidence"),
    st.Page(answers, title="Answers"),
    st.Page(trust_models, title="Trust models"),
    st.Page(ablation, title="Which signals matter"),
    st.Page(explorer, title="Browse answers"),
    st.Page(pilots, title="Prompt pilots"),
])

# Answers saved before the cut-off fix have no finish_reason. Retrieval is unaffected.
outputs = RESULTS / "generation" / "qwen_val_outputs.jsonl"
if page.title not in ("Prompt pilots", "Finding the evidence") and outputs.exists():
    if "finish_reason" not in load("generation/qwen_val_outputs.jsonl")[0]:
        st.warning("These results predate the fix for cut-off answers, and many of the answers "
                   "are incomplete. Treat the numbers as provisional until the full re-run.")
page.run()
