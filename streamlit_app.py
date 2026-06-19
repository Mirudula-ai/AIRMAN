import streamlit as st
import os
import time
import re
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.services.pipeline import RAGPipeline
from app.models.schemas import AskRequest

st.set_page_config(
    page_title="AIRMAN AI | Knowledge Base Evaluator",
    page_icon="✈️",
    layout="wide",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        font-family: 'Inter', sans-serif;
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] { background: #1e293b !important; border-right: 1px solid #334155; }
    .header-container {
        background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 100%);
        padding: 2rem; border-radius: 16px; color: white; margin-bottom: 2rem;
        text-align: center; box-shadow: 0 8px 32px rgba(29,78,216,0.3);
    }
    .kb-stats { background: #0f172a; padding: 1rem; border-radius: 12px; border: 1px solid #334155; margin-bottom: 1rem; }
    .step-card { background: #1e293b; border-radius: 16px; padding: 1.5rem; border: 1px solid #334155;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3); margin-bottom: 1.5rem; }
    .stButton > button { border-radius: 10px; font-weight: 600; transition: all 0.3s;
        background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 100%); color: white; border: none; }
    .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 6px 20px rgba(29,78,216,0.4); }
    h1, h2, h3, h4, h5 { color: #e2e8f0 !important; }
    p, li, label { color: #cbd5e1 !important; }
    .stTextArea textarea { background: #0f172a !important; color: #e2e8f0 !important;
        border: 1px solid #334155 !important; border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_pipeline():
    return RAGPipeline()

pipeline = get_pipeline()

# ── HEADER ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <h1 style="margin:0; font-size: 2.2rem;">✈️ AIRMAN AI KNOWLEDGE BASE</h1>
    <p style="margin:0.4rem 0 0 0; opacity: 0.9;">Aviation Document Intelligence · PDF Question Upload · Instant Answers</p>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ──────────────────────────────────────────────────────────────
stats = pipeline.get_stats()
kb_docs = len(pipeline.vector_store.indexed_files)
kb_chunks = stats["vector_store"]["total_vectors"]

with st.sidebar:
    st.subheader("🛠️ Management")
    if st.button("🗑️ Clear Knowledge Base", help="Delete all stored documents"):
        pipeline.clear_knowledge_base()
        st.rerun()
    st.markdown("---")
    st.markdown(f"""
    <div class="kb-stats">
        <p style="margin:0; font-size:0.8rem; color:#38bdf8; font-weight:700;">SYSTEM STATUS</p>
        <p style="margin:0.5rem 0 0 0; color:#e2e8f0;">📚 <b>{kb_docs}</b> Documents</p>
        <p style="margin:0.2rem 0 0 0; color:#e2e8f0;">🧩 <b>{kb_chunks}</b> Chunks</p>
        <p style="margin:0.2rem 0 0 0; color:#34d399;">⚡ <b>Ready</b></p>
    </div>
    """, unsafe_allow_html=True)

# ── STEP 1: UPLOAD DOCUMENTS ─────────────────────────────────────────────
st.markdown('<div class="step-card">', unsafe_allow_html=True)
st.subheader("📁 Step 1: Add Aviation Documents to Knowledge Base")
uploaded_files = st.file_uploader(
    "Upload Aviation PDFs (manuals, regulations, etc.)",
    type=["pdf"], accept_multiple_files=True
)
if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in pipeline.vector_store.indexed_files]
    if new_files:
        if st.button(f"📥 Index {len(new_files)} New Document(s)"):
            with st.spinner("Indexing..."):
                upload_dir = Path("data/uploads")
                upload_dir.mkdir(parents=True, exist_ok=True)
                paths = []
                for f in new_files:
                    path = upload_dir / f.name
                    with open(path, "wb") as buf:
                        buf.write(f.getbuffer())
                    paths.append(str(path))
                res = pipeline.ingest(paths, force_reingest=False)
                st.success(f"✅ Indexed {len(new_files)} document(s) in {res.processing_time_seconds}s")
                st.rerun()
    else:
        st.info("✅ All selected files are already in the Knowledge Base.")
st.markdown('</div>', unsafe_allow_html=True)

# ── STEP 2: UPLOAD QUESTION PDF ──────────────────────────────────────────
st.markdown('<div class="step-card">', unsafe_allow_html=True)
st.subheader("📝 Step 2: Upload Question Paper PDF")
q_file = st.file_uploader("Upload PDF with Questions", type=["pdf"], key="q_pdf")

if q_file:
    q_path = Path(f"data/questions/{q_file.name}")
    if not q_path.exists() or q_file.name not in st.session_state.get("loaded_q_file", ""):
        q_path.parent.mkdir(parents=True, exist_ok=True)
        with open(q_path, "wb") as f:
            f.write(q_file.getbuffer())
        with st.spinner("Extracting questions from PDF..."):
            questions = pipeline.extract_questions_from_pdf(str(q_path))
            st.session_state.extracted_q = questions
            st.session_state.loaded_q_file = q_file.name

    st.success(f"🎯 {len(st.session_state.extracted_q)} Questions Loaded from PDF")
    st.markdown("**Preview:**")
    for i, q in enumerate(st.session_state.extracted_q[:5]):
        st.markdown(f"- `Q{i+1}`: {q['text'][:100]}...")
    if len(st.session_state.extracted_q) > 5:
        st.caption(f"...and {len(st.session_state.extracted_q)-5} more questions")
st.markdown('</div>', unsafe_allow_html=True)

# ── EVALUATE ─────────────────────────────────────────────────────────────
has_questions = "extracted_q" in st.session_state and len(st.session_state.extracted_q) > 0

if not has_questions:
    st.info("💡 Upload a Question Paper PDF in Step 2 to enable evaluation.")

if has_questions:
    st.markdown("---")
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        run_eval = st.button("🚀 Run Instant Evaluation", type="primary", use_container_width=True)
    with col_info:
        n = len(st.session_state.extracted_q)
        st.markdown(f"Will evaluate **{n}** question(s) using pre-loaded aviation knowledge base.")

    if run_eval:
        questions = st.session_state.extracted_q
        results = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        start_eval = time.time()
        for i, q in enumerate(questions):
            status_text.markdown(f"**Processing {i+1}/{len(questions)}:** {q['text'][:70]}...")
            progress_bar.progress((i + 1) / len(questions))

            # Ask the pipeline directly
            q_time_start = time.time()
            try:
                resp = pipeline.ask(AskRequest(question=q["text"], debug=False))
                is_answered = resp.answer != "This information is not available in the provided document(s)."
                
                src = "N/A"
                pg = "N/A"
                if len(resp.citations) > 0:
                    src = str(resp.citations[0].document)
                    pg = str(resp.citations[0].page)
                
                results.append({
                    "q_num": i + 1,
                    "question": q["text"],
                    "answer": resp.answer,
                    "source": src,
                    "page": pg,
                    "found": is_answered or len(resp.citations) > 0,
                    "confidence": resp.confidence,
                    "time": time.time() - q_time_start
                })
            except Exception as e:
                st.error(f"Error during question evaluation: {e}")
                results.append({
                    "q_num": i + 1,
                    "question": q["text"],
                    "answer": f"Error: {e}",
                    "source": "N/A",
                    "page": "N/A",
                    "found": False,
                    "confidence": 0.0,
                    "time": time.time() - q_time_start
                })

        total_time = time.time() - start_eval
        status_text.empty()
        progress_bar.empty()
        st.session_state.eval_results = results
        st.success(f"✨ Evaluation Complete — {len(results)} questions processed in {total_time:.1f}s")

# ── RESULTS DASHBOARD ────────────────────────────────────────────────────
if "eval_results" in st.session_state:
    res_list = st.session_state.eval_results
    found_count = sum(1 for r in res_list if r["found"])
    missing_count = len(res_list) - found_count
    coverage_pct = (found_count / len(res_list) * 100) if res_list else 0

    st.markdown("---")
    st.subheader("📊 Results Dashboard")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📋 Total Questions", len(res_list))
    m2.metric("✅ Found", found_count)
    m3.metric("❌ Missing", missing_count)
    m4.metric("📈 Coverage", f"{coverage_pct:.1f}%")

    st.markdown("")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig_pie = px.pie(
            values=[found_count, missing_count],
            names=["✅ Found", "❌ Not Found"],
            title="Knowledge Coverage",
            color_discrete_sequence=["#34d399", "#f87171"],
            hole=0.45
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", title_font_size=16,
            legend=dict(font=dict(color="#e2e8f0"))
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        q_labels = [f"Q{r['q_num']}" for r in res_list]
        conf_values = [r["confidence"] for r in res_list]
        colors = ["#34d399" if r["found"] else "#f87171" for r in res_list]

        fig_bar = go.Figure(go.Bar(
            x=q_labels, y=conf_values, marker_color=colors,
            text=[f"{v:.0%}" for v in conf_values], textposition="outside"
        ))
        fig_bar.update_layout(
            title="Confidence Score per Question",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", title_font_size=16,
            xaxis=dict(gridcolor="#334155"),
            yaxis=dict(gridcolor="#334155", range=[0, 1.2], tickformat=".0%"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Source distribution bar chart
    source_counts = {}
    for r in res_list:
        if r["found"]:
            src = r["source"]
            source_counts[src] = source_counts.get(src, 0) + 1

    if source_counts:
        fig_src = go.Figure(go.Bar(
            x=list(source_counts.values()),
            y=list(source_counts.keys()),
            orientation="h",
            marker_color="#38bdf8"
        ))
        fig_src.update_layout(
            title="Answers by Source Document",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", title_font_size=16,
            xaxis=dict(gridcolor="#334155", title="# Answers"),
            yaxis=dict(gridcolor="#334155"),
        )
        st.plotly_chart(fig_src, use_container_width=True)

    # Table
    st.subheader("📋 Evaluation Table")
    df = pd.DataFrame([{
        "Q#": r["q_num"],
        "Question": r["question"][:90] + ("..." if len(r["question"]) > 90 else ""),
        "Answer": r["answer"][:160] + ("..." if len(r["answer"]) > 160 else ""),
        "Source": r["source"],
        "Page": str(r["page"]),
        "Confidence": f"{r['confidence']:.0%}",
        "Status": "✅ FOUND" if r["found"] else "❌ MISSING"
    } for r in res_list])

    st.dataframe(df, use_container_width=True, hide_index=True)

    # Download
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Results as CSV",
        data=csv,
        file_name=f"airman_eval_{int(time.time())}.csv",
        mime="text/csv"
    )

st.markdown("""
<div style="text-align:center;color:#475569;font-size:0.8rem;margin-top:3rem;">
AIRMAN AI · Aviation Document Intelligence · Hybrid RAG + Gemini
</div>
""", unsafe_allow_html=True)
