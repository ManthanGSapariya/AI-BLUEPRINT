import os
import io
import json
import time
import zipfile
import hashlib
from datetime import datetime
from typing import Optional

import streamlit as st
import pandas as pd
import plotly.express as px
import fitz  # PyMuPDF
import urllib.request
import urllib.error

# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

GEMINI_MODEL = "gemini-2.5-flash-lite"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

SECTIONS = [
    "Project Setup", "Research Topic", "Reference Papers", "Research Gap",
    "Literature Review", "Methodology", "Paper Builder", "Authors",
    "Figures & Tables", "Citations", "Export",
]

# ============================================================
# CSS
# ============================================================

CUSTOM_CSS = """
<style>
.main .block-container {padding-top: 2rem; max-width: 1200px;}
.rm-card {
    background: #ffffff;
    border: 1px solid #e6e8eb;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.rm-badge {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 0.4rem;
}
.rm-badge-done {background:#e6f4ea; color:#1e7e34;}
.rm-badge-pending {background:#fdf3e0; color:#a35a00;}
.rm-guidance {
    background: #f4f7fb;
    border-left: 3px solid #4a7dfc;
    border-radius: 6px;
    padding: 0.7rem 1rem;
    font-size: 0.88rem;
    color: #333;
    margin-top: 0.5rem;
}
.rm-section-title {
    font-size: 1.4rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.rm-subtitle {
    color: #6b7280;
    font-size: 0.95rem;
    margin-bottom: 1.2rem;
}
.rm-score {
    text-align: center;
    padding: 0.8rem;
    border-radius: 10px;
    background: #f8f9fb;
    border: 1px solid #e6e8eb;
}
.rm-score-value {font-size: 1.6rem; font-weight: 700; color: #1f3a93;}
.rm-score-label {font-size: 0.8rem; color: #6b7280;}
.rm-warning {
    background: #fff4e5; border: 1px solid #ffd9a0; border-radius: 8px;
    padding: 0.6rem 0.9rem; font-size: 0.85rem; color: #7a4a00;
}
</style>
"""

# ============================================================
# SESSION STATE INIT
# ============================================================

def init_state() -> None:
    defaults = {
        "page": "Project Setup",
        "project": {
            "title": "", "domain": "", "area": "", "journal": "IEEE",
            "page_count": 8, "keywords": "", "abstract_limit": 250,
        },
        "topic": {"idea": "", "evaluation": None},
        "papers": [],  # list of dicts: name, title, authors, abstract, text_hash, full_text
        "research_gap": None,
        "lit_review": {"author_wise": None, "thematic": None, "comparative": None, "table": None},
        "methodology": {
            "type": "Experimental", "dataset": "", "sample_size": "",
            "tools": "", "metrics": "", "generated": None,
        },
        "paper_sections": {
            "introduction": None, "literature_review": None, "methodology": None,
            "results": None, "discussion": None, "conclusion": None, "abstract": None,
        },
        "results_input": "",
        "authors": [],
        "figures": [],
        "datasets": {},
        "citations": [],
        "ai_cache": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ============================================================
# GEMINI CALL
# ============================================================

def _cache_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

def call_gemini(prompt: str, max_tokens: int = 800, temperature: float = 0.4,
                 use_cache: bool = True) -> Optional[str]:
    """Reusable Gemini call with caching, error handling, and compact prompting."""
    if not GEMINI_API_KEY:
        st.error("GEMINI_API_KEY environment variable is not set. Add it to use AI features.")
        return None

    key = _cache_key(prompt)
    if use_cache and key in st.session_state["ai_cache"]:
        return st.session_state["ai_cache"][key]

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    req = urllib.request.Request(
        f"{GEMINI_URL}?key={GEMINI_API_KEY}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        st.error(f"Gemini API error ({e.code}): {e.reason}")
        return None
    except urllib.error.URLError:
        st.error("Network error: could not reach Gemini API. Check connectivity / timeout.")
        return None
    except Exception as e:
        st.error(f"Unexpected error calling Gemini: {e}")
        return None

    try:
        candidates = data.get("candidates", [])
        if not candidates:
            st.warning("Gemini returned an empty response. Try rephrasing your input.")
            return None
        text = candidates[0]["content"]["parts"][0]["text"].strip()
        if not text:
            st.warning("Gemini returned empty text.")
            return None
    except (KeyError, IndexError):
        st.warning("Gemini response was malformed.")
        return None

    if use_cache:
        st.session_state["ai_cache"][key] = text
    return text

def call_gemini_json(prompt: str, max_tokens: int = 700) -> Optional[dict]:
    raw = call_gemini(prompt + "\n\nRespond ONLY with valid JSON. No markdown, no preamble.",
                       max_tokens=max_tokens)
    if not raw:
        return None
    cleaned = raw.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                pass
        st.warning("Could not parse AI response as JSON.")
        return None

# ============================================================
# HELPERS
# ============================================================

def section_complete(name: str) -> bool:
    p = st.session_state
    if name == "Project Setup":
        return bool(p["project"]["title"] and p["project"]["domain"])
    if name == "Research Topic":
        return p["topic"]["evaluation"] is not None
    if name == "Reference Papers":
        return len(p["papers"]) > 0
    if name == "Research Gap":
        return p["research_gap"] is not None
    if name == "Literature Review":
        return p["lit_review"]["table"] is not None
    if name == "Methodology":
        return p["methodology"]["generated"] is not None
    if name == "Paper Builder":
        return any(v for v in p["paper_sections"].values())
    if name == "Authors":
        return len(p["authors"]) > 0
    if name == "Figures & Tables":
        return len(p["figures"]) > 0 or len(p["datasets"]) > 0
    if name == "Citations":
        return len(p["citations"]) > 0
    if name == "Export":
        return False
    return False

def guidance_box(why: str, how: str) -> None:
    st.markdown(
        f"""<div class="rm-guidance"><b>📘 Academic Guidance</b><br>
        <b>Why this matters:</b> {why}<br>
        <b>How researchers typically write it:</b> {how}</div>""",
        unsafe_allow_html=True,
    )

def extract_pdf_info(file_bytes: bytes, filename: str) -> dict:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    full_text = ""
    for i, page in enumerate(doc):
        full_text += page.get_text()
        if i >= 4:  # first pages usually enough for title/abstract
            break
    doc.close()
    snippet = full_text[:3500]
    prompt = (
        "Extract from this academic paper excerpt: title, authors (comma separated), "
        "and abstract (max 80 words). If unclear, say 'Not found'.\n"
        f"TEXT:\n{snippet}\n\n"
        'Respond as JSON: {"title": "", "authors": "", "abstract": ""}'
    )
    result = call_gemini_json(prompt, max_tokens=400)
    if not result:
        result = {"title": filename, "authors": "Not found", "abstract": "Not found"}
    return {
        "name": filename,
        "title": result.get("title", filename),
        "authors": result.get("authors", "Not found"),
        "abstract": result.get("abstract", "Not found"),
        "full_text": full_text,
    }

def progress_label(name: str) -> str:
    done = section_complete(name)
    icon = "✓" if done else "○"
    return f"{icon} {name}"

# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar() -> None:
    st.sidebar.markdown("## 🔬 ResearchMate AI")
    st.sidebar.caption("Step-by-step research paper assistant")

    completed = sum(1 for s in SECTIONS if section_complete(s))
    st.sidebar.progress(completed / len(SECTIONS))
    st.sidebar.caption(f"{completed} / {len(SECTIONS)} sections complete")

    st.sidebar.markdown("---")
    for s in SECTIONS:
        label = progress_label(s)
        if st.sidebar.button(label, key=f"nav_{s}", use_container_width=True):
            st.session_state["page"] = s

    st.sidebar.markdown("---")
    if not GEMINI_API_KEY:
        st.sidebar.markdown(
            '<div class="rm-warning">⚠️ GEMINI_API_KEY not set. AI features are disabled until '
            "you configure it as an environment variable.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.success("Gemini API connected")

# ============================================================
# PAGE 1: PROJECT SETUP
# ============================================================

def page_project_setup() -> None:
    st.markdown('<div class="rm-section-title">Project Setup</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Define the foundation of your research paper.</div>',
                unsafe_allow_html=True)

    proj = st.session_state["project"]
    col1, col2 = st.columns(2)
    with col1:
        proj["title"] = st.text_input("Paper Title", value=proj["title"])
        proj["domain"] = st.text_input("Research Domain", value=proj["domain"],
                                        placeholder="e.g. Computer Science")
        proj["area"] = st.text_input("Research Area", value=proj["area"],
                                      placeholder="e.g. Natural Language Processing")
    with col2:
        proj["journal"] = st.selectbox(
            "Journal Selection", ["IEEE", "Springer", "ACM", "Elsevier", "Custom"],
            index=["IEEE", "Springer", "ACM", "Elsevier", "Custom"].index(proj["journal"]),
        )
        proj["page_count"] = st.number_input("Target Page Count", min_value=2, max_value=40,
                                              value=proj["page_count"])
        proj["abstract_limit"] = st.number_input("Abstract Word Limit", min_value=100,
                                                   max_value=500, value=proj["abstract_limit"])

    proj["keywords"] = st.text_input("Keywords (comma separated)", value=proj["keywords"])

    st.markdown("---")
    st.subheader("Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Journal", proj["journal"])
    c2.metric("Target Pages", proj["page_count"])
    c3.metric("Abstract Limit", f"{proj['abstract_limit']} words")
    c4.metric("Keywords", len(proj["keywords"].split(",")) if proj["keywords"] else 0)

    guidance_box(
        "A well-scoped title and domain keeps the entire paper focused and helps reviewers "
        "quickly judge relevance.",
        "Researchers usually finalize the title last, but draft a working title early to guide "
        "scope decisions throughout the project.",
    )

# ============================================================
# PAGE 2: RESEARCH TOPIC
# ============================================================

def page_research_topic() -> None:
    st.markdown('<div class="rm-section-title">Research Topic</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Evaluate your topic idea before committing time to it.</div>',
                unsafe_allow_html=True)

    topic = st.session_state["topic"]
    topic["idea"] = st.text_area("Topic Idea", value=topic["idea"], height=120,
                                  placeholder="Describe your research idea in 2-3 sentences...")

    if st.button("Evaluate Topic", type="primary", disabled=not topic["idea"].strip()):
        prompt = (
            "You are an academic research advisor. Evaluate this research topic idea strictly "
            "based on what is written; do not assume unstated context.\n"
            f"TOPIC: {topic['idea']}\n\n"
            "Score each from 1-10 and give one-line reasoning. Also rate dataset availability "
            "(High/Medium/Low/Unknown) and give 3 short actionable suggestions.\n"
            'JSON format: {"clarity": int, "clarity_note": "", "novelty": int, "novelty_note": "", '
            '"feasibility": int, "feasibility_note": "", "dataset_availability": "", '
            '"suggestions": ["", "", ""]}'
        )
        with st.spinner("Evaluating topic..."):
            result = call_gemini_json(prompt, max_tokens=500)
        if result:
            topic["evaluation"] = result

    if topic["evaluation"]:
        ev = topic["evaluation"]
        st.markdown("### Evaluation Results")
        c1, c2, c3, c4 = st.columns(4)
        for col, key, label in [
            (c1, "clarity", "Topic Clarity"), (c2, "novelty", "Novelty Score"),
            (c3, "feasibility", "Feasibility Score"), (c4, None, "Dataset Availability"),
        ]:
            with col:
                if key:
                    val = ev.get(key, "-")
                    note = ev.get(f"{key}_note", "")
                    st.markdown(
                        f'<div class="rm-score"><div class="rm-score-value">{val}/10</div>'
                        f'<div class="rm-score-label">{label}</div></div>',
                        unsafe_allow_html=True,
                    )
                    if note:
                        st.caption(note)
                else:
                    st.markdown(
                        f'<div class="rm-score"><div class="rm-score-value">'
                        f'{ev.get("dataset_availability", "Unknown")}</div>'
                        f'<div class="rm-score-label">{label}</div></div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("### Suggestions")
        for s in ev.get("suggestions", []):
            st.markdown(f"- {s}")

    guidance_box(
        "Evaluating feasibility and novelty early prevents months of wasted effort on a topic "
        "that is too broad, already saturated, or lacks accessible data.",
        "Advisors typically check three things first: is the gap real, is data available, and "
        "can it be completed within the available timeframe.",
    )

# ============================================================
# PAGE 3: REFERENCE PAPERS
# ============================================================

def page_reference_papers() -> None:
    st.markdown('<div class="rm-section-title">Reference Papers</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Upload PDFs to extract titles, authors, and abstracts.</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload PDF papers", type=["pdf"], accept_multiple_files=True)

    if uploaded:
        existing_names = {p["name"] for p in st.session_state["papers"]}
        new_files = [f for f in uploaded if f.name not in existing_names]
        if new_files:
            progress = st.progress(0.0)
            for i, f in enumerate(new_files):
                with st.spinner(f"Extracting {f.name}..."):
                    info = extract_pdf_info(f.read(), f.name)
                    st.session_state["papers"].append(info)
                progress.progress((i + 1) / len(new_files))
            st.success(f"Processed {len(new_files)} new paper(s).")

    papers = st.session_state["papers"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Papers Uploaded", len(papers))
    avg_abs_len = (
        round(sum(len(p["abstract"].split()) for p in papers) / len(papers)) if papers else 0
    )
    c2.metric("Avg. Abstract Length", f"{avg_abs_len} words")
    not_found = sum(1 for p in papers if p["abstract"] == "Not found")
    c3.metric("Incomplete Extractions", not_found)

    st.markdown("---")
    for idx, p in enumerate(papers):
        with st.expander(f"📄 {p['title']}"):
            st.markdown(f"**Authors:** {p['authors']}")
            st.markdown(f"**Abstract:** {p['abstract']}")
            if st.button("Remove", key=f"rm_paper_{idx}"):
                st.session_state["papers"].pop(idx)
                st.rerun()

    if not papers:
        st.info("No reference papers uploaded yet.")

    guidance_box(
        "Reference papers ground your literature review and research gap analysis in real, "
        "verifiable prior work rather than assumptions.",
        "Most researchers collect 15-30 closely related papers before drafting a literature "
        "review, prioritizing the last 5 years unless citing foundational work.",
    )

# ============================================================
# PAGE 4: RESEARCH GAP
# ============================================================

def page_research_gap() -> None:
    st.markdown('<div class="rm-section-title">Research Gap</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Identify trends, limitations, and gaps from your uploaded papers only.</div>',
                unsafe_allow_html=True)

    papers = st.session_state["papers"]
    if not papers:
        st.warning("Upload reference papers first (see 'Reference Papers' section).")
        return

    if st.button("Analyze Research Gap", type="primary"):
        context = "\n\n".join(
            f"Paper {i+1} - {p['title']}: {p['abstract']}" for i, p in enumerate(papers)
        )
        prompt = (
            "You are analyzing ONLY the following uploaded paper abstracts. Do not invent or "
            "reference any study not listed below. If information is insufficient, explicitly "
            "say so for that field.\n\n"
            f"{context}\n\n"
            "Identify: research_trends, common_limitations, future_work, potential_gaps. "
            "Each as a list of short bullet strings grounded strictly in the text above.\n"
            'JSON: {"research_trends": [], "common_limitations": [], "future_work": [], '
            '"potential_gaps": []}'
        )
        with st.spinner("Analyzing uploaded papers..."):
            result = call_gemini_json(prompt, max_tokens=700)
        if result:
            st.session_state["research_gap"] = result

    gap = st.session_state["research_gap"]
    if gap:
        st.markdown(
            '<div class="rm-warning">⚠️ This analysis is based strictly on your uploaded papers. '
            "It does not search external literature.</div>", unsafe_allow_html=True,
        )
        labels = {
            "research_trends": "Research Trends", "common_limitations": "Common Limitations",
            "future_work": "Future Work (as stated by authors)", "potential_gaps": "Potential Research Gaps",
        }
        for key, label in labels.items():
            st.markdown(f"### {label}")
            items = gap.get(key, [])
            if items:
                for it in items:
                    st.markdown(f"- {it}")
            else:
                st.caption("Insufficient information in uploaded papers.")

    guidance_box(
        "A credible research gap must come from evidence in existing literature, not guesswork "
        "— this is what separates a thesis-worthy gap from a vague idea.",
        "Researchers cross-reference 'future work' sections and limitations across multiple "
        "papers to find a gap that is both real and not yet addressed.",
    )

# ============================================================
# PAGE 5: LITERATURE REVIEW
# ============================================================

def page_literature_review() -> None:
    st.markdown('<div class="rm-section-title">Literature Review</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Author-wise, thematic, and comparative analysis.</div>',
                unsafe_allow_html=True)

    papers = st.session_state["papers"]
    if not papers:
        st.warning("Upload reference papers first.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["Author-wise", "Thematic", "Comparative", "Comparison Table"])
    context = "\n\n".join(
        f"{i+1}. {p['title']} by {p['authors']}: {p['abstract']}" for i, p in enumerate(papers)
    )

    with tab1:
        if st.button("Generate Author-wise Review"):
            prompt = (
                f"Based ONLY on these abstracts:\n{context}\n\nWrite a concise author-wise review "
                "(2-3 sentences per paper, grouped by author). Do not add information beyond what "
                "is given."
            )
            with st.spinner("Generating..."):
                st.session_state["lit_review"]["author_wise"] = call_gemini(prompt, max_tokens=900)
        if st.session_state["lit_review"]["author_wise"]:
            st.markdown(st.session_state["lit_review"]["author_wise"])

    with tab2:
        if st.button("Generate Thematic Review"):
            prompt = (
                f"Based ONLY on these abstracts:\n{context}\n\nGroup the papers into 2-4 themes "
                "based on shared methods or focus, and summarize each theme in 2-3 sentences. "
                "Stay strictly within the given content."
            )
            with st.spinner("Generating..."):
                st.session_state["lit_review"]["thematic"] = call_gemini(prompt, max_tokens=900)
        if st.session_state["lit_review"]["thematic"]:
            st.markdown(st.session_state["lit_review"]["thematic"])

    with tab3:
        if st.button("Generate Comparative Summary"):
            prompt = (
                f"Based ONLY on these abstracts:\n{context}\n\nWrite a comparative summary "
                "highlighting similarities and differences in approach across papers. Be factual "
                "and concise."
            )
            with st.spinner("Generating..."):
                st.session_state["lit_review"]["comparative"] = call_gemini(prompt, max_tokens=700)
        if st.session_state["lit_review"]["comparative"]:
            st.markdown(st.session_state["lit_review"]["comparative"])

    with tab4:
        if st.button("Generate Comparison Table"):
            prompt = (
                f"Based ONLY on these abstracts:\n{context}\n\nExtract for each paper: author, "
                "method, dataset, findings, limitations. If a field is not mentioned, write "
                "'Not specified'. Do not fabricate.\n"
                'JSON list: [{"author": "", "method": "", "dataset": "", "findings": "", '
                '"limitations": ""}]'
            )
            with st.spinner("Building table..."):
                raw = call_gemini(prompt + "\n\nRespond ONLY with valid JSON array.", max_tokens=900)
                if raw:
                    cleaned = raw.strip().strip("`")
                    if cleaned.lower().startswith("json"):
                        cleaned = cleaned[4:].strip()
                    try:
                        rows = json.loads(cleaned)
                        st.session_state["lit_review"]["table"] = pd.DataFrame(rows)
                    except json.JSONDecodeError:
                        st.warning("Could not parse table from AI response.")

        if st.session_state["lit_review"]["table"] is not None:
            edited = st.data_editor(
                st.session_state["lit_review"]["table"], num_rows="dynamic",
                use_container_width=True,
            )
            st.session_state["lit_review"]["table"] = edited

    guidance_box(
        "A literature review demonstrates you understand the field's landscape and justifies "
        "why your research is needed.",
        "Most papers structure this as thematic grouping rather than a flat list, ending with a "
        "transition into the identified research gap.",
    )

# ============================================================
# PAGE 6: METHODOLOGY
# ============================================================

def page_methodology() -> None:
    st.markdown('<div class="rm-section-title">Methodology</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Describe your research design — nothing here is fabricated.</div>',
                unsafe_allow_html=True)

    m = st.session_state["methodology"]
    col1, col2 = st.columns(2)
    with col1:
        m["type"] = st.selectbox(
            "Research Type",
            ["Experimental", "Survey", "Case Study", "Machine Learning", "Hybrid"],
            index=["Experimental", "Survey", "Case Study", "Machine Learning", "Hybrid"].index(m["type"]),
        )
        m["dataset"] = st.text_input("Dataset (name or description)", value=m["dataset"])
        m["sample_size"] = st.text_input("Sample Size", value=m["sample_size"])
    with col2:
        m["tools"] = st.text_input("Tools Used", value=m["tools"])
        m["metrics"] = st.text_input("Evaluation Metrics", value=m["metrics"])

    if st.button("Generate Methodology", type="primary"):
        if not m["dataset"].strip():
            st.markdown(
                '<div class="rm-warning">⚠️ No dataset specified. The methodology will note this '
                "as unspecified rather than inventing one.</div>", unsafe_allow_html=True,
            )
        prompt = (
            "Organize the following researcher-provided inputs into a formal methodology "
            "write-up with sections: Research Design, Data Collection, Processing, Analysis, "
            "Evaluation. Use ONLY the inputs given. If a field is empty or missing, write "
            "'Not specified by researcher' for that part instead of inventing details.\n"
            f"Research Type: {m['type']}\nDataset: {m['dataset'] or 'Not specified'}\n"
            f"Sample Size: {m['sample_size'] or 'Not specified'}\n"
            f"Tools: {m['tools'] or 'Not specified'}\nMetrics: {m['metrics'] or 'Not specified'}"
        )
        with st.spinner("Organizing methodology..."):
            m["generated"] = call_gemini(prompt, max_tokens=700)

    if m["generated"]:
        st.markdown("### Generated Methodology")
        st.markdown(m["generated"])

    guidance_box(
        "Reviewers judge reproducibility primarily through the methodology section — vague or "
        "fabricated details are a common rejection reason.",
        "Strong methodology sections state exactly what was done, with what data, and how it "
        "was measured, leaving no ambiguity for replication.",
    )

# ============================================================
# PAGE 7: PAPER BUILDER
# ============================================================

PAPER_SECTION_CONFIG = [
    ("introduction", "Generate Introduction",
     "Introduces the problem, motivation, and contribution of the paper."),
    ("literature_review", "Generate Literature Review",
     "Synthesizes prior work and leads into the research gap."),
    ("methodology", "Generate Methodology",
     "Formal write-up of research design and process."),
    ("results", "Generate Results",
     "Presents actual findings — requires user-provided results."),
    ("discussion", "Generate Discussion",
     "Interprets results in context of literature and limitations."),
    ("conclusion", "Generate Conclusion",
     "Summarizes contribution and future work."),
    ("abstract", "Generate Abstract",
     "Condenses the full paper — generated last, after all sections exist."),
]

def _build_paper_context() -> str:
    proj = st.session_state["project"]
    gap = st.session_state["research_gap"]
    m = st.session_state["methodology"]
    parts = [
        f"Title: {proj['title']}", f"Domain: {proj['domain']} / {proj['area']}",
        f"Keywords: {proj['keywords']}",
    ]
    if gap:
        parts.append(f"Identified gaps: {gap.get('potential_gaps', [])}")
    if m["generated"]:
        parts.append(f"Methodology summary: {m['generated'][:600]}")
    return "\n".join(parts)

def page_paper_builder() -> None:
    st.markdown('<div class="rm-section-title">Paper Builder</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Generate each section independently to minimize hallucination.</div>',
                unsafe_allow_html=True)

    sections = st.session_state["paper_sections"]
    context = _build_paper_context()

    st.markdown("### Results Input (required before generating Results)")
    st.session_state["results_input"] = st.text_area(
        "Paste your actual experimental results, metrics, or findings here",
        value=st.session_state["results_input"], height=100,
        placeholder="e.g. Model achieved 87.3% accuracy on test set X using metric Y...",
    )

    for key, btn_label, desc in PAPER_SECTION_CONFIG:
        st.markdown(f'<div class="rm-card"><b>{btn_label.replace("Generate ", "")}</b><br>'
                    f'<span style="color:#6b7280;font-size:0.85rem">{desc}</span></div>',
                    unsafe_allow_html=True)

        if key == "abstract":
            others_done = all(sections[k] for k in sections if k != "abstract")
            disabled = not others_done
            if disabled:
                st.caption("⚠️ Generate all other sections first.")
        elif key == "results":
            disabled = not st.session_state["results_input"].strip()
            if disabled:
                st.caption("⚠️ Provide actual results above before generating this section.")
        else:
            disabled = False

        if st.button(btn_label, key=f"gen_{key}", disabled=disabled):
            if key == "abstract":
                full_text = "\n".join(f"{k}: {v}" for k, v in sections.items() if v and k != "abstract")
                proj = st.session_state["project"]
                prompt = (
                    f"Write an academic abstract (max {proj['abstract_limit']} words) summarizing "
                    f"the following paper sections. Use ONLY the information given; do not add "
                    f"new claims.\n{full_text[:4000]}"
                )
            elif key == "results":
                prompt = (
                    "Write a formal Results section based STRICTLY on the following "
                    "researcher-provided data. Do not invent any numbers, accuracy values, or "
                    f"outcomes not stated.\nCONTEXT: {context}\n"
                    f"RESULTS DATA: {st.session_state['results_input']}"
                )
            elif key == "literature_review" and st.session_state["lit_review"]["thematic"]:
                prompt = (
                    f"Rewrite the following into a formal Literature Review section for an "
                    f"academic paper:\n{st.session_state['lit_review']['thematic']}"
                )
            elif key == "methodology" and st.session_state["methodology"]["generated"]:
                prompt = (
                    f"Format the following into a formal Methodology section for an academic "
                    f"paper:\n{st.session_state['methodology']['generated']}"
                )
            else:
                prompt = (
                    f"Write the {key.replace('_', ' ').title()} section of an academic paper. "
                    f"Context:\n{context}\nBe formal, concise, and avoid fabricating data, "
                    "statistics, or citations not provided."
                )
            with st.spinner(f"Generating {key.replace('_', ' ')}..."):
                sections[key] = call_gemini(prompt, max_tokens=900)

        if sections[key]:
            with st.expander(f"View {key.replace('_', ' ').title()}", expanded=False):
                edited = st.text_area("Edit content", value=sections[key], height=200,
                                       key=f"edit_{key}", label_visibility="collapsed")
                sections[key] = edited

    guidance_box(
        "Generating sections independently — rather than the whole paper at once — keeps each "
        "piece grounded in specific inputs and easier to fact-check.",
        "Most first-time researchers draft Methodology and Results first since they're fact-based, "
        "then Introduction and Abstract last since these require the full picture.",
    )

# ============================================================
# PAGE 8: AUTHORS
# ============================================================

def page_authors() -> None:
    st.markdown('<div class="rm-section-title">Authors</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Add author details for the final manuscript.</div>',
                unsafe_allow_html=True)

    with st.form("author_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Name")
            designation = st.text_input("Designation")
            department = st.text_input("Department")
        with c2:
            institute = st.text_input("Institute")
            email = st.text_input("Email")
            orcid = st.text_input("ORCID")
        if st.form_submit_button("Add Author", type="primary"):
            if name.strip():
                st.session_state["authors"].append({
                    "name": name, "designation": designation, "department": department,
                    "institute": institute, "email": email, "orcid": orcid,
                })
            else:
                st.warning("Name is required.")

    st.markdown("---")
    st.subheader("Author Preview")
    for i, a in enumerate(st.session_state["authors"]):
        st.markdown(
            f"""<div class="rm-card"><b>{a['name']}</b> — {a['designation']}<br>
            {a['department']}, {a['institute']}<br>
            ✉️ {a['email']} {f"| ORCID: {a['orcid']}" if a['orcid'] else ""}</div>""",
            unsafe_allow_html=True,
        )
        if st.button("Remove", key=f"rm_author_{i}"):
            st.session_state["authors"].pop(i)
            st.rerun()

    if not st.session_state["authors"]:
        st.info("No authors added yet.")

# ============================================================
# PAGE 9: FIGURES & TABLES
# ============================================================

def page_figures_tables() -> None:
    st.markdown('<div class="rm-section-title">Figures & Tables</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Upload data to generate charts, or upload images directly.</div>',
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Charts from CSV", "Image Uploads"])

    with tab1:
        csv_file = st.file_uploader("Upload CSV", type=["csv"])
        if csv_file:
            df = pd.read_csv(csv_file)
            st.session_state["datasets"][csv_file.name] = df
            st.dataframe(df.head(), use_container_width=True)

        if st.session_state["datasets"]:
            ds_name = st.selectbox("Select dataset", list(st.session_state["datasets"].keys()))
            df = st.session_state["datasets"][ds_name]
            cols = df.columns.tolist()
            chart_type = st.selectbox("Chart Type", ["Bar Chart", "Pie Chart", "Line Chart", "Scatter Plot"])
            c1, c2 = st.columns(2)
            x_col = c1.selectbox("X / Category", cols)
            y_col = c2.selectbox("Y / Value", cols)

            if st.button("Generate Chart", type="primary"):
                try:
                    if chart_type == "Bar Chart":
                        fig = px.bar(df, x=x_col, y=y_col)
                    elif chart_type == "Pie Chart":
                        fig = px.pie(df, names=x_col, values=y_col)
                    elif chart_type == "Line Chart":
                        fig = px.line(df, x=x_col, y=y_col)
                    else:
                        fig = px.scatter(df, x=x_col, y=y_col)
                    st.plotly_chart(fig, use_container_width=True)
                    st.session_state["figures"].append({
                        "type": chart_type, "x": x_col, "y": y_col, "dataset": ds_name,
                    })
                except Exception as e:
                    st.error(f"Could not generate chart: {e}")

    with tab2:
        images = st.file_uploader("Upload images", type=["png", "jpg", "jpeg"],
                                   accept_multiple_files=True)
        if images:
            for img in images:
                st.image(img, caption=img.name, width=300)
                meta = {"name": img.name, "size_kb": round(len(img.getvalue()) / 1024, 1)}
                if meta not in [f.get("meta") for f in st.session_state["figures"]]:
                    st.session_state["figures"].append({"type": "image", "meta": meta})

    guidance_box(
        "Figures and tables let reviewers grasp results faster than text alone, and are often "
        "the first thing skimmed.",
        "Each figure typically gets a caption explaining what it shows and why it matters, "
        "placed close to where it's first referenced in text.",
    )

# ============================================================
# PAGE 10: CITATIONS
# ============================================================

CITATION_STYLES = ["IEEE", "APA", "MLA", "Chicago"]

def format_citation(entry: dict, style: str) -> str:
    authors = entry.get("authors", "Unknown Author")
    title = entry.get("title", "Untitled")
    year = entry.get("year", "n.d.")
    source = entry.get("source", "")
    if style == "IEEE":
        return f'{authors}, "{title}," {source}, {year}.'
    if style == "APA":
        return f"{authors} ({year}). {title}. {source}."
    if style == "MLA":
        return f'{authors}. "{title}." {source}, {year}.'
    return f"{authors}. {title}. {source}, {year}."

def page_citations() -> None:
    st.markdown('<div class="rm-section-title">Citations</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Manage references — no fabricated citations are generated.</div>',
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Add Citation", "All Citations"])

    with tab1:
        method = st.radio("Input Method", ["Manual Entry", "DOI", "URL"], horizontal=True)
        with st.form("citation_form", clear_on_submit=True):
            if method == "Manual Entry":
                authors = st.text_input("Authors")
                title = st.text_input("Title")
                year = st.text_input("Year")
                source = st.text_input("Journal/Conference/Publisher")
            elif method == "DOI":
                doi = st.text_input("DOI")
                authors = title = year = source = ""
            else:
                url = st.text_input("URL")
                authors = title = year = source = ""

            if st.form_submit_button("Add Citation", type="primary"):
                if method == "Manual Entry" and title.strip():
                    st.session_state["citations"].append({
                        "authors": authors or "Unknown Author", "title": title,
                        "year": year or "n.d.", "source": source,
                    })
                elif method == "DOI" and doi.strip():
                    st.session_state["citations"].append({
                        "authors": "Author (verify via DOI)", "title": f"DOI: {doi}",
                        "year": "n.d.", "source": "Verify details manually",
                    })
                    st.markdown(
                        '<div class="rm-warning">⚠️ DOI lookup was not auto-resolved. Please verify '
                        "and edit citation details manually.</div>", unsafe_allow_html=True,
                    )
                elif method == "URL" and url.strip():
                    st.session_state["citations"].append({
                        "authors": "Unknown Author", "title": url,
                        "year": "n.d.", "source": "Web Source",
                    })
                else:
                    st.warning("Please fill the required field.")

    with tab2:
        if not st.session_state["citations"]:
            st.info("No citations added yet.")
        else:
            style = st.selectbox("Citation Style", CITATION_STYLES)
            for i, entry in enumerate(st.session_state["citations"]):
                formatted = format_citation(entry, style)
                st.markdown(f'<div class="rm-card">{formatted}</div>', unsafe_allow_html=True)
                c1, c2 = st.columns([3, 1])
                c1.code(formatted, language=None)
                if c2.button("Remove", key=f"rm_cite_{i}"):
                    st.session_state["citations"].pop(i)
                    st.rerun()

    guidance_box(
        "Accurate citation formatting is required by every journal and protects you from "
        "accidental misattribution or plagiarism claims.",
        "Researchers maintain a single master reference list early on and format it to the "
        "target journal's style only at the final draft stage.",
    )

# ============================================================
# PAGE 11: EXPORT
# ============================================================

def escape_latex(text: str) -> str:
    if not text:
        return ""
    replacements = {
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text

def build_latex() -> str:
    proj = st.session_state["project"]
    sections = st.session_state["paper_sections"]
    authors = st.session_state["authors"]

    author_block = " \\and ".join(
        f"{escape_latex(a['name'])}\\\\{escape_latex(a['institute'])}" for a in authors
    ) or "Author Name\\\\Institute"

    body = []
    order = ["abstract", "introduction", "literature_review", "methodology", "results",
              "discussion", "conclusion"]
    titles = {
        "abstract": None, "introduction": "Introduction", "literature_review": "Literature Review",
        "methodology": "Methodology", "results": "Results", "discussion": "Discussion",
        "conclusion": "Conclusion",
    }
    abstract_tex = ""
    for key in order:
        content = sections.get(key)
        if not content:
            continue
        if key == "abstract":
            abstract_tex = escape_latex(content)
        else:
            body.append(f"\\section{{{titles[key]}}}\n{escape_latex(content)}\n")

    citation_keys = [f"ref{i+1}" for i in range(len(st.session_state["citations"]))]
    cite_cmd = "\n".join(f"\\cite{{{k}}}" for k in citation_keys[:3]) if citation_keys else ""

    return f"""\\documentclass[conference]{{IEEEtran}}
\\usepackage{{cite}}
\\begin{{document}}
\\title{{{escape_latex(proj['title'] or 'Untitled Paper')}}}
\\author{{{author_block}}}
\\maketitle

\\begin{{abstract}}
{abstract_tex or 'Abstract not yet generated.'}
\\end{{abstract}}

\\begin{{IEEEkeywords}}
{escape_latex(proj['keywords'])}
\\end{{IEEEkeywords}}

{''.join(body)}

\\bibliographystyle{{IEEEtran}}
\\bibliography{{references}}
\\end{{document}}
"""

def build_bibtex() -> str:
    entries = []
    for i, c in enumerate(st.session_state["citations"]):
        key = f"ref{i+1}"
        entries.append(
            f"@article{{{key},\n"
            f"  author = {{{c.get('authors', 'Unknown')}}},\n"
            f"  title = {{{c.get('title', 'Untitled')}}},\n"
            f"  year = {{{c.get('year', 'n.d.')}}},\n"
            f"  journal = {{{c.get('source', '')}}}\n"
            f"}}\n"
        )
    return "\n".join(entries) if entries else "% No citations added yet\n"

def build_metadata() -> dict:
    return {
        "project": st.session_state["project"],
        "authors": st.session_state["authors"],
        "topic_evaluation": st.session_state["topic"]["evaluation"],
        "num_reference_papers": len(st.session_state["papers"]),
        "num_citations": len(st.session_state["citations"]),
        "sections_completed": [k for k, v in st.session_state["paper_sections"].items() if v],
        "exported_at": datetime.utcnow().isoformat() + "Z",
    }

def page_export() -> None:
    st.markdown('<div class="rm-section-title">Export</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-subtitle">Download your paper as a ready-to-compile LaTeX package.</div>',
                unsafe_allow_html=True)

    completed = sum(1 for s in SECTIONS[:-1] if section_complete(s))
    st.progress(completed / (len(SECTIONS) - 1))
    st.caption(f"{completed} of {len(SECTIONS) - 1} sections complete")

    missing = [s for s in ["Project Setup", "Authors", "Paper Builder"] if not section_complete(s)]
    if missing:
        st.markdown(
            f'<div class="rm-warning">⚠️ Incomplete sections: {", ".join(missing)}. '
            "Export will still work but the paper may be incomplete.</div>",
            unsafe_allow_html=True,
        )

    if st.button("Generate Export Package", type="primary"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("paper.tex", build_latex())
            zf.writestr("references.bib", build_bibtex())
            zf.writestr("metadata.json", json.dumps(build_metadata(), indent=2, default=str))
        buf.seek(0)
        st.session_state["export_buffer"] = buf.getvalue()
        st.success("Package generated successfully.")

    if "export_buffer" in st.session_state:
        st.download_button(
            "Download ZIP Package", data=st.session_state["export_buffer"],
            file_name=f"{(st.session_state['project']['title'] or 'research_paper').replace(' ', '_')}.zip",
            mime="application/zip", type="primary",
        )

    with st.expander("Preview paper.tex"):
        st.code(build_latex(), language="latex")

    guidance_box(
        "A clean LaTeX export saves hours of manual formatting and reduces submission errors "
        "for journal templates like IEEE or Springer.",
        "Most researchers still hand-check the compiled PDF before submission, especially "
        "figure placement and citation numbering.",
    )

# ============================================================
# MAIN ROUTER
# ============================================================

PAGE_RENDERERS = {
    "Project Setup": page_project_setup,
    "Research Topic": page_research_topic,
    "Reference Papers": page_reference_papers,
    "Research Gap": page_research_gap,
    "Literature Review": page_literature_review,
    "Methodology": page_methodology,
    "Paper Builder": page_paper_builder,
    "Authors": page_authors,
    "Figures & Tables": page_figures_tables,
    "Citations": page_citations,
    "Export": page_export,
}

def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_sidebar()
    renderer = PAGE_RENDERERS.get(st.session_state["page"], page_project_setup)
    renderer()

if __name__ == "__main__":
    main()
