"""Survey Response Theme Analyzer - Streamlit UI (Groq + pandas)."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import analyzer as az

load_dotenv()
SAMPLE_PATH = Path(__file__).parent / "data" / "survey_responses.csv"

st.set_page_config(page_title="Survey Response Theme Analyzer", page_icon="📊", layout="wide")


def get_api_key():
    """Read GROQ_API_KEY from st.secrets first, then environment / .env."""
    try:
        key = st.secrets["GROQ_API_KEY"]
        if key:
            return key
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def get_client():
    key = get_api_key()
    if not key:
        st.error("GROQ_API_KEY not found. Add it to Streamlit secrets or a local .env file (see .env.example).")
        return None
    from groq import Groq
    return Groq(api_key=key)


def reset_downstream():
    for k in ("themes_df", "tagged", "themes_used", "assign_warnings", "report_md", "review"):
        st.session_state[k] = None


for k in ("data_key", "df", "warnings", "themes_df", "tagged", "themes_used",
          "assign_warnings", "report_md", "review"):
    st.session_state.setdefault(k, None)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    model = st.text_input("Groq model", az.DEFAULT_MODEL)
    prompt_version = st.selectbox("Assignment prompt", list(az.ASSIGN_PROMPTS), index=1)
    batch_size = st.slider("Answers per batch", 10, 40, 20, step=5)
    sample_n = st.slider("Answers sampled for theme proposal", 30, 100, 60, step=10)
    st.caption("Only anonymised answer text is sent to the LLM - never the whole CSV, never names or contact details.")

st.title("📊 Survey Response Theme Analyzer")
st.write("Turn open-ended survey answers into themes, counts and representative quotes.")

# ------------------------------------------------------------- 1. load data
st.header("1. Upload & preview")
source = st.radio("Data source", ["Upload CSV", "Use sample dataset"], horizontal=True)
loader, key = None, None
if source == "Upload CSV":
    up = st.file_uploader("Upload survey_responses.csv", type=["csv"])
    if up is not None:
        key, loader = ("upload", up.name, up.size), (lambda: az.read_csv(up))
else:
    key, loader = ("sample",), (lambda: az.read_csv(SAMPLE_PATH))

if key is None:
    st.info("Upload a CSV with columns: " + ", ".join(az.REQUIRED_COLUMNS))
    st.stop()

if key != st.session_state.data_key:
    try:
        df, warns = az.validate_dataframe(loader())
    except az.AnalyzerError as e:
        st.error(str(e))
        st.session_state.data_key = None
        st.stop()
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the file: {e}")
        st.stop()
    st.session_state.update(data_key=key, df=df, warnings=warns)
    reset_downstream()

df = st.session_state.df
for w in st.session_state.warnings or []:
    st.warning(w)

c1, c2, c3 = st.columns(3)
c1.metric("Answers uploaded", len(df))
c2.metric("Respondent groups", df["respondent_group"].nunique())
c3.metric("Overall avg satisfaction", f"{df['satisfaction'].mean():.2f}")
with st.expander("Preview data (answers shown anonymised)", expanded=True):
    st.dataframe(df.drop(columns=["answer"]).rename(columns={"answer_clean": "answer (anonymised)"}),
                 width="stretch", height=280)

sat = az.satisfaction_by_group(df)
a, b = st.columns([1, 2])
a.subheader("Satisfaction by group")
a.dataframe(sat, width="stretch", hide_index=True)
b.bar_chart(sat.set_index("respondent_group")["avg_satisfaction"], y_label="Average satisfaction (1-5)")

# ------------------------------------------------------- 2. propose themes
st.header("2. Propose & approve themes")
if st.button("Propose themes with AI", type="primary"):
    client = get_client()
    if client:
        try:
            with st.spinner("Reading a sample of answers..."):
                themes = az.propose_themes(client, model, az.sample_answers(df, sample_n),
                                           az.load_prompt("01_propose_themes.txt"))
            st.session_state.themes_df = pd.DataFrame(themes)
            st.session_state.tagged = st.session_state.report_md = st.session_state.review = None
        except az.AnalyzerError as e:
            st.error(str(e))

themes_ok = None
if st.session_state.themes_df is not None:
    st.caption("Edit, rename, add or delete rows. Keep 5-8 themes; 'Other' is added automatically.")
    edited = st.data_editor(st.session_state.themes_df, num_rows="dynamic", width="stretch",
                            key="theme_editor")
    try:
        themes_ok = az.clean_themes(edited.to_dict("records"))
        st.success(f"{len(themes_ok)} themes approved: " + ", ".join(t["name"] for t in themes_ok))
    except az.AnalyzerError as e:
        st.error(str(e))

# --------------------------------------------------------- 3. assign themes
st.header("3. Assign every answer to a theme")
if st.button("Assign themes", disabled=themes_ok is None):
    client = get_client()
    if client:
        bar = st.progress(0.0, text="Assigning answers in batches...")
        try:
            tagged, warns = az.assign_themes(client, model, df, themes_ok,
                                             az.load_prompt(az.ASSIGN_PROMPTS[prompt_version]),
                                             batch_size, progress=lambda p: bar.progress(p))
            st.session_state.update(tagged=tagged, themes_used=themes_ok, assign_warnings=warns,
                                    report_md=None, review=None)
        except az.AnalyzerError as e:
            st.error(str(e))
        bar.empty()

tagged, themes_used = st.session_state.tagged, st.session_state.themes_used
if tagged is not None:
    for w in st.session_state.assign_warnings or []:
        st.warning(w)
    total, assigned, ok = az.assignment_check(tagged, themes_used)
    m1, m2, m3 = st.columns(3)
    m1.metric("Answers uploaded", total)
    m2.metric("Answers assigned", assigned)
    m3.metric("Total check", "✅ match" if ok else "❌ mismatch")
    if not ok:
        st.error("Assigned total does not equal uploaded total. Re-run the assignment.")

    # ---------------------------------------------------------- 4. results
    st.header("4. Results")
    stats = az.theme_stats(tagged, themes_used)
    left, right = st.columns([1, 2])
    left.subheader("Theme counts")
    left.dataframe(stats.sort_values("count", ascending=False), width="stretch", hide_index=True)
    right.subheader("Theme frequency by respondent group")
    right.bar_chart(az.theme_by_group(tagged), stack=False, horizontal=True, y_label="Theme")

    st.subheader("Theme-tagged table")
    f1, f2 = st.columns(2)
    groups = f1.multiselect("Respondent group", sorted(tagged["respondent_group"].unique()))
    th = f2.multiselect("Theme", sorted(tagged["theme"].unique()))
    view = tagged
    if groups:
        view = view[view["respondent_group"].isin(groups)]
    if th:
        view = view[view["theme"].isin(th)]
    view = view[["response_id", "respondent_group", "question", "answer_clean", "satisfaction",
                 "theme", "assignment_source"]].rename(columns={"answer_clean": "answer (anonymised)"})
    st.caption(f"{len(view)} of {len(tagged)} rows shown")
    st.dataframe(view, width="stretch", height=300)
    st.download_button("⬇️ Download tagged CSV", view.to_csv(index=False).encode("utf-8"),
                       "survey_responses_tagged.csv", "text/csv")

    # ------------------------------------------------------------ 5. report
    st.header("5. Theme report")
    if st.button("Write theme report"):
        client = get_client()
        if client:
            try:
                with st.spinner("Writing report..."):
                    st.session_state.report_md = az.generate_report(
                        client, model, tagged, themes_used, az.load_prompt("03_theme_report.txt"))
            except az.AnalyzerError as e:
                st.error(str(e))
    if st.session_state.report_md:
        st.markdown(st.session_state.report_md)
        st.download_button("⬇️ Download report (.md)", st.session_state.report_md.encode("utf-8"),
                           "theme_report.md", "text/markdown")

    # ----------------------------------------------------- 6. manual check
    st.header("6. Manual agreement check")
    st.caption("Tick 'i_agree' when the AI's theme is right for the answer. Unticked = disagree.")
    if st.session_state.review is None or st.button("Draw a new random sample of 20"):
        st.session_state.review = az.draw_review_sample(tagged, 20)
    reviewed = st.data_editor(st.session_state.review, width="stretch", hide_index=True,
                              disabled=["response_id", "answer", "theme"], key="review_editor")
    rate = az.agreement_rate(reviewed)
    st.metric(f"Agreement ({int(reviewed['i_agree'].sum())} of {len(reviewed)})", f"{rate:.0f}%")
    st.caption("Copy this number into README.md and test-log.md.")
