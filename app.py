"""
app.py
Streamlit front end for the AI Data Analyst.
Run with:  streamlit run app.py
"""

import os
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from analyst_engine import answer_question, explain_results, init_database

load_dotenv()

st.set_page_config(page_title="Real-Time AI Data Analyst", page_icon="📊", layout="wide")

FALLBACK_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
PREFERRED_MODEL = "openai/gpt-oss-120b"
EXAMPLES = [
    "What is the total delivered revenue by region?",
    "Show monthly revenue for 2026",
    "Who are the top 5 customers by spend?",
    "Which product category has the best profit margin?",
]


# ---------- Cached helpers ----------
@st.cache_resource
def load_db():
    return init_database("sales_analytics.db")


@st.cache_data(ttl=3600)
def list_models(api_key: str):
    """Ask Groq which models this key can use, so the list never goes stale."""
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        resp.raise_for_status()
        ids = [m["id"] for m in resp.json()["data"]]
        skip = ("whisper", "guard", "tts", "playai", "orpheus")
        chat_models = sorted(i for i in ids if not any(s in i.lower() for s in skip))
        return chat_models or FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


def make_chart(df):
    """Pick a simple chart from the result shape. Return None if it doesn't fit."""
    if len(df) < 2 or len(df.columns) < 2:
        return None
    num_cols = df.select_dtypes("number").columns.tolist()
    other_cols = [c for c in df.columns if c not in num_cols]
    if not num_cols or not other_cols:
        return None

    x, y = other_cols[0], num_cols[0]
    is_time = any(k in x.lower() for k in ("date", "month", "year", "week", "day", "quarter"))
    fig = px.line(df, x=x, y=y, markers=True) if is_time else px.bar(df, x=x, y=y)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=380)
    return fig


def render_answer(item):
    st.write(item["explanation"])

    fig = make_chart(item["df"])
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, key=f"chart_{item['id']}")

    st.dataframe(item["df"], use_container_width=True, hide_index=True)
    st.download_button(
        "Download CSV",
        item["df"].to_csv(index=False).encode("utf-8"),
        file_name="result.csv",
        mime="text/csv",
        key=f"dl_{item['id']}",
    )
    with st.expander(f"SQL used (attempts: {item['attempts']})"):
        st.code(item["sql"], language="sql")


# ---------- Sidebar ----------
engine, db = load_db()
schema = db.get_table_info()

st.sidebar.title("⚙️ Settings")
api_key = st.sidebar.text_input(
    "Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password", help="Get your API key from https://groq.com/account/api-keys"
)

models = list_models(api_key) if api_key else FALLBACK_MODELS
default_index = models.index(PREFERRED_MODEL) if PREFERRED_MODEL in models else 0
model_name = st.sidebar.selectbox("Model", models, index=default_index)

st.sidebar.divider()
st.sidebar.subheader("Try an example")
clicked = None
for example in EXAMPLES:
    if st.sidebar.button(example, use_container_width=True):
        clicked = example

with st.sidebar.expander("Database schema"):
    st.code(schema, language="sql")

# ---------- Main page ----------
st.title("📊 Real-Time AI Data Analyst")
st.caption("Ask a business question in plain English. The AI writes the SQL, runs it safely, and explains the answer.")

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        render_answer(item)

question = st.chat_input("Ask a question about the sales data...") or clicked

if question:
    if not api_key:
        st.warning("Add your Groq API key in the sidebar (or in your .env file) first.")
        st.stop()

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                llm = ChatGroq(model=model_name, temperature=0, api_key=api_key)
                result = answer_question(llm, engine, schema, question)
                explanation = explain_results(llm, question, result["sql"], result["df"])
            except Exception as exc:
                st.error(f"Could not answer that question. {exc}")
                st.stop()

        item = {
            "id": len(st.session_state.history),
            "question": question,
            "sql": result["sql"],
            "df": result["df"],
            "attempts": result["attempts"],
            "explanation": explanation,
        }
        render_answer(item)
        st.session_state.history.append(item)
