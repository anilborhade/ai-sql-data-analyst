"""
analyst_engine.py
Backend for the AI Data Analyst: question -> safe SQL -> DataFrame -> explanation.

Safety layers:
  1. Read-only database connection (SQLite mode=ro)
  2. SQL validation (single SELECT/WITH only, forbidden keywords blocked)
  3. Automatic row limit
  4. Retry loop that feeds errors back to the model
"""

import re

import pandas as pd
from langchain_community.utilities import SQLDatabase
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy import create_engine, text

MAX_ROWS = 1000

FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|PRAGMA|ATTACH|DETACH|"
    r"VACUUM|REINDEX|EXEC)\b",
    re.IGNORECASE,
)

# Business definitions the model cannot guess from the schema alone.
BUSINESS_RULES = """
- Revenue of an order line = quantity * unit_price * (1 - discount_pct / 100.0)
- Profit of an order line = revenue minus quantity * products.cost_price
- Unless the question says otherwise, only count orders with status = 'Delivered'
- Dates are stored as text in YYYY-MM-DD format
- Join path: customers -> orders -> order_items -> products
"""


# ---------- Database ----------
def init_database(db_path: str = "sales_analytics.db"):
    """Open the database READ-ONLY. Even if bad SQL slips through, it cannot write."""
    engine = create_engine(f"sqlite:///file:{db_path}?mode=ro&uri=true")
    db = SQLDatabase(engine, sample_rows_in_table_info=2)
    return engine, db


# ---------- Validation ----------
def validate_sql(raw_sql: str) -> str:
    """Clean the model output and block anything that is not one safe SELECT."""
    cleaned = re.sub(r"```(?:sql)?", "", raw_sql, flags=re.IGNORECASE).strip()
    cleaned = cleaned.rstrip(";").strip()

    if not cleaned:
        raise ValueError("The model returned an empty query.")

    # "probe" = query with text values and comments removed, used only for checks.
    # This way a customer named 'Drop' or a ';' inside quotes is not a false alarm.
    probe = re.sub(r"'(?:[^']|'')*'", "''", cleaned)
    probe = re.sub(r"--[^\n]*", " ", probe)
    probe = re.sub(r"/\*.*?\*/", " ", probe, flags=re.DOTALL).strip()

    if ";" in probe:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", probe, re.IGNORECASE):
        raise ValueError("Only read-only SELECT queries are allowed.")
    match = FORBIDDEN.search(probe)
    if match:
        raise ValueError(f"Blocked keyword in query: {match.group(0).upper()}")

    if not re.search(r"\bLIMIT\s+\d+", probe, re.IGNORECASE):
        cleaned += f"\nLIMIT {MAX_ROWS}"

    return cleaned


# ---------- LLM steps ----------
def generate_sql(llm, schema, question, dialect="sqlite", previous_sql=None, error=None):
    retry_note = ""
    if previous_sql and error:
        retry_note = (
            "\nYour previous attempt failed.\n"
            f"Previous SQL:\n{previous_sql}\n"
            f"Error:\n{error}\n"
            "Fix the problem and return a corrected query.\n"
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a senior data analyst. Write ONE read-only SQL query that answers "
            "the user's question. Return only the raw SQL: no markdown, no comments, "
            "no explanation.\n\n"
            "Rules:\n"
            "- SQL dialect: {dialect}. Use only functions that dialect supports "
            "(in sqlite use strftime('%Y-%m', col) for monthly grouping).\n"
            "- Use only the tables and columns in the schema. Never invent columns.\n"
            "- Order time series chronologically.\n\n"
            "Business definitions:\n{rules}\n"
            "Schema:\n{schema}\n{retry_note}",
        ),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({
        "dialect": dialect,
        "rules": BUSINESS_RULES,
        "schema": schema,
        "retry_note": retry_note,
        "question": question,
    })


def execute_query(engine, sql_query: str) -> pd.DataFrame:
    with engine.connect() as conn:
        result = conn.execute(text(sql_query))
        return pd.DataFrame(result.fetchall(), columns=list(result.keys()))


def answer_question(llm, engine, schema, question, max_retries: int = 2) -> dict:
    """Generate -> validate -> run. On failure, send the error back and try again."""
    previous_sql, error = None, None

    for attempt in range(1, max_retries + 2):
        raw = generate_sql(llm, schema, question, engine.dialect.name, previous_sql, error)
        try:
            sql = validate_sql(raw)
            df = execute_query(engine, sql)
            return {"sql": sql, "df": df, "attempts": attempt}
        except Exception as exc:
            previous_sql, error = raw, str(exc)

    raise RuntimeError(
        f"No working query after {max_retries + 1} attempts. Last error: {error}"
    )


def explain_results(llm, question: str, sql_query: str, df: pd.DataFrame) -> str:
    preview = df.head(20).to_string(index=False)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a data analyst talking to a business manager. In 3-4 short, "
            "plain-English sentences, explain what the results show. Mention the key "
            "numbers and any clear trend or comparison. Do not mention SQL. "
            "Amounts are in Indian rupees (INR).",
        ),
        ("human", "Question: {question}\nQuery used: {sql}\nResults:\n{preview}"),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question, "sql": sql_query, "preview": preview})
