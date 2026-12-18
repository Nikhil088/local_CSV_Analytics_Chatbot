import re

import ollama
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Local CSV Analytics Chatbot", layout="wide")
st.title("Local CSV Analytics Chatbot")
st.caption("Powered by Pandas, Plotly, and Ollama (100% local)")


def extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()


def is_safe_pandas_code(code: str) -> bool:
    blocked = [
        "import ",
        "__",
        "open(",
        "exec(",
        "eval(",
        "compile(",
        "os.",
        "sys.",
        "subprocess",
        "shutil",
        "to_csv",
        "to_excel",
        "read_",
    ]
    lowered = code.lower()
    return not any(token in lowered for token in blocked)


def is_id_column(col_name: str) -> bool:
    normalized = re.sub(r"[\s\-]+", "_", col_name.strip().lower())
    return normalized == "id" or normalized.endswith("_id") or normalized.endswith("id")


# Sidebar controls
with st.sidebar:
    st.header("Settings")
    model_name = st.text_input("Ollama model name", value="llama3.2")
    preview_rows = st.slider("Preview rows", min_value=5, max_value=50, value=10, step=5)

uploaded_file = st.file_uploader("Upload a CSV file", type="csv")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip()
    except Exception as e:
        st.error(f"Could not read CSV file: {e}")
        st.stop()

    # Data preview
    st.subheader("Data Preview")
    st.dataframe(df.head(preview_rows), use_container_width=True)

    # Quick visualization: Top 10 Bar chart only
    numeric_cols = [
        col
        for col in df.select_dtypes(include="number").columns.tolist()
        if not is_id_column(col)
    ]
    category_cols = [
        col
        for col in df.select_dtypes(include=["object", "category"]).columns.tolist()
        if 1 < df[col].nunique(dropna=True) <= 50
    ]

    if numeric_cols and category_cols:
        st.subheader("Quick Visualization (Top 10 Bar Chart)")
        ctrl_col1, ctrl_col2 = st.columns(2)

        with ctrl_col1:
            selected_col = st.selectbox("Metric (numeric column):", numeric_cols)

        default_idx = (
            category_cols.index("Item Type") if "Item Type" in category_cols else 0
        )
        with ctrl_col2:
            group_col = st.selectbox("Group by:", category_cols, index=default_idx)

        agg_df = (
            df.groupby(group_col, dropna=False)[selected_col]
            .sum()
            .reset_index()
            .sort_values(by=selected_col, ascending=False)
            .head(10)
        )
        fig = px.bar(
            agg_df,
            x=group_col,
            y=selected_col,
            title=f"Top 10 {group_col} by Total {selected_col}",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Chat / Q&A section using LLM-generated Pandas code
    st.subheader("Ask a Question About Your Data")
    user_question = st.text_input(
        "Example: Give me the number of units sold by each region"
    )

    if st.button("Ask AI") and user_question.strip():
        schema_info = (
            f"Columns and dtypes: {df.dtypes.astype(str).to_dict()}\n"
            f"Sample rows:\n{df.head(3).to_string(index=False)}"
        )

        code_prompt = (
            "You are a Python data analyst. Write ONLY Pandas code using the existing "
            "DataFrame `df` to answer the user's question.\n"
            "Rules:\n"
            "- Do NOT import anything or read/write files.\n"
            "- Use exact column names from the schema.\n"
            "- Store the final answer in a variable named `result` (DataFrame, Series, scalar, or dict).\n"
            "- Return only code, no prose.\n\n"
            f"{schema_info}\n\n"
            f"Question: {user_question.strip()}"
        )

        with st.spinner(f"Generating Pandas query with {model_name}..."):
            try:
                response = ollama.chat(
                    model=model_name.strip(),
                    messages=[{"role": "user", "content": code_prompt}],
                )
                code = extract_python_code(response["message"]["content"])

                if not is_safe_pandas_code(code):
                    st.error("Blocked unsafe code suggestion.")
                    st.code(code, language="python")
                    st.stop()

                local_env = {"df": df.copy(), "pd": pd}
                exec(code, {"__builtins__": {}}, local_env)
                result = local_env.get("result")

                st.markdown("### Answer")
                if isinstance(result, (pd.DataFrame, pd.Series)):
                    st.dataframe(result, use_container_width=True)
                else:
                    st.write(result)

                with st.expander("View generated Pandas code"):
                    st.code(code, language="python")

            except Exception as e:
                st.error(f"Could not execute generated query: {e}")
                if "code" in locals():
                    st.code(code, language="python")