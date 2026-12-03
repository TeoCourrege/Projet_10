"""Interface Streamlit de l'assistant SportSee.

Lancement : streamlit run app/MistralChat.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.observability import setup_observability  # noqa: E402
from rag.service import ask  # noqa: E402

setup_observability("sportsee-ui")

st.set_page_config(page_title="SportSee — NBA Analyst AI", page_icon="🏀")
st.title("🏀 SportSee — NBA Analyst AI")

with st.sidebar:
    system = st.radio(
        "Système", ["agent", "baseline"],
        format_func=lambda s: "Agent (RAG + SQL)" if s == "agent" else "Prototype (baseline)",
    )
    k = st.slider("Passages récupérés", 1, 10, 5)
    show_details = st.toggle("Afficher les détails (tools, SQL, contextes)", value=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Posez une question sur la saison NBA 2024-25…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Analyse en cours…"):
            response = ask(question, system=system, k=k)
        if response.error:
            st.error(f"Erreur : {response.error}")
            content = "Désolé, une erreur technique m'empêche de répondre."
        else:
            content = response.answer
            st.markdown(content)
            if not response.answerable:
                st.info("Les données disponibles ne permettent pas de répondre complètement à cette question.")
            if show_details:
                with st.expander(f"Détails — {response.latency_ms:.0f} ms"):
                    st.write("**Tools appelés :**", ", ".join(response.tools_used) or "aucun")
                    st.write("**Sources :**", ", ".join(response.sources) or "aucune")
                    for sql in response.sql_queries:
                        st.code(sql, language="sql")
                    for i, ctx in enumerate(response.contexts, 1):
                        st.caption(f"Contexte {i}")
                        st.text(ctx[:1500])
    st.session_state.messages.append({"role": "assistant", "content": content})
