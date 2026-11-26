"""
Partie B - 2 : Interface Web Streamlit pour le chatbot Agentic RAG LangGraph.
Lancement : streamlit run partie_B_langgraph/app_streamlit.py
"""

import streamlit as st
from langchain_core.messages import HumanMessage
from part2_agentic_rag_graph import graph

st.set_page_config(page_title="Chatbot Agentic RAG - LangGraph", page_icon="🤖")
st.title("🤖 Chatbot Agentic RAG (LangGraph)")
st.caption("TP5 — Partie B : Agentic RAG avec évaluation et réécriture de requête")

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

if prompt := st.chat_input("Posez votre question sur LangGraph ou l'Agentic RAG..."):
    st.session_state.history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche et raisonnement en cours..."):
            result = graph.invoke({
                "messages": [HumanMessage(content=prompt)],
                "rewrite_count": 0,
            })
            answer = result["messages"][-1].content
            st.markdown(answer)

    st.session_state.history.append(("assistant", answer))
