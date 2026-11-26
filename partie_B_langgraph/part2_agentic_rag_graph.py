"""
Partie B - 2 : Développer un chatbot Agentic RAG en utilisant LangGraph.
Compatible avec LangGraph Studio (variable `graph` exportée au niveau module)
et l'interface Streamlit (`app_streamlit.py`).
"""

import os
from typing import Annotated, Literal, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools.retriever import create_retriever_tool
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


# ---------------------------------------------------------------------------
# Base de connaissances vectorielle
# ---------------------------------------------------------------------------
DOCS = [
    Document(
        page_content=(
            "LangGraph permet de modéliser des workflows agentiques cycliques sous forme de graphes "
            "avec un état partagé (State), des noeuds (Nodes) et des transitions conditionnelles."
        ),
        metadata={"source": "doc_langgraph.md"},
    ),
    Document(
        page_content=(
            "LangGraph Studio est un environnement visuel permettant d'inspecter l'état du graphe, "
            "de rejouer des noeuds et de déboguer les appels d'outils via un fichier langgraph.json."
        ),
        metadata={"source": "doc_studio.md"},
    ),
    Document(
        page_content=(
            "Un Agentic RAG ajoute une étape d'évaluation (grading) des documents récupérés et "
            "peut réécrire la requête si le contexte n'est pas pertinent avant de générer la réponse."
        ),
        metadata={"source": "doc_agentic_rag.md"},
    ),
]


def _creer_retriever_tool():
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(DOCS, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    return create_retriever_tool(
        retriever,
        name="rechercher_base_connaissance",
        description="Recherche des informations sur LangGraph, LangGraph Studio et l'Agentic RAG.",
    )


class RagState(TypedDict):
    messages: Annotated[list, add_messages]
    rewrite_count: int


class GradeDocument(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="Les documents sont-ils pertinents pour la question ? 'yes' ou 'no'."
    )


def construire_agentic_rag_graph():
    """Construit le graphe Agentic RAG : agent -> retrieve -> grade -> (generate | rewrite)."""
    retriever_tool = _creer_retriever_tool()
    tools = [retriever_tool]
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def agent(state: RagState) -> dict:
        llm = ChatOpenAI(model=model_name, temperature=0).bind_tools(tools)
        sys_msg = SystemMessage(
            content=(
                "Tu es un assistant Agentic RAG. Utilise l'outil de recherche si la question "
                "porte sur LangGraph, LangGraph Studio ou l'Agentic RAG."
            )
        )
        reponse = llm.invoke([sys_msg] + state["messages"])
        return {"messages": [reponse]}

    def grade_documents(state: RagState) -> Literal["generate", "rewrite"]:
        if state.get("rewrite_count", 0) >= 1:
            return "generate"
        llm_grader = ChatOpenAI(model=model_name, temperature=0).with_structured_output(GradeDocument)
        question = state["messages"][0].content
        dernier_contexte = state["messages"][-1].content
        score = llm_grader.invoke(
            f"Question : {question}\nContexte récupéré : {dernier_contexte}\n"
            "Le contexte aide-t-il à répondre à la question ?"
        )
        return "generate" if score.binary_score == "yes" else "rewrite"

    def rewrite(state: RagState) -> dict:
        llm = ChatOpenAI(model=model_name, temperature=0)
        question = state["messages"][0].content
        nouvelle = llm.invoke(f"Reformule cette question pour améliorer la recherche vectorielle : {question}")
        return {
            "messages": [HumanMessage(content=nouvelle.content)],
            "rewrite_count": state.get("rewrite_count", 0) + 1,
        }

    def generate(state: RagState) -> dict:
        llm = ChatOpenAI(model=model_name, temperature=0)
        question = state["messages"][0].content
        contexte = state["messages"][-1].content
        reponse = llm.invoke(
            f"Réponds en français à la question en t'appuyant sur le contexte.\n"
            f"Contexte :\n{contexte}\n\nQuestion : {question}"
        )
        return {"messages": [reponse]}

    workflow = StateGraph(RagState)
    workflow.add_node("agent", agent)
    workflow.add_node("retrieve", ToolNode(tools))
    workflow.add_node("rewrite", rewrite)
    workflow.add_node("generate", generate)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "retrieve", END: END},
    )
    workflow.add_conditional_edges(
        "retrieve",
        grade_documents,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    workflow.add_edge("rewrite", "agent")
    workflow.add_edge("generate", END)

    return workflow.compile()


# Exporté pour LangGraph Studio (langgraph.json)
graph = construire_agentic_rag_graph()

if __name__ == "__main__":
    res = graph.invoke({
        "messages": [HumanMessage(content="À quoi sert LangGraph Studio ?")],
        "rewrite_count": 0,
    })
    print("Réponse :", res["messages"][-1].content)
