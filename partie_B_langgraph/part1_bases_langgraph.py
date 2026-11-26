"""
Partie B - 1 : Mettre en oeuvre les concepts de base de LangGraph.
Concepts couverts : State, Nodes, Edges, Conditional Edges (tools_condition),
ToolNode et Checkpointer (MemorySaver).
"""

import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()


class AgentState(TypedDict):
    """État partagé du graphe contenant l'historique des messages."""
    messages: Annotated[list, add_messages]


@tool
def calculer_moyenne(notes: list[float]) -> str:
    """Calcule la moyenne d'une liste de notes."""
    if not notes:
        return "Aucune note fournie."
    return f"Moyenne : {sum(notes) / len(notes):.2f} / 20"


def construire_graphe_base():
    """Construit et compile un graphe LangGraph avec mémoire et outils."""
    tools = [calculer_moyenne]
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0).bind_tools(tools)

    def noeud_agent(state: AgentState) -> dict:
        reponse = llm.invoke(state["messages"])
        return {"messages": [reponse]}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", noeud_agent)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


if __name__ == "__main__":
    app = construire_graphe_base()
    config = {"configurable": {"thread_id": "session_base_1"}}

    print("--- Tour 1 ---")
    out1 = app.invoke({"messages": [HumanMessage(content="Calcule ma moyenne avec les notes 14, 16 et 18.")]}, config)
    print(out1["messages"][-1].content)

    print("\n--- Tour 2 (avec mémoire) ---")
    out2 = app.invoke({"messages": [HumanMessage(content="Quelle était ma meilleure note ?")]}, config)
    print(out2["messages"][-1].content)
