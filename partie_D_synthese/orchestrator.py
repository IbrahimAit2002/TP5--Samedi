"""
Partie D : Orchestrateur LangGraph pour le Service Après-Vente (SAV).

Architecture :
- orchestrator : analyse la demande, sélectionne `documentation` ou `garantie`,
  et termine dès qu'une réponse finale est disponible.
- agent_documentaire : appelle l'outil distant `rag_multimodal` via un client MCP.
- agent_garantie : appelle l'outil local `consulter_garantie` (registre en lecture seule).
"""

import json
import os
import re
from pathlib import Path
from typing import Literal, Optional, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END

load_dotenv()

REGISTRE_PATH = Path(__file__).parent / "data" / "registre_garanties.json"
MCP_RAG_URL = os.getenv("MCP_RAG_URL", "http://127.0.0.1:8001/mcp")


# ---------------------------------------------------------------------------
# Outil local (lecture seule) pour l'agent garantie
# ---------------------------------------------------------------------------
@tool
def consulter_garantie(numero_serie: str) -> str:
    """Interroge le registre des garanties en lecture seule à partir d'un numéro de série."""
    with open(REGISTRE_PATH, "r", encoding="utf-8") as f:
        registre = json.load(f)

    cle = numero_serie.strip().upper()
    if cle not in registre:
        return f"Numéro de série '{numero_serie}' introuvable dans le registre des garanties."

    info = registre[cle]
    return (
        f"Numéro de série : {cle} | Modèle : {info['modele']} | "
        f"Statut : {info['statut']} | Date d'achat : {info['date_achat']} | "
        f"Fin de garantie : {info['date_fin_garantie']} | Couverture : {info['couverture']}"
    )


# ---------------------------------------------------------------------------
# État partagé de l'orchestrateur LangGraph
# ---------------------------------------------------------------------------
class SAVState(TypedDict):
    demande: str
    image_ref: Optional[str]
    categorie: Optional[Literal["documentation", "garantie"]]
    agent_selectionne: Optional[Literal["agent_documentaire", "agent_garantie"]]
    reponse_finale: Optional[str]


class ClassificationDemande(BaseModel):
    categorie: Literal["documentation", "garantie"] = Field(
        description=(
            "'documentation' pour un problème technique/dépannage/pictogramme, "
            "'garantie' pour une vérification de garantie avec numéro de série."
        )
    )


def _extraire_numero_serie(texte: str) -> str:
    match = re.search(r"\b[A-Z]{2,5}\d{2,4}-\d{3,6}\b", texte.upper())
    return match.group(0) if match else ""


# ---------------------------------------------------------------------------
# Nœuds du graphe LangGraph
# ---------------------------------------------------------------------------
async def noeud_orchestrateur(state: SAVState) -> dict:
    """Analyse la demande si aucune réponse finale n'existe encore ; sinon termine."""
    if state.get("reponse_finale"):
        return {}

    demande = state["demande"]
    if os.getenv("OPENAI_API_KEY"):
        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
        classifier = llm.with_structured_output(ClassificationDemande)
        res = await classifier.ainvoke(
            "Classe cette demande SAV dans une seule catégorie ('documentation' ou 'garantie') :\n"
            f"{demande}"
        )
        categorie = res.categorie
    else:
        mots_garantie = ("garantie", "numéro de série", "numero de serie", "px200-")
        categorie = "garantie" if any(m in demande.lower() for m in mots_garantie) else "documentation"

    agent = "agent_documentaire" if categorie == "documentation" else "agent_garantie"
    return {"categorie": categorie, "agent_selectionne": agent}


async def noeud_agent_documentaire(state: SAVState) -> dict:
    """Appelle l'outil distant `rag_multimodal` via le client MCP."""
    client = MultiServerMCPClient(
        {
            "sav_rag": {
                "transport": "streamable_http",
                "url": MCP_RAG_URL,
            }
        }
    )
    tools = await client.get_tools()
    rag_tool = next((t for t in tools if t.name == "rag_multimodal"), None)
    if rag_tool is None:
        return {"reponse_finale": "Erreur : outil distant 'rag_multimodal' introuvable sur le serveur MCP."}

    resultat = await rag_tool.ainvoke(
        {
            "question": state["demande"],
            "image_ref": state.get("image_ref") or "",
        }
    )
    return {"reponse_finale": str(resultat)}


async def noeud_agent_garantie(state: SAVState) -> dict:
    """Interroge le registre local via `consulter_garantie` et formule la réponse."""
    numero_serie = _extraire_numero_serie(state["demande"])
    if not numero_serie:
        return {"reponse_finale": "Veuillez fournir un numéro de série valide (ex: PX200-0042) pour vérifier la garantie."}

    donnees_registre = consulter_garantie.invoke({"numero_serie": numero_serie})

    if os.getenv("OPENAI_API_KEY"):
        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
        reponse = await llm.ainvoke(
            "Tu es l'agent garantie du SAV. Réponds poliment au client à partir de ces données exactes :\n"
            f"Question : {state['demande']}\nDonnées registre : {donnees_registre}"
        )
        return {"reponse_finale": reponse.content}

    return {"reponse_finale": donnees_registre}


def routage_orchestrateur(state: SAVState) -> Literal["agent_documentaire", "agent_garantie", "__end__"]:
    """Route vers l'agent spécialisé ou termine dès qu'une réponse finale est disponible."""
    if state.get("reponse_finale"):
        return END
    if state.get("agent_selectionne") == "agent_documentaire":
        return "agent_documentaire"
    return "agent_garantie"


def construire_orchestrateur_sav():
    """Construit et compile le graphe orchestrateur SAV."""
    workflow = StateGraph(SAVState)
    workflow.add_node("orchestrator", noeud_orchestrateur)
    workflow.add_node("agent_documentaire", noeud_agent_documentaire)
    workflow.add_node("agent_garantie", noeud_agent_garantie)

    workflow.add_edge(START, "orchestrator")
    workflow.add_conditional_edges(
        "orchestrator",
        routage_orchestrateur,
        {
            "agent_documentaire": "agent_documentaire",
            "agent_garantie": "agent_garantie",
            END: END,
        },
    )
    # Chaque agent spécialisé rend la main à l'orchestrateur après traitement
    workflow.add_edge("agent_documentaire", "orchestrator")
    workflow.add_edge("agent_garantie", "orchestrator")

    return workflow.compile()
