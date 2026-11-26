"""
Partie D : Serveur MCP exposant l'outil distant `rag_multimodal`.
Derrière cet outil, un agent RAG recherche des passages et des figures dans
les manuels techniques pour produire une réponse sourcée.

Lancement : python partie_D_synthese/mcp_rag_server.py
Endpoint  : http://127.0.0.1:8001/mcp
"""

import json
import os
from pathlib import Path
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from langchain_openai import ChatOpenAI

load_dotenv()

DATA_PATH = Path(__file__).parent / "data" / "manuels_px200.json"
mcp = FastMCP("ServeurRAGMultimodal_SAV", host="127.0.0.1", port=8001)


def _charger_base_manuels() -> dict:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _rechercher_passages_et_figures(question: str, image_ref: str = "") -> tuple[list[dict], list[dict]]:
    """Recherche les passages textuels et figures pertinents dans les manuels."""
    base = _charger_base_manuels()
    mots_cles = set(question.lower().replace("?", "").replace(".", "").split())

    passages_trouves = []
    for p in base.get("passages", []):
        texte = (p["contenu"] + " " + p["modele"]).lower()
        if any(m in texte for m in mots_cles if len(m) > 3):
            passages_trouves.append(p)

    figures_trouvees = []
    for fig in base.get("figures", []):
        if image_ref and fig["ref_image"].lower() == image_ref.lower():
            figures_trouvees.append(fig)
        elif any(m in (fig["description_visuelle"] + " " + fig["modele"]).lower() for m in mots_cles if len(m) > 3):
            figures_trouvees.append(fig)

    return passages_trouves or base.get("passages", [])[:1], figures_trouvees


@mcp.tool()
def rag_multimodal(question: str, image_ref: str = "") -> str:
    """
    Agent RAG multimodal distant : recherche des passages et des figures dans les
    manuels techniques et produit une réponse sourcée pour le dépannage SAV.
    """
    passages, figures = _rechercher_passages_et_figures(question, image_ref)

    contexte_passages = "\n".join(
        f"- [{p['source']}] {p['contenu']}" for p in passages
    )
    contexte_figures = "\n".join(
        f"- [{fig['source']} | ref={fig['ref_image']}] {fig['description_visuelle']} "
        f"-> Diagnostic : {fig['diagnostic_associe']}"
        for fig in figures
    ) or "Aucune figure associée."

    # Si une clé OpenAI est configurée, on synthétise via LLM ; sinon réponse structurée déterministe
    if os.getenv("OPENAI_API_KEY"):
        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
        prompt = (
            "Tu es un agent RAG spécialisé dans le dépannage matériel. "
            "Réponds de façon claire en citant explicitement les sources (manuel, page, figure).\n\n"
            f"Question client : {question}\n"
            f"Référence photo jointe : {image_ref or 'Aucune'}\n\n"
            f"Passages extraits :\n{contexte_passages}\n\n"
            f"Figures extraites :\n{contexte_figures}"
        )
        return llm.invoke(prompt).content

    return (
        f"Diagnostic basé sur la documentation ({image_ref or 'sans image'}) :\n"
        f"Passages :\n{contexte_passages}\n"
        f"Figures :\n{contexte_figures}"
    )


if __name__ == "__main__":
    print("Démarrage du serveur MCP RAG Multimodal sur http://127.0.0.1:8001/mcp")
    mcp.run(transport="streamable-http")
