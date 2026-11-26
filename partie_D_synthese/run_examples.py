"""
Partie D : Script de test exécutant les deux exemples officiels du TP.
Prérequis : démarrer le serveur MCP dans un premier terminal :
    python partie_D_synthese/mcp_rag_server.py
"""

import asyncio
from orchestrator import construire_orchestrateur_sav


async def main():
    app = construire_orchestrateur_sav()

    # Exemple 1 — Assistance documentaire
    ex1 = {
        "demande": "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
        "image_ref": "img_px200_01",
    }
    print("=== Exemple 1 : Assistance documentaire ===")
    res1 = await app.ainvoke(ex1)
    print(f"Catégorie : {res1['categorie']} | Agent : {res1['agent_selectionne']}")
    print(f"Réponse   :\n{res1['reponse_finale']}\n")

    # Exemple 2 — Vérification de garantie
    ex2 = {
        "demande": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
        "image_ref": None,
    }
    print("=== Exemple 2 : Vérification de garantie ===")
    res2 = await app.ainvoke(ex2)
    print(f"Catégorie : {res2['categorie']} | Agent : {res2['agent_selectionne']}")
    print(f"Réponse   :\n{res2['reponse_finale']}\n")


if __name__ == "__main__":
    asyncio.run(main())
