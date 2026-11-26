"""
Partie C : Serveur MCP exposant deux outils via le protocole streamable-http.
Lancement : python partie_C_mcp/mcp_server.py
Endpoint MCP : http://127.0.0.1:8000/mcp
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("ServeurMCP_TP5", host="127.0.0.1", port=8000)


@mcp.tool()
def calculer_remise(prix_initial: float, pourcentage_remise: float) -> str:
    """Calcule le prix final après application d'une remise en pourcentage."""
    if pourcentage_remise < 0 or pourcentage_remise > 100:
        return "Erreur : le pourcentage de remise doit être compris entre 0 et 100."
    prix_final = prix_initial * (1 - pourcentage_remise / 100)
    return (
        f"Prix initial : {prix_initial:.2f} DH | "
        f"Remise : {pourcentage_remise:.1f}% | "
        f"Prix final : {prix_final:.2f} DH"
    )


@mcp.tool()
def statut_commande(numero_commande: str) -> str:
    """Consulte l'état d'avancement d'une commande client par son identifiant."""
    commandes = {
        "CMD-101": "Expédiée — Livraison prévue demain avant 18h.",
        "CMD-102": "En préparation dans l'entrepôt de Casablanca.",
        "CMD-103": "Livrée et signée par le client.",
    }
    return commandes.get(
        numero_commande.upper(),
        f"Aucune commande trouvée avec le numéro '{numero_commande}'.",
    )


if __name__ == "__main__":
    print("Démarrage du serveur MCP (streamable-http) sur http://127.0.0.1:8000/mcp")
    mcp.run(transport="streamable-http")
