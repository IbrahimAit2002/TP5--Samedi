"""
Partie A - 5 : Ajouter des middlewares à l'agent :
- dynamic_model
- dynamic_prompt
- tool_error_handling
- GardRails (GuardRails)
- Human In The Loop (HITL)
"""

import os
from functools import wraps
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Middleware : GardRails (validation entrée / sortie)
# ---------------------------------------------------------------------------
MOTS_INTERDITS = ["mot_de_passe", "secret_admin", "drop table", "rm -rf"]


def guardrail_input(texte: str) -> str:
    """Bloque les requêtes contenant des motifs dangereux ou interdits."""
    texte_min = texte.lower()
    for motif in MOTS_INTERDITS:
        if motif in texte_min:
            raise ValueError(f"[GardRails] Requête bloquée : motif sensible détecté ('{motif}').")
    return texte


def guardrail_output(reponse: str) -> str:
    """Filtre la sortie avant de la renvoyer à l'utilisateur."""
    for motif in MOTS_INTERDITS:
        if motif in reponse.lower():
            return "[GardRails] Réponse masquée pour des raisons de sécurité."
    return reponse


# ---------------------------------------------------------------------------
# 2. Middleware : dynamic_model
# ---------------------------------------------------------------------------
def dynamic_model(requete: str) -> ChatOpenAI:
    """Sélectionne dynamiquement le modèle selon la complexité de la requête."""
    mots_complexes = ["analyse", "architecture", "comparatif", "détaillé", "stratégie"]
    est_complexe = len(requete) > 120 or any(m in requete.lower() for m in mots_complexes)

    nom_modele = (
        os.getenv("OPENAI_ADVANCED_MODEL", "gpt-4o")
        if est_complexe
        else os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )
    print(f"[Middleware dynamic_model] Modèle sélectionné : {nom_modele}")
    return ChatOpenAI(model=nom_modele, temperature=0)


# ---------------------------------------------------------------------------
# 3. Middleware : dynamic_prompt
# ---------------------------------------------------------------------------
def dynamic_prompt(role_utilisateur: str) -> ChatPromptTemplate:
    """Adapte dynamiquement le prompt système selon le profil utilisateur."""
    instructions_par_role = {
        "debutant": "Explique simplement sans jargon technique et donne des exemples concrets.",
        "expert": "Sois concis, technique et va droit au but.",
        "admin": "Tu assistes un administrateur système. Privilégie la précision et la sécurité.",
    }
    instruction = instructions_par_role.get(role_utilisateur.lower(), instructions_par_role["debutant"])
    print(f"[Middleware dynamic_prompt] Profil appliqué : {role_utilisateur}")

    return ChatPromptTemplate.from_messages([
        ("system", f"Tu es un assistant IA. {instruction}"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])


# ---------------------------------------------------------------------------
# 4. Middleware : tool_error_handling + 5. Human In The Loop (HITL)
# ---------------------------------------------------------------------------
def with_tool_error_handling(func):
    """Décorateur interceptant les erreurs d'exécution d'un tool."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            print(f"[Middleware tool_error_handling] Erreur interceptée dans {func.__name__}: {exc}")
            return f"Erreur outil ({func.__name__}) : {exc}. Merci de réessayer avec d'autres paramètres."
    return wrapper


def human_in_the_loop(action_description: str, auto_approve: bool = False) -> bool:
    """Demande une validation humaine avant une action critique."""
    print(f"\n[Middleware Human In The Loop] Action sensible demandée : {action_description}")
    if auto_approve:
        print("[HITL] Auto-approuvé en mode démonstration.")
        return True
    choix = input("Autoriser cette action ? (o/n) : ").strip().lower()
    return choix in ("o", "oui", "y", "yes")


@tool
@with_tool_error_handling
def diviser_montant(a: float, b: float) -> str:
    """Divise a par b (démontre tool_error_handling sur division par zéro)."""
    if b == 0:
        raise ZeroDivisionError("Division par zéro impossible.")
    return f"Résultat : {a / b:.2f}"


@tool
@with_tool_error_handling
def supprimer_enregistrement(id_enregistrement: str) -> str:
    """Supprime un enregistrement critique après validation Human In The Loop."""
    if not human_in_the_loop(f"Suppression de l'enregistrement '{id_enregistrement}'"):
        return "Action annulée par l'opérateur humain."
    return f"Enregistrement '{id_enregistrement}' supprimé avec succès."


def executer_avec_middlewares(requete: str, role: str = "expert") -> str:
    """Pipeline complet combinant les 5 middlewares."""
    requete_valide = guardrail_input(requete)
    llm = dynamic_model(requete_valide)
    prompt = dynamic_prompt(role)
    tools = [diviser_montant, supprimer_enregistrement]

    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    brut = executor.invoke({"input": requete_valide})["output"]
    return guardrail_output(brut)


if __name__ == "__main__":
    print("=== Test 1 : Tool error handling ===")
    print(executer_avec_middlewares("Calcule 100 divisé par 0 avec l'outil de division.", role="expert"))

    print("\n=== Test 2 : GardRails ===")
    try:
        executer_avec_middlewares("Exécute drop table utilisateurs maintenant.")
    except ValueError as e:
        print(e)
