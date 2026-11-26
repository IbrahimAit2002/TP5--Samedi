"""
Partie A - 3 : Ajouter des tools personnalisés à l'agent LangChain (avec schémas Pydantic).
"""

import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


class ConversionInput(BaseModel):
    montant: float = Field(..., description="Montant à convertir")
    devise_source: str = Field(..., description="Devise source (ex: EUR, USD, MAD)")
    devise_cible: str = Field(..., description="Devise cible (ex: EUR, USD, MAD)")


@tool(args_schema=ConversionInput)
def convertir_devise(montant: float, devise_source: str, devise_cible: str) -> str:
    """Convertit un montant entre EUR, USD et MAD selon des taux indicatifs."""
    taux_vers_mad = {"MAD": 1.0, "EUR": 10.85, "USD": 10.05}
    src = devise_source.upper()
    dst = devise_cible.upper()
    if src not in taux_vers_mad or dst not in taux_vers_mad:
        return f"Devise non supportée ({src} -> {dst})."
    en_mad = montant * taux_vers_mad[src]
    resultat = en_mad / taux_vers_mad[dst]
    return f"{montant:.2f} {src} = {resultat:.2f} {dst}"


@tool
def verifier_stock(produit: str) -> str:
    """Vérifie la disponibilité d'un produit dans l'entrepôt local."""
    catalogue = {
        "imprimante px-200": "En stock (14 unités)",
        "routeur ax-50": "Rupture de stock",
        "ecran 27p": "En stock (5 unités)",
    }
    return catalogue.get(produit.lower(), f"Produit '{produit}' introuvable dans le catalogue.")


def main():
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    tools = [convertir_devise, verifier_stock]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant commercial. Utilise tes outils pour répondre avec précision."),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    reponse = executor.invoke({
        "input": "Vérifie si l'imprimante PX-200 est en stock, et convertis 250 EUR en MAD."
    })
    print("\nRéponse :", reponse["output"])


if __name__ == "__main__":
    main()
