"""
Partie A - 2 : Ajouter une mémoire conversationnelle à l'agent LangChain.
Utilise InMemoryChatMessageHistory + RunnableWithMessageHistory par session_id.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()

# Stockage des historiques en mémoire par identifiant de session
_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Récupère ou crée l'historique de conversation pour une session donnée."""
    if session_id not in _store:
        _store[session_id] = InMemoryChatMessageHistory()
    return _store[session_id]


@tool
def calculer_tva(montant_ht: float, taux: float = 20.0) -> str:
    """Calcule le montant TTC à partir d'un montant HT et d'un taux de TVA (%)."""
    ttc = montant_ht * (1 + taux / 100)
    return f"Montant HT: {montant_ht:.2f} DH | TVA ({taux}%): {ttc - montant_ht:.2f} DH | TTC: {ttc:.2f} DH"


def creer_agent_avec_memoire() -> RunnableWithMessageHistory:
    """Construit un agent LangChain doté d'une mémoire persistante par session."""
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    tools = [calculer_tva]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant avec mémoire. Souviens-toi des échanges précédents."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    return RunnableWithMessageHistory(
        executor,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )


if __name__ == "__main__":
    agent_memoire = creer_agent_avec_memoire()
    config = {"configurable": {"session_id": "etudiant_tp5"}}

    r1 = agent_memoire.invoke({"input": "Bonjour, je m'appelle Ibrahim et j'ai un devis de 1500 DH HT."}, config=config)
    print("\nTour 1 :", r1["output"])

    r2 = agent_memoire.invoke({"input": "Quel est mon prénom et quel est le TTC de mon devis à 20% ?"}, config=config)
    print("\nTour 2 :", r2["output"])
