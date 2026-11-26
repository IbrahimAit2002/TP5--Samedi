"""
Partie A - 1 : Créer un simple agent en utilisant LangChain.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


@tool
def obtenir_heure_locale(ville: str) -> str:
    """Retourne une information horaire simulée pour une ville donnée."""
    horaires = {
        "casablanca": "14:30 (UTC+1)",
        "paris": "14:30 (UTC+1)",
        "new york": "08:30 (UTC-5)",
        "tokyo": "22:30 (UTC+9)",
    }
    return horaires.get(ville.lower(), f"Heure non disponible pour {ville}, utilisez UTC.")


def creer_agent_simple() -> AgentExecutor:
    """Construit et retourne un agent LangChain simple avec un outil de base."""
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )
    tools = [obtenir_heure_locale]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant IA utile, concis et précis. Réponds en français."),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


if __name__ == "__main__":
    executor = creer_agent_simple()
    reponse = executor.invoke({"input": "Quelle heure est-il à Casablanca ?"})
    print("\nRéponse finale :", reponse["output"])
