"""
Partie A - 4 : Utiliser des tools prédéfinis : DuckDuckGo, Tavily et PythonREPLTool.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_experimental.tools import PythonREPLTool

load_dotenv()


def construire_outils_predefinis() -> list:
    """Initialise DuckDuckGo, PythonREPLTool et Tavily (si TAVILY_API_KEY est définie)."""
    tools = [
        DuckDuckGoSearchRun(name="duckduckgo_search"),
        PythonREPLTool(),
    ]

    if os.getenv("TAVILY_API_KEY"):
        tools.append(TavilySearchResults(max_results=3))
    else:
        print("[Info] TAVILY_API_KEY absente : TavilySearchResults désactivé pour cette exécution.")

    return tools


def main():
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    tools = construire_outils_predefinis()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Tu es un assistant de recherche et de calcul. "
            "Utilise PythonREPLTool pour les calculs exacts et les moteurs de recherche pour l'actualité.",
        ),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    reponse = executor.invoke({
        "input": "Calcule avec Python la somme des carrés des 15 premiers entiers naturels (1 à 15)."
    })
    print("\nRéponse :", reponse["output"])


if __name__ == "__main__":
    main()
