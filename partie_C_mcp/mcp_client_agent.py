"""
Partie C : Agent LangGraph utilisant le serveur MCP via le protocole streamable-http.
Prérequis : démarrer d'abord `python partie_C_mcp/mcp_server.py`.
"""

import asyncio
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent

load_dotenv()


async def executer_agent_mcp():
    """Connecte un agent LangGraph au serveur MCP streamable-http et exécute une requête."""
    client = MultiServerMCPClient(
        {
            "serveur_tp5": {
                "transport": "streamable_http",
                "url": "http://127.0.0.1:8000/mcp",
            }
        }
    )

    tools = await client.get_tools()
    print(f"Outils MCP chargés : {[t.name for t in tools]}")

    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    agent = create_react_agent(llm, tools)

    reponse = await agent.ainvoke(
        {
            "messages": [
                (
                    "user",
                    "Quel est le statut de la commande CMD-101 ? "
                    "Et calcule aussi le prix final d'un article à 1200 DH avec 15% de remise.",
                )
            ]
        }
    )
    print("\nRéponse de l'agent MCP :", reponse["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(executer_agent_mcp())
