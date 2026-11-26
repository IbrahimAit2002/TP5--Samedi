"""
Partie A - 6 : Créer un chatbot basé sur un RAG Agentique avec LangChain.
L'agent décide de manière autonome s'il doit interroger le Retriever ou répondre directement.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools.retriever import create_retriever_tool
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()

DOCUMENTS_CONNAISSANCE = [
    Document(
        page_content=(
            "Procédure de réinitialisation de la passerelle IoT GW-100 : "
            "Maintenir le bouton RESET enfoncé pendant 8 secondes jusqu'à ce que la LED "
            "bleue clignote rapidement. L'adresse IP par défaut redevient 192.168.1.254."
        ),
        metadata={"source": "manuel_gw100.pdf", "page": 4},
    ),
    Document(
        page_content=(
            "Codes d'erreur courants du capteur TempSense Pro : "
            "E01 signifie sonde débranchée ; E02 indique une surchauffe (> 85°C) ; "
            "E03 signale une batterie faible (< 10%)."
        ),
        metadata={"source": "guide_tempsense.pdf", "page": 11},
    ),
    Document(
        page_content=(
            "Politique de maintenance préventive : Les batteries des capteurs sans fil "
            "doivent être inspectées tous les 6 mois et remplacées tous les 24 mois."
        ),
        metadata={"source": "politique_maintenance.pdf", "page": 2},
    ),
]


def construire_chatbot_rag_agentique() -> RunnableWithMessageHistory:
    """Construit le VectorStore FAISS, le retriever tool et l'agent conversationnel."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(DOCUMENTS_CONNAISSANCE)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    retriever_tool = create_retriever_tool(
        retriever,
        name="rechercher_documentation_technique",
        description=(
            "Recherche des informations dans les manuels techniques (GW-100, TempSense Pro, "
            "politique de maintenance). À utiliser pour toute question technique."
        ),
    )

    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    tools = [retriever_tool]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Tu es un assistant technique RAG Agentique. "
            "Si la question porte sur nos équipements, appelle l'outil de recherche documentaire "
            "et cite tes sources. Sinon, réponds directement.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    histories: dict[str, InMemoryChatMessageHistory] = {}

    def get_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in histories:
            histories[session_id] = InMemoryChatMessageHistory()
        return histories[session_id]

    return RunnableWithMessageHistory(
        executor,
        get_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )


if __name__ == "__main__":
    chatbot = construire_chatbot_rag_agentique()
    config = {"configurable": {"session_id": "demo_rag"}}

    print("Chatbot RAG Agentique prêt (tapez 'quit' pour quitter).")
    questions_demo = [
        "Que signifie le code erreur E02 sur le capteur TempSense Pro ?",
        "Comment réinitialiser la passerelle GW-100 ?",
    ]
    for q in questions_demo:
        print(f"\nUtilisateur : {q}")
        res = chatbot.invoke({"input": q}, config=config)
        print(f"Assistant   : {res['output']}")
