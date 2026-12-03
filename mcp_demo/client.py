import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.messages import ToolMessage


async def main():

    # Connexion au serveur MCP
    client = MultiServerMCPClient({
        "math-server": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:8000/mcp"
        }
    })

    # RÃ©cupÃ©ration des outils
    tools = await client.get_tools()

    print("Outils MCP disponibles :")

    for tool in tools:
        print("-", tool.name)

    # ModÃ¨le Ollama
    llm = ChatOllama(
        model="qwen3:4b",
        temperature=0,
        reasoning=False,
        num_predict=300
    )

    # CrÃ©ation de l'agent
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "Tu es un assistant mathÃ©matique. "
            "Utilise obligatoirement les outils MCP "
            "pour effectuer les calculs. "
            "RÃ©ponds briÃ¨vement en franÃ§ais."
        )
    )

    # Question utilisateur
    question = "Calcule 15 multipliÃ© par 8."

    print("\nQuestion :", question)

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ]
        },
        config={"recursion_limit": 15}
    )

    # Afficher les appels d'outils
    for message in result["messages"]:

        if getattr(message, "tool_calls", None):
            print("\nAppel outil :", message.tool_calls)

        if isinstance(message, ToolMessage):
            print("RÃ©sultat MCP :", message.content)

    # RÃ©ponse finale
    print("\nRÃ©ponse finale :")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
