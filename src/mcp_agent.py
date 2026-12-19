import sys
import asyncio
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient

async def main():
    # 1. On décrit comment lancer le serveur MCP
    client = MultiServerMCPClient({
        "support": {
            "command": sys.executable,           # le Python de ton projet
            "args": ["src/mcp_server.py"],       # le serveur à lancer
            "transport": "stdio",
        },
    })

    # 2. On récupère ses outils, sans les importer depuis notre code !
    tools = await client.get_tools()
    print("Outils reçus du serveur MCP :", [t.name for t in tools], "\n")

    # 3. On crée l'agent avec ces outils, exactement comme avant
    model = ChatOllama(model="qwen2.5:7b", temperature=0)
    agent = create_agent(
        model, tools=tools,
        system_prompt="You are a customer support agent. Use tools to get real data. "
                      "Never invent information. Maximum 3 sentences. No signature.")

    for q in ["Where is my order 4521?", "What was my last invoice? My customer ID is C-100."]:
        result = await agent.ainvoke({"messages": [{"role": "user", "content": q}]})
        print("Client :", q)
        for m in result["messages"]:
            if m.type == "tool":
                print(f"   [outil MCP] {m.name} -> {m.content}")
        print("Agent  :", result["messages"][-1].content, "\n")

asyncio.run(main())