import sys
import sqlite3
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from tools import get_order_status, get_product_price, create_support_ticket

# La mémoire est enregistrée dans le fichier memory.db
conn = sqlite3.connect("memory.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

model = ChatOllama(model="qwen2.5:7b", temperature=0)
agent = create_agent(
    model=model,
    tools=[get_order_status, get_product_price, create_support_ticket],
    system_prompt=("You are a customer support agent. Use tools to get real data. "
                   "Never invent prices, order status or ticket numbers."),
    checkpointer=checkpointer,   # ← la seule ligne qui change
)

def chat(thread_id, text):
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"[{thread_id}] Client : {text}")
    print(f"[{thread_id}] Agent  : {result['messages'][-1].content}")
    print(f"   (messages en mémoire : {len(result['messages'])})\n")

# On choisit la "session" dans la commande : 1 ou 2
session = sys.argv[1] if len(sys.argv) > 1 else "1"

if session == "1":
    chat("client-A", "Hi, my name is Sara. My order number is 4521.")
else:
    chat("client-A", "Hi again! Do you remember my name and my order number?")