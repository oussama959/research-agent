from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from tools import get_order_status, get_product_price, create_support_ticket

model = ChatOllama(model="qwen2.5:7b", temperature=0)

agent = create_agent(
    model=model,
    tools=[get_order_status, get_product_price, create_support_ticket],
    system_prompt=("You are a customer support agent. Use tools to get real data. "
                   "Never invent prices, order status or ticket numbers."),
    checkpointer=InMemorySaver(),   # ← la mémoire
)

def chat(thread_id, text):
    config = {"configurable": {"thread_id": thread_id}}   # ← quelle conversation ?
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"[{thread_id}] Client : {text}")
    print(f"[{thread_id}] Agent  : {result['messages'][-1].content}")
    print(f"   (messages en mémoire : {len(result['messages'])})\n")

# Conversation du client A
chat("client-A", "Hi, my name is Sara. My order number is 4521.")
chat("client-A", "When will it arrive?")
chat("client-A", "Thanks! What was my name again?")

# Un autre client, qui ne doit PAS voir la conversation de Sara
chat("client-B", "When will my order arrive?")