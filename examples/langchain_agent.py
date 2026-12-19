from langchain.agents import create_agent

from langchain_ollama import ChatOllama



# ========== Les outils : la docstring devient la description pour l'IA ==========

# ========== Le modèle et l'agent ==========
model = ChatOllama(model="qwen2.5:7b", temperature=0)

agent = create_agent(
    model=model,
    tools=[get_order_status, get_product_price, create_support_ticket],
    system_prompt=("You are a customer support agent. Use tools to get real data. "
                   "Never invent prices, order status or ticket numbers."),
)

# ========== Tests (les mêmes qu'avant) ==========
questions = [
    "How much is the Pro plan?",
    "My order 4521 is late. Please check it and open a support ticket.",
    "How much is the Ultra plan?",
    "Hello, how are you?",
]
for q in questions:
    result = agent.invoke({"messages": [{"role": "user", "content": q}]})
    print("Q:", q)
    for m in result["messages"]:
        if m.type == "tool":
            print(f"   [outil] {m.name} -> {m.content}")
    print("R:", result["messages"][-1].content, "\n")
print("Tickets créés :", TICKETS)