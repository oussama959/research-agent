from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama

# ========== Données (les mêmes qu'avant) ==========
ORDERS = {"4521": "shipped, arriving tomorrow", "1234": "delivered on December 15"}
PRODUCTS = {"basic": "$9/month", "pro": "$29/month", "business": "$99/month"}
TICKETS = []

# ========== Les outils : la docstring devient la description pour l'IA ==========
@tool
def get_order_status(order_id: str) -> str:
    """Get the delivery status of an order. Use ONLY when the customer gives a numeric order number."""
    if not order_id.isdigit():
        return "Invalid order ID. Only use this tool with a numeric order number."
    return ORDERS.get(order_id, "order not found")

@tool
def get_product_price(plan: str) -> str:
    """Get the monthly price of a subscription plan (basic, pro or business)."""
    price = PRODUCTS.get(plan.lower().strip())
    if price is None:
        return f"Unknown plan '{plan}'. Available plans: {', '.join(PRODUCTS)}."
    return price

@tool
def create_support_ticket(subject: str, priority: str) -> str:
    """Create a support ticket so a human follows up. Use when the customer reports a problem.
    priority must be: low, medium or high."""
    if priority not in ("low", "medium", "high"):
        return "Invalid priority. Use low, medium or high."
    ticket_id = f"T-{len(TICKETS) + 1:03d}"
    TICKETS.append({"id": ticket_id, "subject": subject, "priority": priority})
    return f"Ticket {ticket_id} created with priority {priority}."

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