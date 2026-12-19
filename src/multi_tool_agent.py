import json
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen2.5:7b"

# ========== Données de l'entreprise (fausses, pour l'exercice) ==========
ORDERS = {"4521": "shipped, arriving tomorrow", "1234": "delivered on December 15"}
PRODUCTS = {"basic": "$9/month", "pro": "$29/month", "business": "$99/month"}
TICKETS = []

# ========== Les outils ==========
def get_order_status(order_id: str) -> str:
    if not order_id.isdigit():
        return "Invalid order ID. Only use this tool with a numeric order number."
    return ORDERS.get(order_id, "order not found")

def get_product_price(plan: str) -> str:
    price = PRODUCTS.get(plan.lower().strip())
    if price is None:
        return f"Unknown plan '{plan}'. Available plans: {', '.join(PRODUCTS)}."
    return price

def create_support_ticket(subject: str, priority: str) -> str:
    if priority not in ("low", "medium", "high"):
        return "Invalid priority. Use low, medium or high."
    ticket_id = f"T-{len(TICKETS) + 1:03d}"
    TICKETS.append({"id": ticket_id, "subject": subject, "priority": priority})
    return f"Ticket {ticket_id} created with priority {priority}."

FUNCTIONS = {
    "get_order_status": get_order_status,
    "get_product_price": get_product_price,
    "create_support_ticket": create_support_ticket,
}

# ========== Les descriptions pour l'IA ==========
TOOLS = [
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Get the delivery status of an order. Use ONLY when the customer gives an order number.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string", "description": "Numeric order number"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "get_product_price",
        "description": "Get the monthly price of a subscription plan.",
        "parameters": {"type": "object",
                       "properties": {"plan": {"type": "string", "description": "Plan name: basic, pro or business"}},
                       "required": ["plan"]}}},
    {"type": "function", "function": {
        "name": "create_support_ticket",
        "description": "Create a support ticket so a human agent follows up. Use when the customer "
                       "reports a problem or asks for a ticket.",
        "parameters": {"type": "object",
                       "properties": {
                           "subject": {"type": "string", "description": "Short description of the problem"},
                           "priority": {"type": "string", "enum": ["low", "medium", "high"]}},
                       "required": ["subject", "priority"]}}},
]

SYSTEM = ("You are a customer support agent. Use tools to get real data. "
          "Never invent prices, order status or ticket numbers. "
          "If a tool returns an error, explain it to the customer or ask for the missing information.")

# ========== La boucle de l'agent (la même qu'avant) ==========
def run_agent(question):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    for step in range(6):
        reply = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=0)
        msg = reply.choices[0].message
        if not msg.tool_calls:
            return msg.content
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
                result = FUNCTIONS[name](**args)
            except Exception as e:
                result = f"Tool error: {e}. Check the arguments, or answer without this tool."
            print(f"   [tour {step + 1}] {name}({call.function.arguments}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "Sorry, I could not complete the request."

# ========== Tests ==========
questions = [
    "How much is the Pro plan?",
    "My order 4521 is late. Please check it and open a support ticket.",
    "How much is the Ultra plan?",
    "Hello, how are you?",
]
for q in questions:
    print("Q:", q)
    print("R:", run_agent(q), "\n")
print("Tickets créés :", TICKETS)