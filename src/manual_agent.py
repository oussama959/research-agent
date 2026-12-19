import json
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "llama3.2"

# --- 1. Un faux système de commandes (plus tard : une vraie base de données) ---
ORDERS = {"4521": "shipped, arriving tomorrow", "1234": "delivered on December 15"}

def get_order_status(order_id: str) -> str:
    return ORDERS.get(order_id, "order not found")

# --- 2. La description de l'outil, pour que l'IA sache qu'il existe ---
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "Get the delivery status of a customer order. Use this tool ONLY when the "
               "customer gives an order number. Do not use it for general questions.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "The order number, digits only"}},
            "required": ["order_id"],
        },
    },
}]
FUNCTIONS = {"get_order_status": get_order_status}

# --- 3. La boucle de l'agent ---
def run_agent(question):
    messages = [
        {"role": "system", "content": "You are a customer support agent. Use tools to get real data. "
                                      "Never invent order information."},
        {"role": "user", "content": question},
    ]
    for step in range(5):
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
            print(f"   [outil appelé] {name}({call.function.arguments})")
            print(f"   [résultat] {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "Sorry, I could not complete the request."

# --- 4. Test ---
for q in ["Where is my order 4521?", "What is the status of order 9999?", "What is the capital of France?"]:
    print("Q:", q)
    print("R:", run_agent(q), "\n")