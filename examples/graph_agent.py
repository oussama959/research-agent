import re
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from tools import get_order_status, create_support_ticket

model = ChatOllama(model="qwen2.5:7b", temperature=0)

# ========== 1. Le STATE : le cahier partagé ==========
class State(TypedDict):
    message: str
    order_id: Optional[str]
    order_status: Optional[str]
    ticket: Optional[str]
    answer: Optional[str]

# ========== 2. Les NODES : les étapes ==========
def extract_order(state: State) -> dict:
    """Code simple, sans IA : on cherche un numéro de commande dans le message."""
    match = re.search(r"\b\d{3,}\b", state["message"])
    order_id = match.group() if match else None
    print(f"   [extract_order] numéro trouvé : {order_id}")
    return {"order_id": order_id}

def check_order(state: State) -> dict:
    """On appelle l'outil directement : la vérification est GARANTIE."""
    status = get_order_status.invoke({"order_id": state["order_id"]})
    print(f"   [check_order] statut : {status}")
    return {"order_status": status}

def create_ticket(state: State) -> dict:
    """Seul ce nœud peut créer un ticket, et seulement si le graphe y arrive."""
    result = create_support_ticket.invoke({
        "subject": f"Order {state['order_id']}: {state['order_status']}",
        "priority": "medium"})
    print(f"   [create_ticket] {result}")
    return {"ticket": result}

def respond(state: State) -> dict:
    """L'IA ne fait qu'une chose : rédiger la réponse à partir des faits."""
    facts = (f"Order ID: {state.get('order_id')}\n"
             f"Order status: {state.get('order_status')}\n"
             f"Ticket: {state.get('ticket')}")
    prompt = ("You are a customer support agent. Write a short, friendly reply using ONLY "
              "these facts. Rules:\n"
              "- If a ticket was created, ALWAYS give its exact ticket ID.\n"
              "- If a fact is None, do not mention it and do not invent it.\n"
              "- No greeting formulas like 'Best regards', no signature, no placeholders.\n"
              "- Maximum 3 sentences.\n\n"
              f"{facts}\n\nCustomer message: {state['message']}")
    answer = model.invoke(prompt).content
    print("   [respond] réponse rédigée")
    return {"answer": answer}

# ========== 3. Les CONDITIONS : les aiguillages ==========
def route_after_extract(state: State) -> str:
    return "check_order" if state["order_id"] else "respond"

def route_after_check(state: State) -> str:
    problem_words = ["late", "problem", "broken", "missing"]
    has_problem = any(w in state["message"].lower() for w in problem_words)
    if state["order_status"] == "order not found" or has_problem:
        return "create_ticket"
    return "respond"

# ========== 4. On construit le GRAPHE ==========
builder = StateGraph(State)
builder.add_node("extract_order", extract_order)
builder.add_node("check_order", check_order)
builder.add_node("create_ticket", create_ticket)
builder.add_node("respond", respond)

builder.add_edge(START, "extract_order")
builder.add_conditional_edges("extract_order", route_after_extract, ["check_order", "respond"])
builder.add_conditional_edges("check_order", route_after_check, ["create_ticket", "respond"])
builder.add_edge("create_ticket", "respond")
builder.add_edge("respond", END)

graph = builder.compile()

# ========== 5. Tests ==========
messages = [
    "My order 4521 is late!",
    "Where is my order 1234?",
    "Where is my order 9999?",
    "Hello, how are you?",
]
for msg in messages:
    print("Client :", msg)
    result = graph.invoke({"message": msg})
    print("Agent  :", result["answer"], "\n")

# Bonus : le dessin de ton graphe
print(graph.get_graph().draw_mermaid())