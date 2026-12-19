import re
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver      # NOUVEAU
from langgraph.types import interrupt, Command              # NOUVEAU
from langchain_ollama import ChatOllama
from tools import get_order_status, create_support_ticket

model = ChatOllama(model="qwen2.5:7b", temperature=0)

class State(TypedDict):
    message: str
    order_id: Optional[str]
    order_status: Optional[str]
    approved: Optional[bool]                                # NOUVEAU
    ticket: Optional[str]
    answer: Optional[str]

def extract_order(state: State) -> dict:
    match = re.search(r"\b\d{3,}\b", state["message"])
    order_id = match.group() if match else None
    print(f"   [extract_order] numéro trouvé : {order_id}")
    return {"order_id": order_id}

def check_order(state: State) -> dict:
    status = get_order_status.invoke({"order_id": state["order_id"]})
    print(f"   [check_order] statut : {status}")
    return {"order_status": status}

# NOUVEAU : ce nœud ne fait QUE demander l'autorisation
def approve_ticket(state: State) -> dict:
    subject = f"Order {state['order_id']}: {state['order_status']}"
    decision = interrupt({
        "action": "create_support_ticket",
        "subject": subject,
        "question": "Create this ticket? (yes/no)",
    })
    approved = str(decision).strip().lower() in ("yes", "y", "oui", "o")
    print(f"   [approve_ticket] décision humaine : {decision} -> "
          f"{'APPROUVÉ' if approved else 'REFUSÉ'}")
    return {"approved": approved}

def create_ticket(state: State) -> dict:
    result = create_support_ticket.invoke({
        "subject": f"Order {state['order_id']}: {state['order_status']}",
        "priority": "medium"})
    print(f"   [create_ticket] {result}")
    return {"ticket": result}

def respond(state: State) -> dict:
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

def route_after_extract(state: State) -> str:
    return "check_order" if state["order_id"] else "respond"

def route_after_check(state: State) -> str:
    problem_words = ["late", "problem", "broken", "missing"]
    has_problem = any(w in state["message"].lower() for w in problem_words)
    if state["order_status"] == "order not found" or has_problem:
        return "approve_ticket"                             # NOUVEAU : on demande d'abord
    return "respond"

# NOUVEAU : après la décision humaine
def route_after_approval(state: State) -> str:
    return "create_ticket" if state["approved"] else "respond"

builder = StateGraph(State)
builder.add_node("extract_order", extract_order)
builder.add_node("check_order", check_order)
builder.add_node("approve_ticket", approve_ticket)           # NOUVEAU
builder.add_node("create_ticket", create_ticket)
builder.add_node("respond", respond)

builder.add_edge(START, "extract_order")
builder.add_conditional_edges("extract_order", route_after_extract, ["check_order", "respond"])
builder.add_conditional_edges("check_order", route_after_check, ["approve_ticket", "respond"])
builder.add_conditional_edges("approve_ticket", route_after_approval,       # NOUVEAU
                              ["create_ticket", "respond"])
builder.add_edge("create_ticket", "respond")
builder.add_edge("respond", END)

graph = builder.compile(checkpointer=InMemorySaver())        # NOUVEAU : mémoire obligatoire

# NOUVEAU : on gère les pauses
def handle(thread_id, message):
    config = {"configurable": {"thread_id": thread_id}}
    print("Client :", message)
    result = graph.invoke({"message": message}, config)
    while "__interrupt__" in result:                        # le graphe est en pause ?
        request = result["__interrupt__"][0].value
        print(f"\n   ⏸  APPROBATION REQUISE : {request['action']}")
        print(f"      Sujet : {request['subject']}")
        answer = input(f"      {request['question']} > ")
        result = graph.invoke(Command(resume=answer), config)  # on reprend avec la réponse
    print("Agent  :", result["answer"], "\n")

handle("conv-1", "Where is my order 9999?")
handle("conv-2", "My order 4521 is late!")
handle("conv-3", "Where is my order 1234?")