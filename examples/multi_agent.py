from dotenv import load_dotenv
load_dotenv()
from typing import TypedDict, Literal, Optional
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from tools import get_order_status, create_support_ticket, get_product_price, get_last_invoice

model = ChatOllama(model="qwen2.5:7b", temperature=0)
RULES = " Never invent information. Maximum 3 sentences. No signature, no placeholders."

# ========== 1. Les SPÉCIALISTES : chacun ses outils et ses consignes ==========
orders_agent = create_agent(
    model, tools=[get_order_status, create_support_ticket],
    system_prompt="You are the ORDERS specialist. You handle delivery and order status." + RULES)

billing_agent = create_agent(
    model, tools=[get_product_price, get_last_invoice],
    system_prompt="You are the BILLING specialist. You handle prices, invoices and payments." + RULES)

# ========== 2. Le SUPERVISEUR : une sortie structurée qui choisit le spécialiste ==========
class Route(BaseModel):
    destination: Literal["orders", "billing", "general"] = Field(
        description="orders = delivery or order status; billing = prices, invoices, payments; "
                    "general = anything else")
    reason: str = Field(description="One short sentence explaining the choice")

router = model.with_structured_output(Route)

# ========== 3. Le STATE ==========
class State(TypedDict):
    message: str
    destination: Optional[str]
    answer: Optional[str]

# ========== 4. Les NODES ==========
def supervisor(state: State) -> dict:
    route = router.invoke([
        ("system", "You are a support supervisor. Choose which specialist must handle the message."),
        ("user", state["message"]),
    ])
    print(f"   [supervisor] -> {route.destination} ({route.reason})")
    return {"destination": route.destination}

def run_specialist(agent, name: str, state: State) -> dict:
    result = agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    for m in result["messages"]:
        if m.type == "tool":
            print(f"   [{name}] outil {m.name} -> {m.content}")
    return {"answer": result["messages"][-1].content}

def orders_node(state: State) -> dict:
    return run_specialist(orders_agent, "orders_agent", state)

def billing_node(state: State) -> dict:
    return run_specialist(billing_agent, "billing_agent", state)

def general_node(state: State) -> dict:
    answer = model.invoke(
        "You are a friendly customer support agent. Reply in max 2 sentences, no signature. "
        "If the request is not about customer support, politely say you can help with "
        f"orders and billing.\n\nCustomer: {state['message']}").content
    print("   [general] réponse directe")
    return {"answer": answer}

# ========== 5. Le GRAPHE ==========
builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("orders_agent", orders_node)
builder.add_node("billing_agent", billing_node)
builder.add_node("general", general_node)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", lambda s: s["destination"],
                              {"orders": "orders_agent", "billing": "billing_agent",
                               "general": "general"})
builder.add_edge("orders_agent", END)
builder.add_edge("billing_agent", END)
builder.add_edge("general", END)

graph = builder.compile()

# ========== 6. Tests ==========
messages = [
    "Where is my order 4521?",
    "How much is the Business plan?",
    "What was my last invoice? My customer ID is C-200.",
    "Can you tell me a joke?",
]
for msg in messages:
    print("Client :", msg)
    result = graph.invoke({"message": msg})
    print("Agent  :", result["answer"], "\n")