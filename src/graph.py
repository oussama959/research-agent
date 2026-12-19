"""Multi-agent customer support workflow built with LangGraph.

supervisor ──> orders flow  : extract_order -> check_order -> [approve_ticket -> create_ticket] -> orders_respond
           ├─> billing_agent: LangChain agent with price and invoice tools
           └─> general      : short direct answer
"""
import re
import sqlite3
from typing import Annotated, Literal, Optional, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from tools import (create_support_ticket, get_last_invoice, get_order_status,
                   get_product_price, list_plans)

MODEL_NAME = "qwen2.5:7b"
DB_PATH = "memory.db"

model = ChatOllama(model=MODEL_NAME, temperature=0)

RULES = (" Use ONLY facts from tools or from the conversation. Never invent prices, dates, "
         "ticket numbers or promises. Maximum 3 sentences. No signature, no placeholders.")
PROBLEM_WORDS = ("late", "problem", "broken", "missing", "damaged", "wrong")
BILLING_WORDS = ("price", "cost", "how much", "plan", "invoice", "bill", "pay", "charge",
                 "refund", "subscription")
ORDER_WORDS = ("order", "deliver", "arrive", "shipping", "shipped", "package", "tracking")
HISTORY_WORDS = ("first", "earlier", "before", "previous", "last time", "did i", "what did i")
GENERAL_WORDS = ("bye", "thanks", "thank you", "hello", "hi", "hey", "good morning")


# ---------- Specialists ----------
billing_agent = create_agent(
    model,
    tools=[get_product_price, list_plans, get_last_invoice],
    system_prompt=("You are the BILLING specialist: plans, prices and invoices. ALWAYS call a "
                   "tool for every price or invoice question, even if it was discussed before. "
                   "If the customer does not say which plan, call list_plans. Never offer "
                   "documents or actions you do not have a tool for." + RULES),
)


class Route(BaseModel):
    destination: Literal["orders", "billing", "general"] = Field(
        description="orders = delivery or order status; billing = plans, prices, invoices, "
                    "payments; general = anything else")
    reason: str = Field(description="One short sentence explaining the choice")


router = model.with_structured_output(Route)


# ---------- State ----------
class State(TypedDict):
    messages: Annotated[list, add_messages]   # full conversation, kept between turns
    destination: Optional[str]
    order_id: Optional[str]
    order_status: Optional[str]
    approved: Optional[bool]
    ticket: Optional[str]


def last_user_text(state: State) -> str:
    for m in reversed(state["messages"]):
        if m.type == "human":
            return m.content
    return ""


# ---------- Nodes ----------
def rule_route(text: str) -> Optional[str]:
    """Clear cases are routed by code: instant, free and predictable."""
    t = text.lower()
    if any(w in t for w in HISTORY_WORDS) and "?" in t:
        return "general"  # a question about the conversation itself
    if re.search(r"\bc-\d+", t) or any(w in t for w in BILLING_WORDS):
        return "billing"
    if re.search(r"\b\d{3,}\b", t) or any(w in t for w in ORDER_WORDS):
        return "orders"
    words = re.findall(r"[a-z]+", t)
    joined = " " + " ".join(words) + " "
    if len(words) <= 4 and any(f" {w} " in joined for w in GENERAL_WORDS):
        return "general"
    return None  # ambiguous: let the LLM decide


def supervisor(state: State) -> dict:
    destination = rule_route(last_user_text(state))
    if destination:
        print(f"   [supervisor] -> {destination} (rule)")
    else:
        route = router.invoke(
            [("system", "You are a support supervisor. Classify ONLY the customer's LAST "
                        "message. Use earlier messages only to understand references like 'it'. "
                        "Rules: greetings, thanks, goodbyes and small talk -> general; delivery "
                        "or a specific order -> orders; plans, prices, invoices -> billing.")]
            + state["messages"][-4:])
        destination = route.destination
        print(f"   [supervisor] -> {destination} (LLM: {route.reason})")
    # Reset the per-turn fields so a new question never reuses an old ticket or decision.
    return {"destination": destination, "order_status": None, "approved": None, "ticket": None}


def extract_order(state: State) -> dict:
    """Plain code, no LLM: newest order number mentioned by the customer."""
    for m in reversed(state["messages"]):
        if m.type == "human":
            match = re.search(r"\b\d{3,}\b", m.content)
            if match:
                print(f"   [extract_order] order {match.group()}")
                return {"order_id": match.group()}
    print("   [extract_order] no order number")
    return {"order_id": None}


def check_order(state: State) -> dict:
    status = get_order_status.invoke({"order_id": state["order_id"]})
    print(f"   [check_order] {status}")
    return {"order_status": status}


def approve_ticket(state: State) -> dict:
    """Only asks for approval. Never put an action before interrupt(): the node re-runs on resume."""
    decision = interrupt({
        "action": "create_support_ticket",
        "subject": f"Order {state['order_id']}: {state['order_status']}",
    })
    approved = str(decision).strip().lower() in ("yes", "y", "oui", "o")
    print(f"   [approve_ticket] {'approved' if approved else 'refused'}")
    return {"approved": approved}


def create_ticket(state: State) -> dict:
    result = create_support_ticket.invoke({
        "subject": f"Order {state['order_id']}: {state['order_status']}",
        "priority": "medium"})
    print(f"   [create_ticket] {result}")
    return {"ticket": result}


def orders_respond(state: State) -> dict:
    facts = (f"Order ID: {state.get('order_id')}\n"
             f"Order status: {state.get('order_status')}\n"
             f"Ticket: {state.get('ticket')}")
    prompt = ("You are the ORDERS support agent. Reply to the customer using ONLY these facts.\n"
              "- If Order ID is None, ask the customer for their order number.\n"
              "- If a ticket was created, ALWAYS give its exact ticket ID.\n"
              "- If a fact is None, do not mention it.\n"
              "- Acknowledge the customer's concern first." + RULES +
              f"\n\nFacts:\n{facts}\n\nCustomer message: {last_user_text(state)}")
    return {"messages": [AIMessage(content=model.invoke(prompt).content)]}


def run_billing(messages: list) -> tuple[str, list]:
    result = billing_agent.invoke({"messages": messages})
    new_messages = result["messages"][len(messages):]
    return result["messages"][-1].content, [m for m in new_messages if m.type == "tool"]


def billing(state: State) -> dict:
    """Guard in code: an amount is never given without a tool call in this turn."""
    answer, tools_used = run_billing(state["messages"])
    if "$" in answer and not tools_used:
        print("   [billing_guard] amount given without a tool call -> retry")
        answer, tools_used = run_billing(state["messages"] + [HumanMessage(
            content="Check the exact price or invoice with your tools before answering.")])
        if "$" in answer and not tools_used:
            answer = ("I want to give you the exact amount: which plan (basic, pro or business) "
                      "or which customer ID is it about?")
    for m in tools_used:
        print(f"   [billing_agent] {m.name} -> {m.content}")
    return {"messages": [AIMessage(content=answer)]}


def general(state: State) -> dict:
    answer = model.invoke(
        [("system", "You are a friendly customer support agent. You can answer questions about "
                    "this conversation from its history. You have NO access to orders, invoices "
                    "or prices: never say you checked, found or could not find anything. If "
                    "needed, ask the customer for their order number or customer ID. Reply in "
                    "max 2 sentences, no signature.")]
        + state["messages"][-20:])
    return {"messages": [AIMessage(content=answer.content)]}


# ---------- Routing rules (business logic in code, not in the LLM) ----------
def route_after_extract(state: State) -> str:
    return "check_order" if state["order_id"] else "orders_respond"


def route_after_check(state: State) -> str:
    """A ticket is proposed only for something new in THIS message, never for an old order."""
    text = last_user_text(state).lower()
    order_in_message = state["order_id"] in text
    not_found = state["order_status"] == "order not found"
    problem = any(w in text for w in PROBLEM_WORDS)
    if (not_found and order_in_message) or problem:
        return "approve_ticket"
    return "orders_respond"


def route_after_approval(state: State) -> str:
    return "create_ticket" if state["approved"] else "orders_respond"


# ---------- Graph ----------
def build_graph(db_path: str = DB_PATH):
    builder = StateGraph(State)
    for name, fn in [("supervisor", supervisor), ("extract_order", extract_order),
                     ("check_order", check_order), ("approve_ticket", approve_ticket),
                     ("create_ticket", create_ticket), ("orders_respond", orders_respond),
                     ("billing", billing), ("general", general)]:
        builder.add_node(name, fn)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", lambda s: s["destination"],
                                  {"orders": "extract_order", "billing": "billing",
                                   "general": "general"})
    builder.add_conditional_edges("extract_order", route_after_extract,
                                  ["check_order", "orders_respond"])
    builder.add_conditional_edges("check_order", route_after_check,
                                  ["approve_ticket", "orders_respond"])
    builder.add_conditional_edges("approve_ticket", route_after_approval,
                                  ["create_ticket", "orders_respond"])
    builder.add_edge("create_ticket", "orders_respond")
    for name in ("orders_respond", "billing", "general"):
        builder.add_edge(name, END)

    checkpointer = SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))
    return builder.compile(checkpointer=checkpointer)