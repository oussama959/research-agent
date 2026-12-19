"""Interactive terminal chat with the support agent.

Run from the project root:  uv run src/app.py
"""
from dotenv import load_dotenv

load_dotenv()  # LangSmith settings from .env

from langgraph.types import Command  # noqa: E402

from graph import build_graph  # noqa: E402

graph = build_graph()


def ask(thread_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [{"role": "user", "content": text}]}, config)
    while "__interrupt__" in result:  # the graph is paused, waiting for a human
        request = result["__interrupt__"][0].value
        print(f"\n   ⏸  Approval needed: {request['action']}")
        print(f"      {request['subject']}")
        decision = input("      Approve? (yes/no) > ")
        result = graph.invoke(Command(resume=decision), config)
    return result["messages"][-1].content


def main() -> None:
    customer = input("Customer name (one memory per customer): ").strip() or "demo"
    print("Type 'quit' to exit.\n")
    while True:
        text = input("You: ").strip()
        if text.lower() in ("quit", "exit"):
            break
        if text:
            print("Agent:", ask(customer, text), "\n")


if __name__ == "__main__":
    main()