# LangGraph Customer Support Agent

A multi-agent customer support system built with **LangGraph** and **LangChain**. A supervisor routes each customer message to the right specialist, sensitive actions wait for human approval, conversations are remembered per customer, and every run is traced in **LangSmith**.

The goal is an agent a business can trust: it never invents a price or an order status, and it never takes an action without permission.

## Features

- **Supervisor + specialists**: an orders workflow, a billing agent and a general assistant, each with only the tools it needs.
- **Hybrid routing**: clear requests are routed by rules in code (instant, free, predictable); only ambiguous messages go to the LLM.
- **Human-in-the-loop**: before a support ticket is created, the graph pauses with LangGraph `interrupt()` and waits for a human decision.
- **Persistent memory**: one conversation thread per customer, stored in SQLite, so it survives restarts.
- **Guardrails in code**: an amount is never shown without a tool call in the same turn, and tickets are only proposed for something new in the current message.
- **Observability**: full traces in LangSmith (each node, tool call, latency and token count).
- **MCP server**: the business tools are also exposed through the Model Context Protocol, so they can be used by Claude Desktop, Cursor or any MCP client.

## Architecture

```mermaid
flowchart TD
    START([Customer message]) --> SUP[supervisor<br/>rules first, LLM if ambiguous]
    SUP -->|orders| EX[extract_order<br/>plain code]
    SUP -->|billing| BILL[billing_agent<br/>get_product_price · list_plans · get_last_invoice]
    SUP -->|general| GEN[general]
    EX -->|order number| CHECK[check_order]
    EX -->|no number| RESP[orders_respond]
    CHECK -->|problem or not found| APPROVE{{approve_ticket<br/>human approval}}
    CHECK -->|all good| RESP
    APPROVE -->|yes| TICKET[create_ticket]
    APPROVE -->|no| RESP
    TICKET --> RESP
    RESP --> END([Reply])
    BILL --> END
    GEN --> END
```

The orders workflow is a fixed graph: the order is **always** checked, and a ticket can only be created after approval. The LLM decides nothing there; it only writes the final reply from verified facts. The billing specialist is a LangChain agent (`create_agent`), because choosing between price and invoice tools is a good job for a model.

## Design decisions

| Problem found during testing | Fix |
|---|---|
| The billing agent answered "$49" for a $99 plan without calling a tool | Code guard: if a reply contains an amount and no tool was called this turn, the agent is re-run; if it still refuses, a safe question is returned |
| The LLM supervisor misrouted short or misspelled messages ("where my order 1234" → general), and the wrong node then invented answers | Hybrid routing: keyword and pattern rules for clear cases, the LLM only as a fallback |
| "ok bye" re-triggered a ticket approval for an order from the history | Tickets are only proposed when the order number is in the current message |
| A new question could reuse a ticket from a previous turn | The supervisor resets the per-turn fields at the start of every turn |
| "How much is the plan?" got a price for a plan the customer never named | New `list_plans` tool for unspecified plans |

The lesson behind most of these fixes: **prompts reduce errors, code guarantees behaviour.** Anything that costs money or misleads a customer is enforced in code.

## Results

Test conversation with a local model (Qwen 2.5 7B through Ollama):

| Customer message | Route | Behaviour |
|---|---|---|
| "where is my order 1233 is late" | orders (rule) | Order not found → approval asked → ticket T-001 created after "yes" |
| "how much is the pro plan" | billing (rule) | `get_product_price` → $29/month |
| "other plan?" | billing (rule) | `list_plans` → all three plans with prices |
| "where is order 5454" | orders (rule) | Approval refused → no ticket created |
| "ok bye" | general (rule) | Goodbye, no tool and no approval |

Model choice matters for agents: on the same multi-tool test set, Llama 3.2 3B scored 2/4 and Qwen 2.5 7B scored 4/4 with identical code.

On a laptop, the earlier version of the multi-agent graph showed a median latency of 9.2 s in LangSmith, because the 7B model runs partly on the CPU. A hosted small model would bring this down to a few seconds.

## Tech stack

Python · LangGraph · LangChain · Ollama (Qwen 2.5 7B) · SQLite checkpointer · LangSmith · MCP (FastMCP, langchain-mcp-adapters) · uv

## Getting started

Requirements: Linux or WSL2, Python 3.12+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/).

```bash
git clone https://github.com/oussama959/research-agent.git
cd research-agent
uv sync
ollama pull qwen2.5:7b
```

Optional, for LangSmith tracing, create a `.env` file:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-key
LANGSMITH_ENDPOINT=your-langsmith-endpoint
LANGSMITH_AGENT_ID=research-agent
LANGSMITH_AGENT_ENVIRONMENT=local
```

Start a chat in the terminal:

```bash
uv run src/app.py
```

Each customer name gets its own memory. Delete `memory.db` to reset all conversations.

## Project structure

```
src/
├── app.py          # terminal chat, handles human approvals
├── graph.py        # LangGraph workflow: supervisor, specialists, rules, guards
├── tools.py        # business tools (orders, plans, invoices, tickets)
└── mcp_server.py   # the same kind of tools exposed as an MCP server
examples/           # step-by-step learning scripts: manual agent loop, tool calling,
                    # memory, LangGraph, human-in-the-loop, multi-agent, MCP client
```

Run an example with: `PYTHONPATH=src uv run examples/multi_agent.py`

## Limitations and next steps

- Business data is fake (Python dictionaries); the next step is a real database or API.
- Rules only cover English keywords; other languages fall back to the LLM.
- Approvals happen in the terminal; in production they would be buttons in an admin interface or a Slack message.
- Next: answers from company documents (RAG), a web chat interface and a hosted model for lower latency.

## Author

**Oussama** · AI Agent & RAG Developer · Python, LangChain, LLM chatbots
GitHub: [oussama959](https://github.com/oussama959)
