from langchain.tools import tool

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