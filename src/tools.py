from langchain.tools import tool

# Fake business data for the demo. In a real project: a database or an API.
ORDERS = {"4521": "shipped, arriving tomorrow", "1234": "delivered on December 15"}
PRODUCTS = {"basic": "$9/month", "pro": "$29/month", "business": "$99/month"}
INVOICES = {
    "C-100": "Invoice INV-2026-118: $29, paid on December 1",
    "C-200": "Invoice INV-2026-131: $99, unpaid, due December 30",
}
TICKETS = []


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
def list_plans() -> str:
    """List all subscription plans with their monthly prices. Use when the customer asks which
    plans exist, or asks for a price without saying which plan."""
    return ", ".join(f"{name}: {price}" for name, price in PRODUCTS.items())


@tool
def create_support_ticket(subject: str, priority: str) -> str:
    """Create a support ticket so a human follows up. priority must be: low, medium or high."""
    if priority not in ("low", "medium", "high"):
        return "Invalid priority. Use low, medium or high."
    ticket_id = f"T-{len(TICKETS) + 1:03d}"
    TICKETS.append({"id": ticket_id, "subject": subject, "priority": priority})
    return f"Ticket {ticket_id} created with priority {priority}."


@tool
def get_last_invoice(customer_id: str) -> str:
    """Get the last invoice of a customer. Use ONLY when the customer gives a customer ID like C-100."""
    if not customer_id.upper().startswith("C-"):
        return "Invalid customer ID. Ask the customer for their customer ID (format C-123)."
    return INVOICES.get(customer_id.upper(), "No invoice found for this customer.")