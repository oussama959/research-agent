from mcp.server.fastmcp import FastMCP

mcp = FastMCP("support-tools")

ORDERS = {"4521": "shipped, arriving tomorrow", "1234": "delivered on December 15"}
INVOICES = {
    "C-100": "Invoice INV-2026-118: $29, paid on December 1",
    "C-200": "Invoice INV-2026-131: $99, unpaid, due December 30",
}

@mcp.tool()
def get_order_status(order_id: str) -> str:
    """Get the delivery status of an order. Use ONLY when the customer gives a numeric order number."""
    if not order_id.isdigit():
        return "Invalid order ID. Only use this tool with a numeric order number."
    return ORDERS.get(order_id, "order not found")

@mcp.tool()
def get_last_invoice(customer_id: str) -> str:
    """Get the last invoice of a customer. Use ONLY when the customer gives a customer ID like C-100."""
    if not customer_id.upper().startswith("C-"):
        return "Invalid customer ID. Ask the customer for their customer ID (format C-123)."
    return INVOICES.get(customer_id.upper(), "No invoice found for this customer.")

if __name__ == "__main__":
    mcp.run(transport="stdio")   # pas de print() dans ce fichier !