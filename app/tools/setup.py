"""Register local built-in tools."""
from app.tools.implementations import query_order, query_product, query_faq, create_ticket
from app.tools.policy import local_access_for
from app.tools.registry import tool_registry, _parameters_schema
from app.tools.spec import ToolSpec
from app.tools.implementations.submit_return_application import submit_return_application

def _spec(tool, description: str) -> ToolSpec:
    return ToolSpec(tool.name, description, _parameters_schema(tool), "builtin", None, local_access_for(tool.name) or "read", tool)

def setup_tools() -> None:
    # Refresh the complete builtin snapshot so retired tools cannot linger.
    tool_registry.unregister_source("builtin", None)
    for spec in (
        _spec(query_order, "Query order status and details by order ID."),
        _spec(query_product, "Query product price, stock, and details by product ID."),
        _spec(query_faq, "Search the knowledge base for policies, manuals, and FAQs."),
        _spec(create_ticket, "Create a customer service ticket after confirmation."),
        _spec(submit_return_application, "Save a return application after explicit frontend confirmation; never complete a refund."),
    ):
        tool_registry.register(spec, replace_source=True)
