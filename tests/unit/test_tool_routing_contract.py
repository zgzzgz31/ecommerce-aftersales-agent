"""Model-visible routing boundaries between product lookup and knowledge RAG."""

from app.prompts.chat_prompt import get_system_message
from app.tools.implementations import query_faq, query_product


def test_model_specific_facts_are_routed_to_knowledge_search():
    product_description = query_product.description
    faq_description = query_faq.description
    system_message = get_system_message()

    assert "PROD" in product_description
    assert "价格" in product_description and "库存" in product_description
    assert "型号规格" in faq_description
    assert "功率" in faq_description and "接口" in faq_description
    assert "型号规格" in system_message
    assert "query_faq" in system_message
    assert "query_product" in system_message
