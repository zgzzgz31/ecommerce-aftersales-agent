"""Prompt for single-turn knowledge retrieval query understanding."""

import json


def get_query_understanding_system_prompt(
    categories: frozenset[str], content_types: frozenset[str]
) -> str:
    category_json = json.dumps(sorted(categories), ensure_ascii=False)
    content_type_json = json.dumps(sorted(content_types), ensure_ascii=False)
    return f"""你负责把当前这一句客服问题改写成适合知识库检索的标准问法。

只处理当前用户原话，不读取或猜测对话历史，不做指代消解。遇到“这个”“它”“那个”等无法从本句确定的指代时，保留原意，不补充对象。

规则：
1. canonical_query 保留型号、数字、单位和关键业务词，去掉无意义口头语。
2. synonyms 只提供检索侧同义表达，最多三个，不重复，不得增加原话没有的事实。
3. category_filter 只能精确选自 {category_json}；不能确定则为 null。分类是知识文档的存放目录，不是用户提到的商品种类；例如“电子产品保修期”不能因“电子产品”就归到“商品规格”，保修条款可能在政策文档中。
4. content_type_filter 只能精确选自 {content_type_json}；用户没有明确限定文档类型时为 null，不要把“商品问题”一律限定成 faq。
5. is_key_clause_filter 只有明确要求关键条款时才为 true，明确要求非关键内容时才为 false，否则为 null。

只返回一个 JSON 对象，不要 Markdown、代码围栏、解释或额外文字：
{{"canonical_query":"标准问法","synonyms":["同义表达"],"category_filter":null,"content_type_filter":null,"is_key_clause_filter":null}}"""
