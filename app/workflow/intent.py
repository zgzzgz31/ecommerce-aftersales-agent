"""Intent classification and deterministic workflow route selection."""

import json
import math
import re
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import settings
from app.prompts.workflow_intent_prompt import WORKFLOW_INTENT_SYSTEM_PROMPT
from app.workflow.state import Intent, Route
from app.workflow.business_inputs import explicit_ticket_request, order_ids, explicit_return_progress, general_return_inquiry

_VALID_INTENTS = frozenset({"logistics", "order", "product_consultation", "refund_return", "after_sales", "complaint", "chitchat", "other"})
_FENCED_JSON = re.compile(r"\s*```(?:json)?\s*(.*?)\s*```\s*", re.DOTALL | re.IGNORECASE)
_COMPLAINT_MARKERS = ("投诉", "举报", "气死", "太差", "不满意")

def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result

@dataclass(frozen=True)
class IntentResult:
    intent: Intent
    confidence: float

class IntentClassifier:
    def __init__(self, model=None):
        self.model = model or ChatOpenAI(model=settings.model_name, temperature=0, base_url=settings.openai_api_base, api_key=settings.openai_api_key)

    @staticmethod
    def _fast_path(message):
        # Only unambiguous complete utterances bypass the classifier. A greeting
        # embedded in a business question (or "hi" in "shipping") is not chat.
        normalized = " ".join(message.split()).lower().strip("，。！？!? ~～")
        if explicit_return_progress(message):
            return IntentResult('refund_return',1.0)
        if general_return_inquiry(message):
            return IntentResult('refund_return',1.0)
        labels = {
            "chitchat": {"你好", "您好", "hello", "hi", "hey", "谢谢", "再见"},
            "complaint": {"我要投诉你们客服", "我要投诉", "联系人工", "转人工", "找人工", "人工客服", "建工单", "创建工单", "帮我创建工单", "帮我建个工单"},
            "refund_return": {"我要退款", "我要退货", "我要换货"},
            "after_sales": {"这个商品怎么售后"},
            "product_consultation": {"邮费是多少", "运费怎么算", "客服上班时间是多少", "你们客服几点上班", "怎么联系人工客服", "如何联系人工客服", "客服工作时间", "客服上班时间"},
        }
        for intent, phrases in labels.items():
            if normalized in phrases:
                return IntentResult(intent, 1.0)
        if re.fullmatch(r"订单\s*(?:ord|or)?\d+\s*的物流到哪了", normalized):
            return IntentResult("logistics", 1.0)
        return None

    def classify(self, message):
        fast_path = self._fast_path(message)
        if fast_path is not None:
            return fast_path
        try:
            response = self.model.invoke([SystemMessage(content=WORKFLOW_INTENT_SYSTEM_PROMPT), HumanMessage(content=message)])
            content = response.content
            if not isinstance(content, str):
                raise ValueError("non-text classifier output")
            match = _FENCED_JSON.fullmatch(content)
            if match:
                content = match.group(1)
            data = json.loads(content, object_pairs_hook=_unique_object)
            if not isinstance(data, dict) or set(data) != {"intent", "confidence"}:
                raise ValueError("invalid classifier fields")
            intent, confidence = data["intent"], data["confidence"]
            if not isinstance(intent, str) or intent not in _VALID_INTENTS:
                raise ValueError("invalid classifier intent")
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("invalid classifier confidence")
            if confidence < 0.70:
                return IntentResult("other", 0.0)
            return IntentResult(intent, float(confidence))
        except Exception:
            return IntentResult("other", 0.0)

def route_intent(intent: Intent, query: str = "") -> Route:
    normalized = " ".join(query.split()).lower()
    if general_return_inquiry(query):
        return 'knowledge'
    if intent in {'refund_return','after_sales'} and any(word in normalized for word in
        ('申请进度','退货进度','退款进度','审核结果','退款状态','退货状态')) and not any(
            word in normalized for word in ('政策','流程','规定')):
        return 'business'
    # A direct ticket request belongs to the Agent workflow.  Only keep the
    # complaint shortcut when the same utterance actually reports a complaint.
    if (
        intent == "complaint"
        and explicit_ticket_request(normalized)
        and (
            not any(marker in normalized for marker in _COMPLAINT_MARKERS)
            or "工单类型" in normalized
            or "问题描述" in normalized
        )
    ):
        return "business"
    policy_markers = (
        "\u653f\u7b56", "\u89c4\u5219", "\u89c4\u5b9a", "\u6761\u4ef6", "\u6807\u51c6", "\u671f\u9650", "\u6d41\u7a0b",
        "多久", "几天", "什么时候", "到账", "运费谁", "邮费谁", "退货地址", "如何退", "怎么退货",
    )
    has_policy_request = any(marker in normalized for marker in policy_markers)
    has_order_id = bool(order_ids(normalized))
    is_specific_action = bool(re.search(
        r"(?:我要|我想|申请|办理).{0,10}(?:退款|退货|换货|售后)|这(?:个|一)?(?:单|订单|商品)|我的(?:订单|商品)|是否符合|能不能退|能退", normalized
    ))
    if intent in {"refund_return", "after_sales"} and has_policy_request and not has_order_id and not is_specific_action:
        return "knowledge"
    return {
        "logistics": "business",
        "order": "business",
        "product_consultation": "knowledge",
        "refund_return": "refund",
        "after_sales": "refund",
        "complaint": "complaint",
        "chitchat": "chitchat",
        "other": "other",
    }[intent]
