"""User-supplied business identifiers and explicit ticket requests."""

import re

_ORDER = re.compile(r"(?<![A-Z0-9])ORD\d{3}(?![A-Z0-9])|(?:订单(?:号|编号)?\s*[:：#]?\s*)(\d{4,20})(?!\d)", re.I)
_TICKET_REQUEST = re.compile(
    r"(?:创建|建立|提交|申请|开|建)\s*(?:一?个|一?张|一?份)?\s*(?:物流|退款|退货|售后|投诉|技术|咨询|其他)?\s*工单|建单|(?:create|make|open)\s+(?:a\s+)?ticket",
    re.I,
)
_NEGATION = re.compile(r"(?:不要|不用|不需要|无需|别|取消|不想).{0,12}(?:工单|建单)|(?:do not|don't|cancel).{0,15}ticket", re.I)


def order_ids(text: str) -> list[str]:
    return [match.group(1) or match.group(0).upper() for match in _ORDER.finditer(text)]


def explicit_return_progress(text: str) -> bool:
    """Recognize a complete status request, never a mixed policy question."""
    text=re.sub(r'[\s，。！？?!]','',text).lower()
    return bool(re.fullmatch(
        r'(?:请|帮我|麻烦|查询|查一下|查查|查看|看看|问下)*'
        r'(?:(?:这笔|这个|这|该|我的)?订单(?:ord\d{3}|\d{4,20})?的?|我的)?'
        r'(?:退货|退款)(?:申请)?(?:进度|状态|审核结果)'
        r'(?:到哪了|怎么样了|怎么样|如何|是什么|是什么情况|到哪一步了|现在到哪了|呢)?',text))


def explicit_ticket_request(text: str) -> bool:
    return bool(_TICKET_REQUEST.search(text)) and not bool(_NEGATION.search(text))


def ticket_request_match(text: str):
    return _TICKET_REQUEST.search(text)


def general_return_inquiry(text: str) -> bool:
    """Complete how-to questions describe a procedure, not permission to act."""
    text=re.sub(r'[\s，。！？?!]','',text)
    return bool(re.fullmatch(
        r'(?:请问|咨询一下|想了解一下|我想了解|我想问问|请介绍一下)?'
        r'(?:(?:如何|怎么|怎样)(?:申请|办理|操作)?(?:退货|退款|退换货)|'
        r'(?:退货|退款|退换货)(?:怎么|如何|怎样)(?:申请|办理|操作)|'
        r'(?:申请|办理)?(?:退货|退款|退换货)的?(?:申请)?(?:流程|步骤|方法)(?:是什么|有哪些|是怎样的)?)',text))


def return_inquiry_text(text: str, history) -> str:
    """Correct a narrow typo only when recent user context already says return."""
    if re.fullmatch(r'(?:请问)?(?:如何|怎么)申请拖后[?？。]?',text.strip()):
        if any('退货' in str(getattr(message,'content','')) for message in history
               if getattr(message,'type',None)=='human'):
            return text.replace('拖后','退货')
    return text
