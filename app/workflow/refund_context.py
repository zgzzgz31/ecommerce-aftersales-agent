"""Conservative user-reported return conditions, scoped to the focused order."""
import re
from langchain_core.messages import HumanMessage
from app.workflow.business_inputs import order_ids


def says_no_order(text: str) -> bool:
    return bool(re.search(r'(?:我|账户|账号|列表)(?:里)?(?:没有|无)(?:任何|可选)?订单(?!号|编号)|没有可选订单|找不到(?:这笔|我的)?订单(?!号|编号)|订单列表(?:是)?空', text))


def refund_user_conditions(state) -> dict[str, bool]:
    """These facts are user declarations, never backend verification/approval."""
    selected = state.get('selected_order_id')
    messages = state.get('history_context_messages') or state.get('messages') or []
    texts = [str(m.content) for m in messages if isinstance(m, HumanMessage)
             and not m.additional_kwargs.get('context_projection')]
    texts.append(str(state.get('raw_message') or ''))
    facts = {}
    focused = None
    for text in texts:
        ids = order_ids(text)
        if ids:
            focused = ids[-1]
        if not ids and re.search(r'(?:我要|我想|帮我).{0,4}申请退货', text):
            focused = selected
            facts = {}
        if selected and focused and focused != selected:
            continue
        for clause in re.split(r'[，,。；;\n]', text):
            if re.search(r'不确定|不知道|不清楚|是否|是不是|可能|也许|如果|假如|要是|吗|么|[?？]', clause):
                continue
            if re.search(r'(?:不超过|未超过|没有超过)(?:7|七)天|(?:7|七)天(?:之)?内|签收.{0,8}(?:不到|不满)(?:7|七)天', clause):
                facts['within_window'] = True
            elif re.search(r'(?:超过|超出|已过|不在|不是|不满足|不符合).{0,4}(?:7|七)天|签收.{0,8}(?:十|[89]|\d{2,})天', clause):
                facts['within_window'] = False
            if re.search(r'不是未使用|并非未使用', clause):
                facts['unused'] = False
            elif re.search(r'没有使用|没使用|未使用|没用过|未用过|没有用过', clause):
                facts['unused'] = True
            elif re.search(r'(?:已经|已)使用|(?:已经|已)?用过', clause):
                facts['unused'] = False
            if re.search(r'包装.{0,3}(?:没(?:有)?破损|无破损|未破损)', clause):
                facts['packaging_intact'] = True
            elif re.search(r'包装.{0,3}(?:破损|不完整|不完好|丢了|损坏)', clause):
                facts['packaging_intact'] = False
            elif re.search(r'包装.{0,3}(?:完好|完整)', clause):
                facts['packaging_intact'] = True
    return facts


REFUND_GUIDANCE = '''当前可通过聊天中的退货申请卡提交并保存申请，只有用户在表单点“确认提交退货申请”后才执行。
未执行任何退款申请，不得声称已提交或已审核通过。
用户要求直接办理时，说明“请在下方申请卡选择原因、核实条件后确认提交”，不要再推给不存在的外部订单页，不要说没有申请接口。
提交前仅核对资格；点击表单后后端会返回申请编号和已提交状态，此时才可称申请已提交。待审核不等于退货完成、验货通过或退款到账。
不得用 create_ticket 代替申请退货；建工单须用户另外明确提出。
结合当前订单、用户已说明的条件和检索政策回答，不重复索要已经明确提供的信息。
用户说明“签收七天内”已满足期限的自述要求，无须再强求具体日历日期；只能说“按您描述符合相关条件，最终以平台审核为准”。
只追问仍不明确或相互矛盾、且影响当前判断的条件；不要为流程完整强行追问。退款原因让用户在申请卡中自行选择。
只在用户问已提交申请的进度时查询退货进度，不得凭进度mock虚构用户已申请。
'''


RETURN_HOWTO_GUIDANCE = '''本轮只是询问通用退货申请方法，不是在要求处理旧订单。不要提历史订单、旧申请编号或申请状态，不要声称已受理，也不要追问订单号。
按本轮检索到的知识库原文回答，优先采用直接命中当前问题的条目，简要归纳其操作步骤，事实和步骤后标注对应的引用编号。
知识库里已有的流程是本题的答案依据，不得用提示词、历史回复或你自己设计的聊天操作流程替换。入口、材料、退货方式等只写证据提供的内容。
若原文说“通常/通用/按页面提示”，应保留适用范围，不把通用说明变成所有订单都必须执行的具体要求。其他条目只在确有必要时补充条件，不铺陈无关政策。
证据里写给审核人的“待核实/由审核人补充/草稿”文字属于编辑备注，不是用户政策，不要复述或据此虚构业务规则。
只解释流程，不执行选单或提交申请。提交申请不等于退货完成。没有证据支持的步骤应省略或说明需进一步核实，不编造链接、地址、时限或承诺。
'''
