"""Display labels for workflow intents; missing telemetry is not an intent."""

INTENT_CATALOG = {
    'logistics': ('物流查询', '具体订单配送状态、轨迹和催送'),
    'order': ('订单业务', '订单详情、付款、取消和修改'),
    'product_consultation': ('商品与服务咨询', '商品参数、邮费、配送范围和客服时间'),
    'refund_return': ('退款退货', '退换退款申请、资格及政策咨询'),
    'after_sales': ('售后服务', '维修、故障及具体商品保修'),
    'complaint': ('投诉与服务协助', '投诉、独立联系人工或建工单请求'),
    'chitchat': ('闲聊', '纯问候、致谢和日常聊天'),
    'other': ('其他意图', '已分类，但超出范围或主诉不明确'),
    'unclassified': ('未分类记录', '缺少有效意图元数据，不等于其他意图'),
}


def intent_description(code):
    label, description = INTENT_CATALOG.get(code, ('历史分类：' + code, '旧版意图标识，保留原值'))
    return {'intent': code, 'label': label, 'description': description}
