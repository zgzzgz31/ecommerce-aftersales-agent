Langfuse 是客服每次回答的执行记录。聊天页看最终效果，Langfuse 看“为什么走这条路、哪一步慢、模型看到了什么”。本地入口：http://localhost:3000，使用你已创建的本地账号登录。

最常用的页面和字段：

| 页面/字段 | 在这个项目里是什么意思 | 先看什么 |
| --- | --- | --- |
| Sessions（会话） | 同一个聊天会话里的多次请求 | 多轮指代、切换订单时，按会话追踪 |
| Trace（链路） | 一次后端执行的全过程 | 先按测试时间找到这次问题，再展开执行树 |
| Observation / Span / CHAIN | 一个流程节点或框架内部步骤 | 看节点名称、输入和输出；行数多不等于模型调用多 |
| GENERATION / ChatOpenAI | 一次模型调用 | 看 Input 里的提示词和历史，Output 里的模型结果；ChatOpenAI 是兼容协议的类名，不代表替换了你配置的模型 |
| TOOL | 一次工具调用，例如 query_order、query_logistics、create_ticket | 输入的订单号、返回结果、是否报错 |
| Input / Output | 该步骤拿到什么、返回什么 | 判断是前一步传错，还是这一步处理错 |
| Latency | 该步骤开始到结束用了多久 | 父节点包含子节点耗时，不能把父子耗时全加一遍 |
| Time to first token | 模型开始返回首个 token 的等待时间 | 与整轮耗时分开看；整轮还包含分类、检索等前置步骤；没采集到时会为空 |
| Usage / Tokens | 模型消耗的输入、输出等 token | 缓存读取和推理 token 也可能单列，所以部分输入+输出不等于总数 |
| Cost | 根据模型定价计算的金额 | 自定义模型没有匹配价格时，金额为空或零不能证明没花钱，先看 token |
| Metadata.intent / Tags | 这轮被识别为什么需求 | refund_return=退款退货，logistics=物流，order=订单，product_consultation=商品/知识咨询，after_sales=售后，complaint=投诉，chitchat=闲聊，other=其他 |
| Level / Error / Status message | 技术执行是否异常及其说明 | 正常拒答、缺订单、等待确认都是业务结果，不等同于服务故障 |

执行树里这些名称可以这样读：

| 节点 | 中文含义 |
| --- | --- |
| resolve_reference / rewrite_query | 结合历史补全指代、整理问题；实际理解在 rewrite_query |
| classify_intent | 识别用户要做什么，输出 intent 和 confidence |
| route_intent | 用代码决定进入哪条流程 |
| knowledge_retrieval | 通用知识检索，例如退货政策、客服上班时间 |
| refund_order_slot | 找当前用户明确提供或已选中的订单；当前明确编号优先 |
| refund_order_options | 缺订单时把可选订单卡片发给聊天页 |
| refund_order_lookup | 获取选中订单的商品、状态、金额等信息 |
| refund_query_expansion | 为退款/售后生成不同侧重点的检索问法 |
| refund_policy_retrieval | 检索并合并退货、售后政策依据 |
| confidence_gate | 判断证据是否足够；不足就兜底并记录问题 |
| agent_node | 回答问题、按需调用业务工具；建工单先检查用户草稿必填项 |
| ticket_confirmation | 等待前端确认或取消，确认才调用工单写入工具 |
| complaint_response | 返回安抚语和独立的“转人工”“建工单”选项 |
| chitchat_response / other_response | 闲聊固定回复或请用户澄清 |
| log_event | 记录本轮流程事件 |
| _route_after_* / &lt;unknown&gt; | 框架内部的分支判断/回调包装，排查时优先看上面的业务节点 |

可以用下面三条路径对照测试：

1. **“退换货政策是什么？”**：识别 → 分流 → knowledge_retrieval → confidence_gate → agent_node。应先回答政策，不应先选订单。
2. **“我买的东西想退货，帮我看看能不能退。”**：识别 → 分流 → refund_order_slot → 缺编号时 refund_order_options；点选后另一次执行从 refund_order_lookup 继续，扩写 → 检索政策 → 置信度闸 → 回答。若前面已明确订单 1001，再问“这个能退么”，应直接沿用它，不再选单。
3. **“帮我建个工单。”**：agent_node 先要类型和描述。信息齐全后 ticket_confirmation 暂停并发预览。点击确认/取消会开启一次续跑，仍属于同一会话；确认才执行 create_ticket，取消会留下权限拒绝审计。

你刚才的真实记录里，订单选单续跑在 2026-11-04 14:19 和 14:38 报了 UnboundLocalError，属于程序异常；“请选择订单”和“等待工单确认”本身属于正常暂停。另有一条真实请求 trace `7320bc5e155864886b0550325595ed18`：总耗时约 8.99 秒，agent_node 约 7.49 秒，里面的 query_faq 约 3.52 秒。这三个数包含关系不同，不能累加成整轮耗时。

排查时按这个顺序：找到测试时间对应请求 → 看 classify_intent 判得对不对 → 看 route_intent 和实际节点 → 看 Input 中的订单号/草稿 → 看工具或知识检索 Output → 最后定位耗时最长的模型或检索步骤。

confidence_gate 的分数用于判断知识证据是否够用，不是“答案有多少百分比正确”。模型自评也不是人工保证。Langfuse 显示执行成功，只说明程序跑完了；答案是否正确仍要对照来源原文和你的测试预期。

按意图的 token 汇总可在 http://127.0.0.1:8000/admin 看。旧 trace 的根节点可能仍显示分类前的 other，本次统计已优先使用 classify_intent 记录的最终意图进行归属，不重写过去的 trace。工具成功/失败、确认/取消的最终事实还可用 MySQL tool_audit_logs 对照。待审知识缺口、人工审核和评估趋势在 /admin；Langfuse 主要负责链路排查，两边用途不同。

本章没有更换模型或对接真实订单系统；订单仍为 mock。当前已让订单查询、退款查询和物流 MCP 共用同一份 mock 订单状态。日志和 trace 会屏蔽敏感字段；屏蔽值不是原始消息丢失。

本次按真实 trace 汇总了 2026-11-04 14:35–14:44（北京时间）这个测试时间段：物流 11107 token、退款退货 5200 token、投诉 3090 token、其他 2369 token。这只是这个时间段的测试量，不能当成长期成本排名；价格字段未完整配置，因此金额保持未知，不显示成“免费”。

仍需区分：本次数字订单 1001 已正确沿用且走到退款查单节点，但有一轮政策证据不足，按原有置信度闸给出拒答。这和“没认出订单号又弹卡片”是两件事；报告中的流程通过不表示所有问题都已达到答案质量验收。暂不降低生产证据阈值来掩盖拒答。
