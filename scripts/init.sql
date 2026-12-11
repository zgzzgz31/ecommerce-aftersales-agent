-- 创建表
CREATE TABLE IF NOT EXISTS conversations (
    id INT PRIMARY KEY AUTO_INCREMENT,
    session_id VARCHAR(100) UNIQUE NOT NULL,
    user_id VARCHAR(100),
    status ENUM('active', 'closed', 'transferred') DEFAULT 'active',
    summary TEXT NULL,
    summary_upto_msg_id BIGINT UNSIGNED NULL,
    layer1_from_msg_id BIGINT UNSIGNED NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_session_id (session_id),
    INDEX idx_status (status),
    INDEX idx_user_updated (user_id, updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS conversation_summaries (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    conversation_id INT NOT NULL,
    seq INT NOT NULL,
    from_msg_id INT NOT NULL,
    upto_msg_id INT NOT NULL,
    content TEXT NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uk_conv_seq (conversation_id, seq),
    KEY idx_conv_upto (conversation_id, upto_msg_id),
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS messages (
    id INT PRIMARY KEY AUTO_INCREMENT,
    conversation_id INT NOT NULL,
    role ENUM('user', 'assistant', 'tool') NOT NULL,
    content TEXT NOT NULL,
    tool_call_id VARCHAR(100),
    tool_name VARCHAR(100),
    tool_args JSON,
    source_user_message_id INT NULL,
    retrieved_chunks JSON NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
    INDEX idx_conversation_id (conversation_id),
    INDEX idx_tool_call_id (tool_call_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS faq (
    id INT PRIMARY KEY AUTO_INCREMENT,
    question VARCHAR(500) NOT NULL,
    answer TEXT NOT NULL,
    category VARCHAR(50),
    keywords VARCHAR(200),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_keywords (keywords),
    INDEX idx_category (category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS tickets (
    id INT PRIMARY KEY AUTO_INCREMENT,
    ticket_no VARCHAR(50) UNIQUE NOT NULL,
    conversation_id INT,
    description TEXT NOT NULL,
    ticket_type ENUM('refund', 'complaint', 'technical', 'other') NOT NULL,
    status ENUM('pending', 'processing', 'resolved', 'closed') DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL,
    INDEX idx_ticket_no (ticket_no),
    INDEX idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 插入FAQ测试数据
INSERT INTO faq (question, answer, category, keywords) VALUES
('退货政策是什么？', '我们支持7天无理由退货，商品需未使用且包装完好。', '退换货', '退货,退款,退换货'),
('退款流程怎么走？', '提交退货申请 → 审核通过 → 寄回商品 → 收货验货 → 3-5个工作日退款到账。', '退换货', '退款,流程,退换货'),
('物流一般多久到？', '同城24小时，省内48小时，跨省3-5天。', '物流', '物流,快递,配送,时效'),
('商品有质保吗？', '电子产品提供1年保修，日用品30天内质量问题包退换。', '售后', '保修,质保,售后'),
('支持哪些支付方式？', '支持微信、支付宝、银行卡、货到付款。', '支付', '支付,付款,微信,支付宝'),
('可以开发票吗？', '支持电子发票和纸质发票，下单时在备注中说明即可。', '发票', '发票,开票'),
('会员有什么权益？', '会员享有积分兑换、生日礼券、专属客服、优先发货等特权。', '会员', '会员,权益,特权'),
('积分规则是什么？', '消费1元=1积分，积分可抵现或兑换礼品，详见会员中心。', '会员', '积分,兑换'),
('客服工作时间？', '工作日9:00-22:00，周末10:00-20:00。', '客服', '客服,工作时间,营业时间'),
('如何联系客服？', '热线：400-888-8888，邮箱：service@mewhelp.com。', '客服', '联系,电话,邮箱');

SET NAMES utf8mb4;

CREATE TABLE IF NOT EXISTS knowledge_chunks (
  id                BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'chunk 主键,与 Milvus 集合主键对齐',
  category          VARCHAR(255) NOT NULL COMMENT '分类 / 上级标题路径,进向量化文本',
  questions         TEXT NOT NULL COMMENT '问法或本节标题,多个问法换行分隔,进向量化文本',
  answer            TEXT NOT NULL COMMENT '正文答案,进向量化文本',
  section_path      VARCHAR(512) NULL COMMENT '章节路径,元数据,溯源用,不进向量',
  content_type      VARCHAR(32) NULL COMMENT '内容类型:faq / policy / manual 等,元数据',
  is_key_clause     TINYINT(1) NOT NULL DEFAULT 0 COMMENT '是否关键条款,0 否 1 是,元数据',
  prev_chunk_id     BIGINT UNSIGNED NULL COMMENT '前一块指针,元数据',
  next_chunk_id     BIGINT UNSIGNED NULL COMMENT '后一块指针,元数据',
  vector_id         VARCHAR(64) NULL COMMENT 'Milvus 集合 knowledge 里的主键,写入后回填',
  vectorize_status  ENUM('pending','done') NOT NULL DEFAULT 'pending' COMMENT '待向量化 / 已向量化,双写幂等靠它',
  created_at        DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  updated_at        DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (id),
  KEY idx_category (category),
  KEY idx_vectorize_status (vectorize_status),
  CONSTRAINT fk_chunks_prev FOREIGN KEY (prev_chunk_id) REFERENCES knowledge_chunks (id) ON DELETE SET NULL,
  CONSTRAINT fk_chunks_next FOREIGN KEY (next_chunk_id) REFERENCES knowledge_chunks (id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='知识库 chunk 原文权威源';

CREATE TABLE IF NOT EXISTS qa_extraction_staging (
  id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '暂存行主键',
  batch_no    VARCHAR(64) NOT NULL COMMENT '抽取批次号,一批几十个会话跑一次,分批防串味、按批追溯',
  source_ref  VARCHAR(255) NULL COMMENT '来源会话 / 导出文件标识,溯源用,不入最终知识库',
  category    VARCHAR(255) NOT NULL COMMENT 'LLM 提取的知识分类,保留项进入 knowledge_chunks.category',
  question    TEXT NOT NULL COMMENT 'LLM 从会话抽出的用户问法',
  answer      TEXT NOT NULL COMMENT 'LLM 从会话抽出的客服答案',
  status      ENUM('extracted','kept','discarded') NOT NULL DEFAULT 'extracted' COMMENT '已抽出待去重 / 去重保留 / 去重丢弃',
  created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '抽取写入时间',
  PRIMARY KEY (id),
  KEY idx_batch_no (batch_no),
  KEY idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='历史对话抽 QA 的离线中转暂存表:分批抽取、整体去重,保留项入 knowledge_chunks,建库完成可清空';

CREATE TABLE IF NOT EXISTS knowledge_job_checkpoints (
  task_name      VARCHAR(64)  NOT NULL,
  source_ref     VARCHAR(255) NOT NULL,
  cursor_value   BIGINT UNSIGNED NULL,
  source_version CHAR(64) NULL,
  updated_at     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                               ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (task_name, source_ref)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='知识离线任务水位和输入版本';

CREATE TABLE IF NOT EXISTS review_queue (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  normalized_question VARCHAR(512) NOT NULL,
  ai_suggested_answer TEXT NULL,
  occurrence_count INT UNSIGNED NOT NULL DEFAULT 1,
  review_status ENUM('待审','通过','驳回') NOT NULL DEFAULT '待审',
  approved_answer TEXT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  approved_category VARCHAR(255) NULL,
  publish_status ENUM('not_requested','pending','failed','done') NOT NULL DEFAULT 'not_requested',
  published_chunk_id BIGINT UNSIGNED NULL,
  publish_error TEXT NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uk_review_published_chunk (published_chunk_id),
  KEY idx_review_status (review_status),
  CONSTRAINT fk_review_published_chunk FOREIGN KEY (published_chunk_id) REFERENCES knowledge_chunks(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS eval_runs (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  triggered_by ENUM('定时','手动') NOT NULL DEFAULT '定时',
  dataset_size INT UNSIGNED NOT NULL,
  metrics JSON NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_eval_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS background_jobs (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  job_type VARCHAR(64) NOT NULL,
  payload JSON NULL,
  trigger_source VARCHAR(24) NOT NULL,
  status ENUM('queued','running','succeeded','failed') NOT NULL DEFAULT 'queued',
  attempts INT UNSIGNED NOT NULL DEFAULT 0,
  available_at DATETIME NOT NULL,
  lease_owner VARCHAR(100) NULL,
  lease_until DATETIME NULL,
  idempotency_key VARCHAR(255) NULL,
  error_summary TEXT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  started_at DATETIME NULL,
  completed_at DATETIME NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uk_job_idempotency (idempotency_key),
  KEY idx_job_claim (status, available_at, lease_until),
  KEY idx_job_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS low_confidence_questions (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  conversation_id INT             NULL COMMENT '来源会话',
  raw_question    TEXT            NOT NULL COMMENT '用户原话,带情绪口语',
  source          ENUM('retrieval_low_conf','self_check','user_feedback') NOT NULL COMMENT '入池入口:检索证据低 / 生成自评不足 / 用户反馈未解决',
  reason          TEXT            NULL COMMENT '判不能的原因,留作复盘',
  retrieved_chunks JSON NULL,
  matched_review_id BIGINT UNSIGNED NULL,
  source_message_id BIGINT UNSIGNED NULL,
  processing_status ENUM('pending','processing','failed','done') NOT NULL DEFAULT 'pending',
  processing_attempts SMALLINT UNSIGNED NOT NULL DEFAULT 0,
  next_attempt_at DATETIME NULL,
  processing_lease_until DATETIME NULL,
  processing_error TEXT NULL,
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '入池时间',
  PRIMARY KEY (id),
  KEY idx_source (source),
  KEY idx_created_at (created_at),
  KEY idx_lcq_matched_review (matched_review_id),
  KEY idx_lcq_processing_available (processing_status, next_attempt_at, processing_lease_until),
  UNIQUE KEY uk_lcq_source_message (source, source_message_id),
  CONSTRAINT fk_lcq_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id),
  CONSTRAINT fk_lcq_matched_review FOREIGN KEY (matched_review_id) REFERENCES review_queue(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='低置信度问题池';

-- ch08 tool audit logs
CREATE TABLE IF NOT EXISTS tool_audit_logs (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id INT             NULL,
  tool_call_id    VARCHAR(100)    NOT NULL,
  tool_name       VARCHAR(100)    NOT NULL,
  tool_source     ENUM('builtin','mcp') NOT NULL,
  mcp_server      VARCHAR(100)    NULL,
  arguments       JSON            NULL,
  result_summary  TEXT            NULL,
  status          ENUM('成功','失败','超时','校验拦下','权限拒绝') NOT NULL,
  error_message   TEXT            NULL,
  retry_count     INT UNSIGNED    NOT NULL DEFAULT 0,
  duration_ms     INT UNSIGNED    NOT NULL,
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_tool_audit_conversation_id (conversation_id),
  KEY idx_tool_audit_tool_call_id (tool_call_id),
  KEY idx_tool_audit_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='工具执行审计日志';

CREATE TABLE IF NOT EXISTS faith_cases (
  id             BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  eval_id        VARCHAR(16)     NOT NULL COMMENT '评估集题号,如 A43;一题一行',
  bucket         VARCHAR(24)     NOT NULL COMMENT '题目所属桶:A_policy / B_model / C_colloquial / E_multi',
  query          VARCHAR(512)    NOT NULL COMMENT '用户问题原文',
  strategy       VARCHAR(24)     NOT NULL DEFAULT 'hybrid_rerank' COMMENT '产出这条答案的检索策略',
  answer         TEXT            NOT NULL COMMENT '被判编造的那版生成答案原文',
  reason         TEXT            NOT NULL COMMENT '裁判给的理由:编在哪一句',
  citations      JSON            NULL COMMENT '本轮 Top-K 证据全集快照',
  judge_model    VARCHAR(64)     NULL COMMENT '裁判模型',
  status         ENUM('未解决','已解决','无需解决') NOT NULL DEFAULT '未解决' COMMENT '处置状态',
  seen_count     INT UNSIGNED    NOT NULL DEFAULT 1 COMMENT '累计判定次数',
  first_seen_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '首次发现时间',
  last_seen_at   DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '最近发现时间',
  resolution     VARCHAR(300)    NULL COMMENT '处置说明',
  resolved_at    DATETIME        NULL COMMENT '最近一次被标记解决/无需解决的时间;复发后保留',
  PRIMARY KEY (id),
  UNIQUE KEY uk_eval_id (eval_id),
  KEY idx_status (status),
  KEY idx_last_seen_at (last_seen_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='ch04 忠实度编造个案台账';
