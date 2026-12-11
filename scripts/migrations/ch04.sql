-- ch04 upgrade for an existing MySQL data volume. Safe to rerun.
-- Prerequisite: the existing conversations table from the base schema.
SET NAMES utf8mb4;

CREATE TABLE IF NOT EXISTS low_confidence_questions (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  conversation_id INT             NULL COMMENT '来源会话',
  raw_question    TEXT            NOT NULL COMMENT '用户原话,带情绪口语',
  source          ENUM('retrieval_low_conf','self_check','user_feedback') NOT NULL COMMENT '入池入口',
  reason          TEXT            NULL COMMENT '判不能的原因',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '入池时间',
  PRIMARY KEY (id),
  KEY idx_source (source),
  KEY idx_created_at (created_at),
  CONSTRAINT fk_lcq_conversation
    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='低置信度问题池';

CREATE TABLE IF NOT EXISTS faith_cases (
  id             BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  eval_id        VARCHAR(16)     NOT NULL COMMENT '评估集题号',
  bucket         VARCHAR(24)     NOT NULL COMMENT '题目所属桶',
  query          VARCHAR(512)    NOT NULL COMMENT '用户问题原文',
  strategy       VARCHAR(24)     NOT NULL DEFAULT 'hybrid_rerank' COMMENT '检索策略',
  answer         TEXT            NOT NULL COMMENT '被判编造的答案',
  reason         TEXT            NOT NULL COMMENT '裁判理由',
  citations      JSON            NULL COMMENT '本轮 Top-K 证据全集快照',
  judge_model    VARCHAR(64)     NULL COMMENT '裁判模型',
  status         ENUM('未解决','已解决','无需解决') NOT NULL DEFAULT '未解决' COMMENT '处置状态',
  seen_count     INT UNSIGNED    NOT NULL DEFAULT 1 COMMENT '累计判定次数',
  first_seen_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '首次发现时间',
  last_seen_at   DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '最近发现时间',
  resolution     VARCHAR(300)    NULL COMMENT '处置说明',
  resolved_at    DATETIME        NULL COMMENT '最近一次解决时间;复发后保留',
  PRIMARY KEY (id),
  UNIQUE KEY uk_eval_id (eval_id),
  KEY idx_status (status),
  KEY idx_last_seen_at (last_seen_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='ch04 忠实度编造个案台账';
