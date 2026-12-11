SET NAMES utf8mb4;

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
