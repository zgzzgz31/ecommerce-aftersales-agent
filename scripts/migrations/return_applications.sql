-- Additive migration: local return submissions, no automatic approval/refund.
SET NAMES utf8mb4;
CREATE TABLE IF NOT EXISTS return_applications (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  application_no VARCHAR(40) NOT NULL,
  conversation_id INT NOT NULL,
  visitor_id VARCHAR(100) NOT NULL,
  source_message_id INT NOT NULL,
  order_id VARCHAR(64) NOT NULL,
  product VARCHAR(255) NOT NULL,
  amount VARCHAR(32) NOT NULL,
  reason VARCHAR(32) NOT NULL,
  conditions JSON NOT NULL,
  status VARCHAR(24) NOT NULL DEFAULT 'submitted',
  receipt_message_id INT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uk_return_application_no (application_no),
  UNIQUE KEY uk_return_visitor_order (visitor_id,order_id),
  KEY idx_return_conversation (conversation_id),
  CONSTRAINT fk_return_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户确认后的退货申请，已提交不等于退货完成';
