SET NAMES utf8mb4;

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
  CONSTRAINT fk_review_published_chunk FOREIGN KEY (published_chunk_id)
    REFERENCES knowledge_chunks(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS eval_runs (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  triggered_by ENUM('定时','手动') NOT NULL DEFAULT '定时',
  dataset_size INT UNSIGNED NOT NULL,
  metrics JSON NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id), KEY idx_eval_created_at (created_at)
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
  PRIMARY KEY (id), UNIQUE KEY uk_job_idempotency (idempotency_key),
  KEY idx_job_claim (status, available_at, lease_until), KEY idx_job_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- MySQL DDL auto-commits, so guard each additive object independently.
SET @ch09_db = DATABASE();

-- Repair review_queue tables created from the original ch09 DDL before the
-- approval-to-knowledge publication workflow was added.
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='review_queue' AND column_name='approved_category')=0, 'ALTER TABLE review_queue ADD COLUMN approved_category VARCHAR(255) NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='review_queue' AND column_name='publish_status')=0, 'ALTER TABLE review_queue ADD COLUMN publish_status ENUM(''not_requested'',''pending'',''failed'',''done'') NOT NULL DEFAULT ''not_requested''', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='review_queue' AND column_name='published_chunk_id')=0, 'ALTER TABLE review_queue ADD COLUMN published_chunk_id BIGINT UNSIGNED NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='review_queue' AND column_name='publish_error')=0, 'ALTER TABLE review_queue ADD COLUMN publish_error TEXT NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.statistics WHERE table_schema=@ch09_db AND table_name='review_queue' AND index_name='uk_review_published_chunk')=0, 'ALTER TABLE review_queue ADD UNIQUE KEY uk_review_published_chunk (published_chunk_id)', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.table_constraints WHERE constraint_schema=@ch09_db AND table_name='review_queue' AND constraint_name='fk_review_published_chunk')=0, 'ALTER TABLE review_queue ADD CONSTRAINT fk_review_published_chunk FOREIGN KEY (published_chunk_id) REFERENCES knowledge_chunks(id) ON DELETE SET NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;

SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='retrieved_chunks')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN retrieved_chunks JSON NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='matched_review_id')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN matched_review_id BIGINT UNSIGNED NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='source_message_id')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN source_message_id BIGINT UNSIGNED NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='processing_status')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN processing_status ENUM(''pending'',''processing'',''failed'',''done'') NOT NULL DEFAULT ''pending''', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='processing_attempts')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN processing_attempts SMALLINT UNSIGNED NOT NULL DEFAULT 0', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='next_attempt_at')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN next_attempt_at DATETIME NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='processing_lease_until')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN processing_lease_until DATETIME NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND column_name='processing_error')=0, 'ALTER TABLE low_confidence_questions ADD COLUMN processing_error TEXT NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;

SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='messages' AND column_name='source_user_message_id')=0, 'ALTER TABLE messages ADD COLUMN source_user_message_id INT NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=@ch09_db AND table_name='messages' AND column_name='retrieved_chunks')=0, 'ALTER TABLE messages ADD COLUMN retrieved_chunks JSON NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;

SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.statistics WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND index_name='idx_lcq_matched_review')=0, 'ALTER TABLE low_confidence_questions ADD KEY idx_lcq_matched_review (matched_review_id)', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.statistics WHERE table_schema=@ch09_db AND table_name='low_confidence_questions' AND index_name='idx_lcq_processing_available')=0, 'ALTER TABLE low_confidence_questions ADD KEY idx_lcq_processing_available (processing_status,next_attempt_at,processing_lease_until)', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.table_constraints WHERE constraint_schema=@ch09_db AND table_name='low_confidence_questions' AND constraint_name='uk_lcq_source_message')=0, 'ALTER TABLE low_confidence_questions ADD CONSTRAINT uk_lcq_source_message UNIQUE (source,source_message_id)', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
SET @ch09_sql = IF((SELECT COUNT(*) FROM information_schema.table_constraints WHERE constraint_schema=@ch09_db AND table_name='low_confidence_questions' AND constraint_name='fk_lcq_matched_review')=0, 'ALTER TABLE low_confidence_questions ADD CONSTRAINT fk_lcq_matched_review FOREIGN KEY (matched_review_id) REFERENCES review_queue(id) ON DELETE SET NULL', 'SELECT 1');
PREPARE ch09_stmt FROM @ch09_sql; EXECUTE ch09_stmt; DEALLOCATE PREPARE ch09_stmt;
