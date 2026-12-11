import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = fs.readFileSync(path.resolve(here, '../../static/chat.html'), 'utf8');

test('chat stream stores the committed assistant message ID before enabling feedback', () => {
  assert.match(source, /data\.type === 'done'[\s\S]*?assistant_message_id/);
  assert.match(source, /dataset\.messageId = String\(data\.assistant_message_id\)/);
});

test('thumbs-down posts persisted message ID and locks only after success', () => {
  assert.match(source, /async function submitNegativeFeedback\([\s\S]*?\/api\/feedback/);
  assert.match(source, /message_id: Number\(messageId\), rating: 'down', visitor_id: visitorId/);
  assert.match(source, /if \(!response\.ok\) throw new Error/);
  assert.match(source, /await submitNegativeFeedback\([\s\S]*?lock\('down'\)/);
  assert.match(source, /showError\('反馈提交失败，请重试'/);
  assert.match(source, /item\.id && item\.feedback_eligible/);
  assert.match(source, /negative\.hidden = !element\.dataset\.messageId/);
});

test('feedback errors are displayed as readable Chinese', () => {
  assert.match(source, /showError\('这条旧消息暂不支持反馈'\)/);
  assert.match(source, /showError\('反馈提交失败，请重试'\)/);
});
