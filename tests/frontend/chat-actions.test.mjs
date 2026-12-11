import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = fs.readFileSync(path.resolve(here, '../../static/chat.html'), 'utf8');

test('chat page consumes action_options SSE and renders both workflow actions', () => {
  assert.match(source, /data\.type === 'action_options'/);
  assert.match(source, /renderWorkflowActions\([\s\S]*?data\.items[\s\S]*?actionContext/);
  assert.match(source, /data\.type === 'ticket_preview'/);
  assert.match(source, /option\.id.*handoff.*create_ticket/s);
  assert.match(source, /button\.textContent = option\.label/);
});

test('handoff is frontend-only and ticket creation is an explicit POST', () => {
  assert.match(source, /已转接人工客服/);
  assert.match(source, /您好，我是客服小猫，请问有什么可以帮您的/);
  assert.match(source, /\/api\/chat\/actions\/create-ticket/);
  assert.match(source, /session_id: currentSessionId/);
  assert.match(source, /ticket_type: option\.ticket_type \|\| 'complaint'/);
  assert.match(source, /工单已创建：\$\{result\.ticket_no\}/);
  assert.match(source, /确认创建工单？/);
  assert.match(source, /确认创建/);
  assert.match(source, /button\.dataset\.actionState = 'submitting'/);
  assert.match(source, /button\.disabled && button\.dataset\.actionState !== 'submitting'/);
  assert.match(source, /if \(option\.id === 'handoff'\)[\s\S]*?button\.addEventListener\('click',[\s\S]*?已转接人工客服/);
});

test('no-click action rendering does not call the ticket endpoint', () => {
  const renderBody = source.match(/function renderWorkflowActions\([\s\S]*?\n        function buildTicketDescription/);
  assert.ok(renderBody);
  assert.doesNotMatch(renderBody[0], /create-ticket/);
  assert.match(source, /function createTicketFromAction\([\s\S]*?\/api\/chat\/actions\/create-ticket/);
});

test('action labels and backend response use textContent instead of model HTML', () => {
  assert.match(source, /status\.textContent = text/);
  assert.match(source, /button\.textContent = option\.label/);
  assert.doesNotMatch(source, /result\.ticket_no[^\n]*innerHTML/);
});
