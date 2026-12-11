import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = fs.readFileSync(path.resolve(here, '../../static/chat.html'), 'utf8');

test('ticket_preview SSE renders a public preview card with independent actions', () => {
  assert.match(source, /data\.type === 'ticket_preview'/);
  assert.match(source, /function renderTicketPreview\(botTextElement, preview, sessionId\)/);
  assert.match(source, /ticket-preview-card/);
  assert.match(source, /ticket_type/);
  assert.match(source, /description/);
  assert.match(source, /setAttribute\('data-action', 'confirm-ticket'\)/);
  assert.match(source, /setAttribute\('data-action', 'cancel-ticket'\)/);
  assert.match(source, /const TICKET_TYPE_LABELS = \{[\s\S]*refund:/s);
  assert.match(source, /TICKET_TYPE_LABELS\[String\(preview\.ticket_type/);
});

test('card-only bot responses hide the empty text bubble without detaching the message anchor', () => {
  assert.match(source, /\.message-bubble\.is-empty\s*\{\s*display:\s*none;/);
  assert.match(source, /async function finalizeBotMessage\(element, citations = \[\]\)[\s\S]*?element\.classList\.toggle\('is-empty', !element\.textContent\.trim\(\)\)/);
  assert.match(source, /function appendToBotMessage\(element, text\)[\s\S]*?element\.classList\.remove\('is-empty'\)/);
});

test('chat input is constrained on desktop and fills the mobile viewport', () => {
  assert.match(source, /\.input-wrapper\s*\{[^}]*width:\s*min\(100%,\s*760px\)[^}]*margin:\s*0 auto/s);
  assert.match(source, /@media \(max-width: 768px\)[\s\S]*?\.input-wrapper\s*\{[^}]*width:\s*100%/);
});

test('ticket slot prompt renders type and description controls before preview', () => {
  assert.match(source, /data\.type === 'ticket_fields'/);
  assert.match(source, /function renderTicketFields\(botTextElement, missing, options\)/);
  assert.match(source, /name = 'ticket_type'/);
  assert.match(source, /name = 'ticket_description'/);
  assert.match(source, /继续提交信息/);
});

test('ticket preview actions post one-shot decisions to the resume endpoint', () => {
  const renderer = source.match(/function renderTicketPreview\([\s\S]*?\n        async function resumeTicketConfirmation/);
  assert.ok(renderer);
  assert.match(renderer[0], /card\.dataset\.resolved/);
  assert.match(renderer[0], /buttons\.forEach\(button => \{ button\.disabled = true/);
  assert.match(source, /\/api\/chat\/ticket-resume/);
  assert.match(source, /decision: decision === 'cancel' \? 'cancel' : 'confirm'/);
  assert.match(source, /tool_call_id: preview\.tool_call_id/);
});

test('ticket resume consumes streamed chunks and leaves cancellation available for chat', () => {
  assert.match(source, /async function resumeTicketConfirmation\(/);
  assert.match(source, /streamRenderer\.push\(data\.content\)/);
  assert.match(source, /data\.type === 'tool_result'/);
  assert.match(source, /data\.type === 'done'/);
  assert.match(source, /isSending = false/);
  assert.match(source, /decision === 'cancel'/);
  assert.match(source, /已取消建单/);
});

test('ticket resume errors do not report a successful terminal status', () => {
  const resume = source.match(/async function resumeTicketConfirmation\([\s\S]*?\n        function showTicketConfirmation/);
  assert.ok(resume);
  assert.match(resume[0], /data\.type === 'error'/);
  assert.match(resume[0], /streamError/);
  assert.match(resume[0], /if \(streamError\) throw streamError/);
});

test('ticket preview does not expose checkpoint or audit fields', () => {
  const renderer = source.match(/function renderTicketPreview\([\s\S]*?\n        async function resumeTicketConfirmation/);
  assert.ok(renderer);
  assert.doesNotMatch(renderer[0], /checkpoint|audit|args/);
  assert.match(renderer[0], /textContent/);
});
