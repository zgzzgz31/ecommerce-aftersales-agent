import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = fs.readFileSync(path.resolve(here, '../../static/chat.html'), 'utf8');

function continuationHarness(events, currentSessionId = 'session-a', onRefund = () => {}) {
  const body = source.match(/async function resumeOrderSelection\([\s\S]*?\n        function buildTicketDescription/)[0]
    .replace(/\n        function buildTicketDescription$/, '');
  let reads = 0;
  const sandbox = {
    currentSessionId, isSending: false, CONFIG: { apiBase: '' }, visitorId: 'visitor', TextDecoder,
    addBotMessage: () => ({ dataset: {} }), showTypingIndicator() {}, hideTypingIndicator() {}, showError() {},
    createStreamRenderer: () => ({ push() {}, async finish() {} }),
    finalizeBotMessage: async () => {}, loadConversations() {}, console: { error() {} },
    renderRefundReasonForm: onRefund,
    fetch: async () => ({ ok: true, body: { getReader: () => ({
      read: async () => reads++ === 0
        ? { done: false, value: new TextEncoder().encode(events.map(event => `data: ${JSON.stringify(event)}\n\n`).join('')) }
        : { done: true }
    }) } })
  };
  return vm.runInNewContext(`${body}; resumeOrderSelection`, sandbox);
}

test('backend SSE failure propagates so the selected card can be retried', async () => {
  const resume = continuationHarness([{ type: 'error', message: '订单继续执行失败' }]);
  await assert.rejects(() => resume('ORD001', { sessionId: 'session-a' }), /订单继续执行失败/);
});

test('a truncated continuation stream is not reported as completed', async () => {
  const resume = continuationHarness([{ type: 'chunk', content: '正在查询' }]);
  await assert.rejects(() => resume('ORD001', { sessionId: 'session-a' }), /未完成/);
});

test('a card from another conversation cannot resume in the current session', async () => {
  const resume = continuationHarness([], 'session-b');
  await assert.rejects(() => resume('ORD001', { sessionId: 'session-a' }), /切回原会话/);
});

test('selected refund order shows reason form only after policy confidence is accepted', async () => {
  const rendered=[];
  const resume=continuationHarness([
    {type:'workflow_stage',stage:'refund_order_lookup',route:'refund'},
    {type:'workflow_stage',stage:'confidence_gate',status:'accepted',route:'refund'},
    {type:'return_form',order_id:'ORD002',product:'智能手表',conditions:{}},
    {type:'chunk',content:'请从订单详情页申请退货。'},
    {type:'done'}
  ],'session-a',(element,context)=>rendered.push(context.selectedOrderId));
  await resume('ORD002',{sessionId:'session-a',userMessage:'我想申请退货'});
  assert.deepEqual(rendered,['ORD002']);
});

test('rejected evidence cannot expose a refund preparation form during resume', async () => {
  const rendered=[];
  const resume=continuationHarness([
    {type:'workflow_stage',stage:'confidence_gate',status:'refused',route:'refund'},
    {type:'done'}
  ],'session-a',()=>rendered.push(true));
  await resume('ORD002',{sessionId:'session-a',userMessage:'我想申请退货',evidenceAccepted:true});
  assert.deepEqual(rendered,[]);
});

test('order_options SSE renders safe order cards and posts the selected order', () => {
  assert.match(source, /data\.type === 'order_options'/);
  assert.match(source, /function renderOrderOptions\(/);
  assert.match(source, /card\.className = 'order-card'/);
  assert.match(source, /card\.dataset\.orderId = item\.order_id/);
  assert.match(source, /product\.textContent/);
  assert.match(source, /meta\.textContent/);
  assert.match(source, /\/api\/chat\/order-selection/);
  assert.match(source, /session_id: context\.sessionId \|\| currentSessionId, order_id: item\.order_id/);
  assert.match(source, /selector\.querySelectorAll\('\.order-card'\)\.forEach\(other => \{ other\.disabled = true/);
  assert.match(source, /card\.classList\.add\('selected'\)/);
  assert.match(source, /resumeOrderSelection\(item\.order_id, context\)/);
});

test('refund reason form has exactly the five fixed options and only updates local context', () => {
  assert.match(source, /const REFUND_REASON_OPTIONS = \['质量问题', '与描述不符', '不想要了', '商品损坏', '其他'\]/);
  assert.match(source, /context\.refundReason = select\.value/);
  const formBody = source.match(/function renderRefundReasonForm\([\s\S]*?\n        function renderOrderOptions/);
  assert.ok(formBody);
  assert.doesNotMatch(formBody[0], /fetch\(/);
  assert.doesNotMatch(formBody[0], /create-ticket/);
});

test('order selection resume stays in the current session stream', () => {
  assert.match(source, /function resumeOrderSelection\(orderId, context\)/);
  assert.match(source, /\/api\/chat\/stream/);
  assert.match(source, /session_id: sessionId, order_id: orderId/);
  assert.match(source, /const botTextElement = addBotMessage\(\)/);
  assert.match(source, /streamRenderer\.push\(data\.content\)/);
});

test('accepted selection is not posted again when stream continuation needs retry', () => {
  assert.match(source, /card\.dataset\.selectionAccepted = 'true'/);
  assert.match(source, /if \(card\.dataset\.selectionAccepted === 'true'\)[\s\S]*?resumeOrderSelection\(item\.order_id, context\)/);
  assert.match(source, /action\.textContent = '重试续跑'/);
  const resumeBody = source.match(/async function resumeOrderSelection\([\s\S]*?\n        function buildTicketDescription/);
  assert.ok(resumeBody);
  assert.doesNotMatch(resumeBody[0], /\/api\/chat\/order-selection/);
  assert.match(source, /if \(card\.dataset\.selectionAccepted === 'true'\) \{[\s\S]*?return;[\s\S]*?selector\.querySelectorAll\('\.order-card'\)/);
});
