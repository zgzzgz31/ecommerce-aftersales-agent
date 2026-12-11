import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';
import {fileURLToPath} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const script = fs.readFileSync(path.resolve(here, '../../static/admin-topics.js'), 'utf8');

class Node {
  constructor(tag = 'div') {
    this.tag = tag;
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.listeners = {};
    this.attributes = {};
    this._text = '';
    this.disabled = false;
    this.hidden = false;
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text = ''; this.children = children; }
  setAttribute(key, value) { this.attributes[key] = value; }
  addEventListener(key, listener) { this.listeners[key] = listener; }
  click() { this.listeners.click?.(); }
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return {promise, resolve, reject};
}

function fixture() {
  const nodes = new Map();
  const calls = [];
  const responses = [];
  let connected = true;
  let active = true;
  const byId = id => {
    if (!nodes.has(id)) nodes.set(id, new Node());
    return nodes.get(id);
  };
  const el = (tag, className, value) => {
    const node = new Node(tag);
    node.className = className;
    if (value !== undefined && value !== null) node.textContent = value;
    return node;
  };
  const api = (url, options) => {
    calls.push({url, options});
    const request = deferred();
    responses.push(request);
    return request.promise;
  };
  const context = vm.createContext({window: {confirm: () => true}});
  vm.runInContext(script, context);
  const topics = context.window.createAdminTopics({
    api, byId, el,
    setStatus: (id, text, kind = '') => { byId(id).textContent = text; byId(id).dataset.kind = kind; },
    date: value => value || '—', count: value => String(value),
    isConnected: () => connected, isActive: () => active,
  });
  const settle = async () => { await new Promise(resolve => setImmediate(resolve)); };
  const labels = ['A', 'B', ...Array.from({length: 15}, (_, i) => `L${i}`)];
  const summary = {
    total_questions: 1, classified_questions: 1, pending_questions: 0,
    label_assignments: 2, counts: labels.map((label, i) => ({label, count: i < 2 ? 1 : 0})),
    active_model_id: 'model-test', target_model_id: 'model-test', enabled: true,
    service_ready: true, active_job: null, latest_error: null,
    last_classified_at: '2026-11-13T00:00:00',
  };
  async function respondSummary(value = summary) {
    responses[0].resolve({version: 'v1', sha256: 'hash', labels});
    responses[1].resolve(value);
    await settle();
  }
  return {topics, byId, calls, responses, summary, labels, settle, respondSummary,
    setConnected: value => { connected = value; }, setActive: value => { active = value; }};
}

test('one question with two labels renders distinct classified and assignment counts and 17 bars', async () => {
  const f = fixture();
  f.topics.show();
  await f.respondSummary();
  f.responses[2].resolve({total: 1, items: [{question_id: 7, raw_question: '<img onerror=alert(1)>',
    labels: ['A', 'B'], classified_at: '2026-11-13', source: 'self_check', matched_review_id: 8}]});
  await f.settle();
  assert.deepEqual(f.byId('topicStats').children.map(node => node.children[1].textContent), ['1', '1', '0', '2']);
  assert.equal(f.byId('topicBars').children.length, 17);
  assert.equal(f.byId('topicQuestions').children[0].children[0].textContent, '<img onerror=alert(1)>');
  assert.match(f.byId('topicQuestions').textContent, /关联审核 #8/);
  assert.equal(f.byId('topicBars').children[0].attributes['aria-label'], 'A，1 道问题，查看原话');
});

test('filter, empty page, and retryable question error stay in topics tab', async () => {
  const f = fixture();
  f.topics.show();
  await f.respondSummary();
  f.responses[2].resolve({total: 0, items: []});
  await f.settle();
  f.byId('topicBars').children[1].click();
  assert.match(f.calls[3].url, /label=B/);
  f.responses[3].resolve({total: 0, items: []});
  await f.settle();
  assert.match(f.byId('topicQuestions').textContent, /该主题暂无/);
  f.byId('topicRefresh').click();
  f.responses[4].resolve({version: 'v1', sha256: 'hash', labels: f.labels});
  f.responses[5].resolve(f.summary);
  await f.settle();
  f.responses[6].reject(new Error('temporary'));
  await f.settle();
  assert.equal(f.byId('topicQuestionStatus').dataset.kind, 'error');
  f.byId('topicClearFilter').click();
  assert.match(f.calls[7].url, /label=&/);
});

test('disconnect and tab change invalidate delayed responses', async () => {
  const f = fixture();
  f.topics.show();
  f.topics.disconnect();
  f.setConnected(false);
  f.responses[0].resolve({version: 'v1', sha256: 'hash', labels: f.labels});
  f.responses[1].resolve(f.summary);
  await f.settle();
  assert.equal(f.byId('topicBars').children.length, 0);
  f.setConnected(true);
  f.topics.show();
  f.setActive(false);
  f.topics.leave();
  f.responses[2].resolve({version: 'v1', sha256: 'hash', labels: f.labels});
  f.responses[3].resolve(f.summary);
  await f.settle();
  assert.equal(f.byId('topicBars').children.length, 0);
});

test('newer filter request wins over older page response', async () => {
  const f = fixture();
  f.topics.show();
  await f.respondSummary();
  f.byId('topicBars').children[0].click();
  f.responses[3].resolve({total: 0, items: []});
  await f.settle();
  f.responses[2].resolve({total: 1, items: [{raw_question: 'old', labels: []}]});
  await f.settle();
  assert.doesNotMatch(f.byId('topicQuestions').textContent, /old/);
});

test('page changes keep independent offset and discard late previous page', async () => {
  const f = fixture();
  f.topics.show();
  await f.respondSummary();
  f.responses[2].resolve({total: 21, items: Array.from({length: 20}, (_, i) => ({question_id: i + 1,
    raw_question: `page one ${i}`, labels: ['A']}))});
  await f.settle();
  f.byId('topicNext').click();
  assert.match(f.calls[3].url, /offset=20/);
  f.byId('topicPrev').click();
  assert.match(f.calls[4].url, /offset=0/);
  f.responses[4].resolve({total: 21, items: [{raw_question: 'fresh page one', labels: []}]});
  await f.settle();
  f.responses[3].resolve({total: 21, items: [{raw_question: 'stale page two', labels: []}]});
  await f.settle();
  assert.match(f.byId('topicQuestions').textContent, /fresh page one/);
  assert.doesNotMatch(f.byId('topicQuestions').textContent, /stale page two/);
});
