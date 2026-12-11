import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = fs.readFileSync(path.resolve(here, '../../static/chat.html'), 'utf8');

test('sidebar persists a browser visitor id and scopes conversation requests', () => {
  assert.match(source, /VISITOR_STORAGE_KEY/);
  assert.match(source, /localStorage\.getItem\(VISITOR_STORAGE_KEY\)/);
  assert.match(source, /localStorage\.setItem\(VISITOR_STORAGE_KEY, generated\)/);
  assert.match(source, /\/api\/conversations\?visitor_id=\$\{encodeURIComponent\(visitorId\)\}/);
  assert.match(source, /\/api\/conversations\/\$\{encodeURIComponent\(item\.conversation_id\)\}\/messages\?visitor_id=/);
  assert.match(source, /visitor_id: visitorId/);
});

test('sidebar renders safe previews, summary badges, and has new conversation action', () => {
  assert.match(source, /id="conversationSidebar"/);
  assert.match(source, /id="newConversationBtn"/);
  assert.match(source, /id="conversationList"/);
  assert.match(source, /preview\.textContent = item\.preview/);
  assert.match(source, /badge\.textContent = '已摘要'/);
  assert.match(source, /function startNewConversation\(/);
  assert.match(source, /clearAllMessages\(\);/);
});

test('conversation list and detail fetches guard stale responses', () => {
  assert.match(source, /conversationListRequestId/);
  assert.match(source, /conversationMessagesRequestId/);
  assert.match(source, /if \(requestId !== conversationListRequestId\) return/);
  assert.match(source, /if \(requestId !== conversationMessagesRequestId\) return/);
  assert.match(source, /function switchConversation\(item\)/);
});

test('sidebar failures do not disable sending and persisted messages render by role', () => {
  assert.match(source, /conversation list unavailable/);
  assert.match(source, /function renderPersistedMessages\(messages = \[\]\)/);
  assert.match(source, /if \(item\.role === 'user'\)/);
  assert.match(source, /else if \(item\.role === 'assistant'\)/);
  assert.match(source, /bubble\.textContent = item\.content/);
});

function deleteHarness({confirmed=true,status=200,current='session-a',busy=false}={}){
  const body=source.slice(source.indexOf('        async function deleteConversation('),source.indexOf('        async function loadConversations('));
  const calls=[],errors=[];const send={disabled:false};
  const context=vm.createContext({
    isSending:busy,isDeletingConversation:false,conversationListRequestId:0,conversationMessagesRequestId:0,
    currentSessionId:current,conversationItems:[{conversation_id:1,session_id:'session-a'},{conversation_id:2,session_id:'session-b'}],
    visitorId:'owner',CONFIG:{apiBase:''},FEEDBACK_STORAGE_KEY:'feedback',
    window:{confirm:()=>confirmed},document:{getElementById:()=>send},
    fetch:async(url,options)=>{calls.push({url,method:options.method});return {ok:status===200,status}},
    renderConversationList(){},loadConversations:async()=>{},
    readFeedbackRecords:()=>[{sessionId:'session-a'},{sessionId:'session-b'}],
    localStorage:{setItem(key,value){context.cached=JSON.parse(value)}},
    startNewConversation(){context.currentSessionId='new-session';context.openedNew=true},
    showError:message=>errors.push(message),console,encodeURIComponent,JSON,
  });
  vm.runInContext(body,context);
  return {context,calls,errors,send,run:()=>vm.runInContext("deleteConversation({conversation_id:1,session_id:'session-a'})",context)};
}

test('cancelled or busy conversation deletion never sends a request',async()=>{
  for(const options of [{confirmed:false},{busy:true}]){
    const harness=deleteHarness(options);await harness.run();assert.equal(harness.calls.length,0);
    assert.equal(harness.context.conversationItems.length,2);
  }
});

test('successful deletion calls backend, clears only that feedback and opens fresh current session',async()=>{
  const harness=deleteHarness();await harness.run();
  assert.equal(harness.calls.length,1);assert.equal(harness.calls[0].method,'DELETE');
  assert.ok(harness.calls[0].url.includes('/api/conversations/1?visitor_id=owner'));
  assert.deepEqual(Array.from(harness.context.conversationItems,item=>item.conversation_id),[2]);
  assert.equal(harness.context.currentSessionId,'new-session');
  assert.equal(harness.context.cached.length,1);assert.equal(harness.context.cached[0].sessionId,'session-b');
  assert.equal(harness.context.isSending,false);assert.equal(harness.send.disabled,false);
});

test('deleting another session does not reset the current conversation; backend failure keeps the row',async()=>{
  const other=deleteHarness({current:'session-b'});await other.run();
  assert.equal(other.context.currentSessionId,'session-b');assert.ok(!other.context.openedNew);
  const failed=deleteHarness({status:503});await failed.run();
  assert.equal(failed.context.conversationItems.length,2);
  assert.equal(failed.context.currentSessionId,'session-a');
  assert.ok(failed.errors[0].includes('删除失败'));
  assert.equal(failed.context.isSending,false);assert.equal(failed.send.disabled,false);
});

