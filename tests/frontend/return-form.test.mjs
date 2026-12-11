import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
const page=fs.readFileSync(new URL('../../static/chat.html',import.meta.url),'utf8');
const body=page.slice(page.indexOf('        function renderRefundReasonForm('),page.indexOf('        function renderOrderOptions('));

function harness(confirmed=true){
 const created=[],calls=[];
 const node=tag=>({tag,children:[],dataset:{},listeners:{},className:'',value:'',disabled:false,
  append(...children){this.children.push(...children)},appendChild(child){this.children.push(child)},
  replaceChildren(...children){this.children=children},setAttribute(){},querySelector(){return null},
  addEventListener(name,fn){(this.listeners[name]??=[]).push(fn)}});
 const root=node('div');
 const bubble={dataset:{messageId:'20'},closest:()=>root};
 const context=vm.createContext({document:{createElement(tag){const result=node(tag);created.push(result);return result},createTextNode:text=>({textContent:text})},
  REFUND_REASON_OPTIONS:['质量问题','与描述不符','不想要了','商品损坏','其他'],isSending:false,
  currentSessionId:'session-a',visitorId:'owner',CONFIG:{apiBase:''},window:{confirm:()=>confirmed,
    ReturnApplications:{async submit(api,payload){calls.push(payload);return {status:'submitted',application_no:'RT001',message:'申请RT001已提交',assistant_message_id:21}}}},
  showError(){},scrollToBottom(){},loadConversations(){},addBotMessage:()=>({dataset:{}}),finalizeBotMessage:async()=>{}
 });
 vm.runInContext(body,context);context.bubble=bubble;
 vm.runInContext("renderRefundReasonForm(bubble,{sessionId:'session-a',returnForm:{order_id:'ORD002',product:'智能手表',conditions:{within_window:true,unused:true,packaging_intact:true}}})",context);
 const select=created.find(n=>n.tag==='select');
 select.value='不想要了';select.listeners.change.forEach(fn=>fn());
 return {created,calls,context,select,submit:created.find(n=>n.textContent==='确认提交退货申请'),cancel:created.find(n=>n.textContent==='取消')};
}

test('return form cancel/confirmation cancellation never writes',async()=>{
 const h=harness(false);await h.submit.listeners.click[0]();assert.equal(h.calls.length,0);
 h.cancel.listeners.click[0]();assert.equal(h.calls.length,0);
 assert.ok(h.created.find(n=>n.className==='refund-reason-form').children[0].textContent.includes('未提交'));
});

test('confirmed form posts checked facts, locks controls and displays the persisted receipt',async()=>{
 const h=harness();await h.submit.listeners.click[0]();
 assert.equal(h.calls.length,1);assert.equal(h.calls[0].order_id,'ORD002');assert.equal(h.calls[0].source_message_id,20);
 assert.equal(h.calls[0].within_window,true);assert.equal(h.calls[0].confirmed,true);
 assert.equal(h.submit.textContent,'已提交');assert.equal(h.cancel.hidden,true);
 assert.equal(h.context.isSending,false);
 await h.submit.listeners.click[0]();assert.equal(h.calls.length,1);
});
