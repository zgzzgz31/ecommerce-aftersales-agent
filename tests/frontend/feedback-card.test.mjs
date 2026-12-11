import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
const page=fs.readFileSync(new URL('../../static/chat.html',import.meta.url),'utf8');
const body=page.slice(page.indexOf('        async function addFeedbackControls('),page.indexOf('        function setSourcePanelState('));

function harness(){
 const node=tag=>({tag,children:[],attributes:{},dataset:{},listeners:{},className:'',textContent:'',disabled:false,
  classList:{toggle(){}},append(...children){this.children.push(...children)},appendChild(child){this.children.push(child)},
  setAttribute(key,value){this.attributes[key]=value},addEventListener(name,fn){this.listeners[name]=fn}});
 const root=node('div');root.querySelector=()=>root.children.find(n=>n.className==='message-feedback');
 const context=vm.createContext({document:{createElement:node,createElementNS:(ns,tag)=>node(tag)},
  currentSessionId:'original-session',readFeedbackRecords:()=>[],writeFeedbackRecord:record=>context.record=record,
  submitNegativeFeedback:async()=>({}),showError:message=>context.error=message,console,Date});
 context.element={textContent:'回复正文',dataset:{messageId:'42'},closest:()=>root};
 vm.runInContext(body,context);
 return {context,root,run:()=>vm.runInContext('addFeedbackControls(element)',context)};
}

test('feedback is a compact accessible icon group inside the same reply container',async()=>{
 const h=harness();await h.run();const group=h.root.children[0];
 assert.equal(group.className,'message-feedback');assert.equal(group.attributes.role,'group');
 assert.equal(group.children[0].children[0].tag,'svg');assert.equal(group.children[1].children[0].tag,'svg');
 assert.equal(group.children[0].attributes['aria-label'],'满意');
 assert.equal(group.children[1].attributes['aria-label'],'不满意');
 assert.equal(group.children[0].textContent,'');
 await h.run();assert.equal(h.root.children.length,1);
});

test('pending down vote disables both icons; failure permits retry and success locks the original session',async()=>{
 const h=harness();await h.run();const [up,down,status]=h.root.children[0].children;
 let reject;h.context.submitNegativeFeedback=()=>new Promise((resolve,no)=>{reject=no});
 const waiting=down.listeners.click();assert.equal(up.disabled,true);assert.equal(down.disabled,true);
 reject(new Error('offline'));await waiting;
 assert.equal(up.disabled,false);assert.equal(down.disabled,false);assert.ok(h.context.error.includes('重试'));
 h.context.submitNegativeFeedback=async()=>({});h.context.currentSessionId='another-session';
 await down.listeners.click();
 assert.equal(status.textContent,'已反馈');assert.equal(up.disabled,true);assert.equal(down.disabled,true);
 assert.equal(h.context.record.sessionId,'original-session');assert.equal(h.context.record.rating,'down');
});
