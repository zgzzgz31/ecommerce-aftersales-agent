import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import test from 'node:test';
const script=fs.readFileSync(new URL('../../static/return-applications.js',import.meta.url),'utf8');
const payload={session_id:'test',visitor_id:'owner',source_message_id:1,order_id:'ORD002',reason:'不想要了',
  confirmed:true,within_window:true,unused:true,packaging_intact:true};

test('unconfirmed or incomplete return fields never write',async()=>{
 let calls=0;const context=vm.createContext({window:{},fetch:async()=>{calls++}});vm.runInContext(script,context);
 for(const change of [{confirmed:false},{reason:''},{unused:false}]){
  await assert.rejects(()=>context.window.ReturnApplications.submit('',{...payload,...change}));
 }
 assert.equal(calls,0);
});

test('explicit submission requires a persisted application number; backend errors are surfaced',async()=>{
 const calls=[];const context=vm.createContext({window:{},fetch:async(url,options)=>{
  calls.push({url,...options});return {ok:true,json:async()=>({status:'submitted',application_no:'RT001'})};
 }});vm.runInContext(script,context);
 const result=await context.window.ReturnApplications.submit('',payload);
 assert.equal(result.application_no,'RT001');assert.equal(calls[0].method,'POST');
 assert.equal(JSON.parse(calls[0].body).reason,'不想要了');
 context.fetch=async()=>({ok:false,json:async()=>({detail:'订单已改变'})});
 await assert.rejects(()=>context.window.ReturnApplications.submit('',payload),/订单已改变/);
});
