import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = fs.readFileSync(path.resolve(here, '../../static/admin.html'), 'utf8');
const script = fs.readFileSync(path.resolve(here, '../../static/admin.js'), 'utf8');
const css = fs.readFileSync(path.resolve(here, '../../static/admin.css'), 'utf8');
const page = html + script + css;

test('admin token stays in memory and is sent only in an authorization header', () => {
  assert.match(page, /let adminToken=''/);
  assert.match(page, /headers\.set\('X-Admin-Token',adminToken\)/);
  assert.doesNotMatch(page, /localStorage|sessionStorage|document\.cookie/);
});

test('review detail renders untrusted content as text and includes retrieval evidence', () => {
  assert.match(page, /\/api\/admin\/reviews\?limit=200/);
  assert.match(page, /\/api\/admin\/reviews\/\$\{encodeURIComponent\(id\)\}/);
  assert.match(page, /source\.raw_question/);
  assert.match(page, /chunk\.section_path/);
  assert.match(page, /item\.textContent=String\(text\)/);
  assert.doesNotMatch(page, /\.innerHTML\s*=/);
});

test('review detail distinguishes saved, recovered, missing, and ambiguous evidence', () => {
  assert.match(page, /evidence_status/);
  assert.match(page, /recovered_from_history/);
  assert.match(page, /ambiguous_history/);
  assert.match(page, /当时未保存召回快照/);
});

test('review list rendering does not recursively request the selected detail', () => {
  const renderReviews = page.match(/function renderReviews\(\)\{([\s\S]*?)\nfunction section\(/)?.[1];
  assert.ok(renderReviews);
  assert.doesNotMatch(renderReviews, /loadReviewDetail\(/);
  const loadReviews = page.match(/async function loadReviews\(\)\{([\s\S]*?)\nfunction renderReviews\(/)?.[1];
  assert.ok(loadReviews);
  assert.match(loadReviews, /selectedReviewId[\s\S]*loadReviewDetail/);
});

test('review selection matches numeric API ids with string DOM ids', () => {
  const renderReviews = page.match(/function renderReviews\(\)\{([\s\S]*?)\nfunction section\(/)?.[1];
  assert.ok(renderReviews);
  assert.match(renderReviews, /String\(row\.id\)===String\(selectedReviewId\)/);
});

test('approval needs category and answer; rejection needs confirmation', () => {
  assert.match(page, /category\.required=true/);
  assert.match(page, /answer\.required=true/);
  assert.match(page, /if\(!category\|\|!answer\)/);
  assert.match(page, /window\.confirm\('确定驳回这条知识缺口？'\)/);
  assert.match(page, /approved_category:category,approved_answer:answer/);
});

test('evaluation and usage panels have independent API and error states', () => {
  assert.match(page, /\/api\/admin\/evaluations\?limit=100/);
  assert.match(page, /\/api\/admin\/evaluations',\{method:'POST'\}/);
  assert.match(page, /用量面板暂时不可用，其他管理功能仍可使用/);
  assert.match(page, /panel-usage/);
  assert.match(page, /panel-evaluations/);
});

test('page separates knowledge, home, review, evaluation and costs with a mobile layout', () => {
  assert.match(page, /data-tab="knowledge"/);
  assert.match(page, /data-tab="home"/);
  assert.match(page, /data-tab="reviews"/);
  assert.match(page, /data-tab="evaluations"/);
  assert.match(page, /data-tab="usage"/);
  assert.match(page, /@media\(max-width:680px\)/);
  assert.match(page, /<meta name="viewport"/);
});

test('versioned admin script parses as JavaScript', () => {
  assert.match(html, /admin\.js\?v=/);
  assert.ok(script);
  assert.doesNotThrow(() => new Function(script));
});

function runtime() {
  const nodes = new Map();
  const node = () => ({value:'',dataset:{},style:{},children:[],showModal(){this.open=true},close(){this.open=false},reset(){},addEventListener(){},replaceChildren(...c){this.children=c},appendChild(c){this.children.push(c);return c},append(...c){this.children.push(...c)},setAttribute(){}});
  const context = vm.createContext({document:{getElementById(id){if(!nodes.has(id))nodes.set(id,node());return nodes.get(id)},querySelectorAll(){return []},createElement:node,createTextNode:text=>({textContent:text})},Intl,Date,Number,String,Boolean,Object,Array,Headers,URLSearchParams,window:{confirm:()=>false}});
  vm.runInContext(script,context);
  return {context,nodes};
}

test('review loader distinguishes unprocessed source questions from ready reviews', async () => {
  const {context,nodes}=runtime();
  vm.runInContext("adminToken='test-admin-secret'",context);
  context.fetch=async()=>({ok:true,json:async()=>({items:[],counts:{'待审':0},
    processing:{total:4,pending:1,processing:1,retrying:1,failed:1}})});
  await vm.runInContext('loadReviews()',context);
  assert.match(nodes.get('reviewStatus').textContent,/待审 0 条/);
  assert.match(nodes.get('reviewStatus').textContent,/待整理 1 \/ 处理中 1 \/ 待重试 1 \/ 失败 1/);
  assert.match(nodes.get('reviewStatus').textContent,/整理完成后刷新队列查看/);
});

test('current-knowledge recheck displays authoritative evidence without approving a review', async () => {
  const {context,nodes}=runtime();
  vm.runInContext("adminToken='test-admin-secret'",context);
  const calls=[];
  context.fetch=async(url,options)=>{calls.push({url,method:options.method});return {ok:true,json:async()=>({
    status:'ok',note:'当前已有原文',question:'保修多久',checked_at:'2026-11-12T08:00:00Z',
    evidence:[{chunk_id:8,question:'商品有质保吗？',score:.91,section_path:'政策 > 保修',answer:'电子产品1年保修。'}]
  })}};
  await vm.runInContext("recheckKnowledge(19,document.getElementById('checkButton'),document.getElementById('checkResult'))",context);
  assert.equal(calls.length,1);
  assert.ok(calls[0].url.endsWith('/reviews/19/recheck'));
  const allText=JSON.stringify(nodes.get('checkResult'));
  assert.ok(allText.includes('电子产品1年保修。'));
  assert.ok(allText.includes('避免重复入库')||allText.includes('不要把 AI 草稿重复发布'));
  assert.equal(nodes.get('checkButton').disabled,false);
});

test('three gates are enforced by the running submit handler before any request', async () => {
  const {context,nodes}=runtime();
  let calls=0;context.fetch=async()=>{calls++;throw new Error('should not send')};
  const form={elements:{approved_category:{value:'政策'},approved_answer:{value:'人工答案'},not_junk:{checked:true},timely:{checked:false},worth_keeping:{checked:true}}};
  context.form=form;
  assert.equal(vm.runInContext('approvalReady(form)',context),false);
  await vm.runInContext('decideReview({target:{closest:()=>form},preventDefault(){}})',context);
  assert.equal(calls,0);
  assert.match(nodes.get('reviewStatus').textContent,/三道审核闸/);
  form.elements.timely.checked=true;
  assert.equal(vm.runInContext('approvalReady(form)',context),true);
  assert.equal(JSON.stringify(vm.runInContext('reviewChecks(form)',context)),JSON.stringify({not_junk:true,timely:true,worth_keeping:true}));
});

test('unresolved drafting notes need editing even after all three review gates are checked',async()=>{
  const {context,nodes}=runtime();let requests=0;
  context.fetch=async()=>{requests++;throw new Error('must not publish')};
  context.form={elements:{approved_category:{value:'政策'},approved_answer:{value:'具体期限需由审核人核实后补充，草稿不应视为正式承诺。'},
    not_junk:{checked:true},timely:{checked:true},worth_keeping:{checked:true}}};
  assert.equal(vm.runInContext('approvalReady(form)',context),false);
  await vm.runInContext('decideReview({target:{closest:()=>form},preventDefault(){}})',context);
  assert.equal(requests,0);assert.ok(nodes.get('approvalStatus').textContent.includes('核实'));
});

test('AI answer is prefilled and merged originals render as text without publishing', () => {
  const {context,nodes}=runtime();
  context.review={id:7,review_status:'待审',occurrence_count:3,ai_suggested_answer:'AI预填答案',evidence:[{raw_question:'<img onerror=alert(1)>',source:'user_feedback',retrieved_chunks:[{section_path:'政策/运费',score:.3,answer:'原文证据'}]}]};
  vm.runInContext('renderReviewDetail(review)',context);
  const all=[];function visit(n){all.push(n);for(const child of n.children||[])visit(child)}visit(nodes.get('reviewDetail'));
  assert.ok(all.some(n=>n.textContent?.includes('<img onerror=alert(1)>')));
  assert.ok(all.some(n=>n.textContent==='原文证据'));
  assert.equal(all.filter(n=>n.type==='checkbox').length,0);
  vm.runInContext('renderApprovalForm(review)',context);
  visit(nodes.get('approvalContent'));
  assert.equal(all.find(n=>n.name==='approved_answer').value,'AI预填答案');
  assert.equal(all.find(n=>n.dataset?.action==='approve').disabled,true);
  assert.equal(all.filter(n=>n.type==='checkbox').length,3);
});

test('closing an approval invalidates pending detail and does not submit', async () => {
  const {context,nodes}=runtime();let release;let calls=0;
  context.fetch=()=>{calls++;return new Promise(resolve=>{release=resolve})};
  vm.runInContext("adminToken='private';",context);
  const opening=vm.runInContext('openApproval(7)',context);
  vm.runInContext('closeApproval()',context);
  release({ok:true,json:async()=>({id:7,review_status:'待审',ai_suggested_answer:'draft'})});
  await opening;
  assert.equal(nodes.get('approvalDialog').open,false);
  assert.equal(nodes.get('approvalContent').children.length,0);
  assert.equal(calls,1);
});

test('quality overview compares all strategies overall scores instead of bucket counts', () => {
  const {context}=runtime();
  context.metrics={strategies:Object.fromEntries(['dense','bm25','hybrid','hybrid_rerank'].map(strategy=>[strategy,{buckets:{A_policy:{case_count:10,faithfulness:.1}},overall:{case_count:50,recall_at_10:.9,mrr_at_10:.8,faithfulness:.7}}]))};
  const entries=JSON.parse(JSON.stringify(vm.runInContext('metricEntries(metrics)',context)));
  assert.equal(entries.length,12);
  assert.ok(entries.some(([label,value])=>label==='混合 + 重排 · 忠实度 Faithfulness'&&value===.7));
  assert.ok(entries.every(([label])=>!label.includes('case_count')&&!label.includes('A_policy')));
});

test('stale authenticated response cannot repopulate the page after disconnect', async () => {
  const {context}=runtime();let release;
  context.fetch=()=>new Promise(resolve=>{release=resolve});
  vm.runInContext("adminToken='private';",context);
  const response=vm.runInContext("api('/api/admin/reviews')",context);
  vm.runInContext("adminToken='';",context);
  release({ok:true,json:async()=>({items:[]})});
  await assert.rejects(response,/连接已变更/);
});
