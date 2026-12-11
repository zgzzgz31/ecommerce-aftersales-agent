'use strict';
let adminToken='';
let selectedReviewId=null;
let reviews=[];
let reviewFilter='待审';
let counts={};
let reviewLoadVersion=0;
let detailLoadVersion=0;
let approvalReviewId=null;
let approvalLoadVersion=0;
let knowledgeOffset=0;
let knowledgeLoadVersion=0;
let usageLoadVersion=0;
let homeLoadVersion=0;
const byId=id=>document.getElementById(id);
function el(tag,className,text){const item=document.createElement(tag);if(className)item.className=className;if(text!==undefined&&text!==null)item.textContent=String(text);return item}
function setStatus(id,message,kind=''){const item=byId(id);item.textContent=message;item.dataset.kind=kind}
function count(value){return new Intl.NumberFormat('zh-CN').format(Number(value)||0)}
function date(value){if(!value)return '—';const stamp=typeof value==='string'&&!/(?:Z|[+-]\d{2}:\d{2})$/.test(value)?`${value}Z`:value;return new Date(stamp).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'})}
const topicController=window.createAdminTopics?window.createAdminTopics({api,byId,el,setStatus,date,count,isConnected:()=>!!adminToken,isActive:()=>document.querySelector('[role="tab"][aria-selected="true"]')?.dataset.tab==='topics'}):null;
async function api(path,options={}){
  if(!adminToken)throw new Error('请先连接管理员令牌');
  const credential=adminToken;
  const headers=new Headers(options.headers||{});headers.set('X-Admin-Token',adminToken);
  if(options.body)headers.set('Content-Type','application/json');
  const response=await fetch(path,{...options,headers});
  let payload={};try{payload=await response.json()}catch(_){}
  if(credential!==adminToken)throw new Error('连接已变更，请重新加载');
  if(!response.ok){const d=payload.detail;throw new Error(typeof d==='string'?d:Array.isArray(d)?'请检查必填项，并确认三道审核闸均已通过':payload.error||`请求失败 (${response.status})`)}
  return payload;
}
function setConnected(value){byId('authState').textContent=value?'● 已连接':'○ 未连接';byId('adminToken').hidden=value;byId('connectButton').hidden=value;byId('disconnectButton').hidden=!value;if(value)byId('adminToken').value=''}
async function connect(){const candidate=byId('adminToken').value.trim();if(!candidate){setStatus('reviewStatus','请输入管理员令牌','warning');return}adminToken=candidate;byId('connectButton').disabled=true;try{await loadReviews();setConnected(true);showTab(document.querySelector('[role=tab][aria-selected=true]')?.dataset.tab||'home')}catch(error){adminToken='';setStatus('reviewStatus',error.message,'error')}finally{byId('connectButton').disabled=false}}
function disconnect(){topicController?.disconnect();closeApproval();byId('knowledgeDialog').close();knowledgeLoadVersion++;usageLoadVersion++;homeLoadVersion++;byId('homeStats').replaceChildren();byId('knowledgeList').replaceChildren();byId('qualityOverview').replaceChildren();byId('approvalContent').replaceChildren();byId('knowledgeForm').reset();adminToken='';selectedReviewId=null;reviews=[];counts={};reviewLoadVersion++;detailLoadVersion++;setConnected(false);renderReviews();renderFilters();byId('evaluationRows').replaceChildren(emptyTableRow('连接管理员令牌后加载'));byId('usageResults').replaceChildren(el('div','empty','选择时间范围后查询'));setStatus('reviewStatus','连接管理员令牌后加载');setStatus('evaluationStatus','切换至此页后加载');setStatus('usageStatus','Langfuse 未连接或未查询')}
function showTab(name){if(name!=='topics')topicController?.leave();document.querySelectorAll('[role="tab"]').forEach(tab=>{const selected=tab.dataset.tab===name;tab.setAttribute('aria-selected',String(selected));tab.tabIndex=selected?0:-1});document.querySelectorAll('[role="tabpanel"]').forEach(panel=>{panel.hidden=panel.id!==`panel-${name}`});if(!adminToken)return;if(name==='topics')topicController?.show();if(name==='reviews')void loadReviews().catch(()=>{});if(name==='evaluations')void loadEvaluations();if(name==='usage'){void loadUsage();void loadQuality()}if(name==='knowledge')void loadKnowledge();if(name==='home')void loadHome()}
function renderFilters(){for(const button of document.querySelectorAll('[data-filter]')){button.setAttribute('aria-pressed',String(button.dataset.filter===reviewFilter));button.querySelector('span').textContent=count(counts[button.dataset.filter]||0)}}
async function loadReviews(){
  const version=++reviewLoadVersion;
  setStatus('reviewStatus','正在加载知识缺口…');
  try{
    const data=await api(`/api/admin/reviews?limit=200&status=${encodeURIComponent(reviewFilter)}`);
    if(version!==reviewLoadVersion)return;
    reviews=Array.isArray(data.items)?data.items:[];counts=data.counts||{};renderFilters();renderReviews();
    if(selectedReviewId!==null)void loadReviewDetail(selectedReviewId);
    const total=counts[reviewFilter]??reviews.length;
    const processing=data.processing||{};
    const pipeline=processing.total?` · 原始问题：待整理 ${count(processing.pending||0)} / 处理中 ${count(processing.processing||0)} / 待重试 ${count(processing.retrying||0)} / 失败 ${count(processing.failed||0)}；整理完成后刷新队列查看`:'';
    setStatus('reviewStatus',`${reviewFilter} ${count(total)} 条 · 按归并次数优先${total>reviews.length?' · 当前展示前 200 条':''}${pipeline}`);
    byId('lastUpdated').textContent=`更新于 ${date(new Date())}`;
  }catch(error){if(version===reviewLoadVersion){setStatus('reviewStatus',error.message,'error')}throw error}
}
function renderReviews(){
  const list=byId('reviewList');const detail=byId('reviewDetail');
  detail.hidden=true;detail.replaceChildren();list.replaceChildren();
  const search=byId('reviewSearch').value.trim().toLowerCase();
  const shown=reviews.filter(row=>[row.normalized_question,row.ai_suggested_answer].some(text=>String(text||'').toLowerCase().includes(search)));
  if(!shown.some(row=>String(row.id)===String(selectedReviewId)))selectedReviewId=null;
  if(!shown.length)list.appendChild(el('div','empty',adminToken?'没有符合条件的知识缺口':'连接管理员令牌后加载知识队列'));
  for(const review of shown){
    const selected=String(review.id)===String(selectedReviewId);
    const card=el('article',`queue-card${selected?' selected':''}`);
    const top=el('div','queue-top');const merge=el('div','merge-count');merge.append(el('strong','',count(review.occurrence_count)),el('span','','次问题归并'));
    const main=el('div');const question=el('button','question-button',review.normalized_question||'未命名问题');question.type='button';question.dataset.reviewId=String(review.id);question.setAttribute('aria-expanded',String(selected));
    const meta=el('div','row-meta');meta.append(el('span','',`GAP #${review.id}`),el('span','',date(review.created_at)),el('span','','点击展开归并原话与召回证据'));
    const preview=el('div','answer-preview');preview.append(el('span','ai-label','✦ AI 建议'),document.createTextNode(review.ai_suggested_answer||'暂无建议答案，审核时请补充。'));
    main.append(question,meta,preview);
    const actions=el('div','row-actions');actions.appendChild(el('span',`badge ${review.review_status==='通过'?'approved':review.review_status==='驳回'?'rejected':''}`,review.review_status));
    const buttons=el('div','row-buttons');const open=el('button',`button ${review.review_status==='待审'?'success':''}`,review.review_status==='待审'?'通过':'查看详情');open.type='button';if(review.review_status==='待审'){open.dataset.approveId=String(review.id);open.setAttribute('aria-haspopup','dialog')}else{open.dataset.reviewId=String(review.id);open.setAttribute('aria-expanded',String(selected))}buttons.appendChild(open);
    if(review.review_status==='待审'){const reject=el('button','button danger','驳回');reject.type='button';reject.dataset.rejectId=String(review.id);buttons.appendChild(reject)}
    actions.appendChild(buttons);top.append(merge,main,actions);card.appendChild(top);list.appendChild(card);
    if(selected){card.appendChild(detail);detail.hidden=false}
  }
  if(selectedReviewId===null)list.appendChild(detail);
}
function section(parent,title){const part=el('section','detail-section');part.appendChild(el('h3','',title));parent.appendChild(part);return part}
function evidenceStatusLabel(status){return ({captured:'已保存当轮召回快照',recovered_from_history:'已从唯一匹配的历史消息恢复快照',ambiguous_history:'历史记录无法唯一对应，本次不展示推测证据',not_saved:'当时未保存召回快照'})[status]||'当时未保存召回快照'}
async function loadReviewDetail(id){
  selectedReviewId=id;const version=++detailLoadVersion;renderReviews();
  const target=byId('reviewDetail');target.replaceChildren(el('div','detail-empty','正在加载归并原话与证据…'));
  try{const review=await api(`/api/admin/reviews/${encodeURIComponent(id)}`);if(version!==detailLoadVersion||String(review.id)!==String(selectedReviewId))return;renderReviewDetail(review)}catch(error){if(version===detailLoadVersion)target.replaceChildren(el('div','detail-empty',`详情加载失败：${error.message}`))}
}
function renderReviewDetail(review){
  const content=el('div','detail-content');
  const live=section(content,'当前知识库复测');
  live.appendChild(el('p','help','待审记录保留的是历史失败。用原话重新检索当前已发布知识，核对是否真的需要补库；复测不会通过审核，也不会覆盖历史证据。'));
  const recheck=el('button','button','↻ 复测当前知识库');recheck.type='button';
  const result=el('div','recheck-result');
  recheck.addEventListener('click',()=>void recheckKnowledge(review.id,recheck,result));live.append(recheck,result);
  const evidenceSection=section(content,`归并原话明细 · ${count(review.occurrence_count)} 次出现`);
  evidenceSection.appendChild(el('p','help','以下原话由查重流水线归并到同一知识缺口。对照当轮证据，判断是知识缺失，还是已有知识没有召回。'));
  const sources=Array.isArray(review.evidence)?review.evidence:[];
  if(!sources.length)evidenceSection.appendChild(el('div','empty','没有关联来源记录；请先核实缺口，不要直接采纳 AI 建议。'));
  const sourceList=el('div','source-list');
  const sourceLabels={retrieval_low_conf:'检索证据不足',self_check:'模型自评不足',user_feedback:'用户反馈未解决'};
  for(const [index,source] of sources.entries()){
    const row=el('details','source-row');if(index===0)row.open=true;
    row.appendChild(el('summary','',`${String(index+1).padStart(2,'0')}  ${source.raw_question||'（无原始问题）'}`));
    row.appendChild(el('div','source-meta',`${sourceLabels[source.source]||source.source||'未知入口'} · ${date(source.created_at)}${source.conversation_id?` · 会话 #${source.conversation_id}`:''}${source.reason?` · ${source.reason}`:''}`));
    const chunks=Array.isArray(source.retrieved_chunks)?source.retrieved_chunks:[];
    row.appendChild(el('div','source-meta',evidenceStatusLabel(source.evidence_status||(chunks.length?'captured':'not_saved'))));
    if(chunks.length){const list=el('div','evidence-list');for(const chunk of chunks){const card=el('div','evidence');const head=el('div','evidence-head');const score=chunk.score;head.append(el('span','',chunk.section_path||chunk.content_type||`Chunk ${chunk.chunk_id??''}`),el('span','',`相关性 ${score!==null&&score!==undefined&&Number.isFinite(Number(score))?Number(score).toFixed(3):'未记录'}`));card.append(head,el('div','evidence-copy',[chunk.question,chunk.answer].filter(Boolean).join('\n\n')||'无正文快照'));list.appendChild(card)}row.appendChild(list)}
    sourceList.appendChild(row);
  }
  evidenceSection.appendChild(sourceList);
  if(review.review_status!=='待审')content.appendChild(el('p','help',`审核结果：${review.review_status} · ${review.approved_answer||'未发布知识'}`));
  byId('reviewDetail').replaceChildren(content);
}
function renderApprovalForm(review){
  const content=el('div','approval-body');
  const decision=section(content,review.review_status==='待审'?'✦ 核准答案 · AI 已预填，审核后再发布':'审核结果');
  const form=el('form','review-form');form.id='approvalForm';
  const grid=el('div','form-grid');const categoryField=el('div','field');const label=el('label','','知识分类');label.htmlFor='approvedCategory';const category=el('input');category.id='approvedCategory';category.name='approved_category';category.required=true;category.maxLength=255;category.placeholder='例如：配送服务 / 退换货政策';category.value=review.approved_category||'';categoryField.append(label,category,el('p','help','归类后复用现有入库流程，写入知识库并异步建立索引。'));
  const answerField=el('div','field');const answerLabel=el('label','','核准答案');answerLabel.htmlFor='approvedAnswer';const answer=el('textarea');answer.id='approvedAnswer';answer.name='approved_answer';answer.required=true;answer.maxLength=10000;answer.value=review.approved_answer||review.ai_suggested_answer||'';answerField.append(answerLabel,answer,el('p','help','AI 建议仅供参考。请核实政策与事实，删除未经证实的承诺；这里的最终文字将成为知识原文。'));grid.append(categoryField,answerField);form.appendChild(grid);
  const pending=review.review_status==='待审';category.disabled=answer.disabled=!pending;
  if(pending){
    const gates=el('fieldset','gates');gates.appendChild(el('legend','','审核三道闸 · 人工逐项确认'));
    for(const [name,title,help] of [['not_junk','01  垃圾过滤','排除闲聊、测试噪声和无业务价值的内容。'],['timely','02  时效性核验','对照当前政策与商品信息，答案仍有效。'],['worth_keeping','03  沉淀价值','结合归并频次与业务重要度，值得形成通用知识。']]){
      const gate=el('label','gate');const check=el('input');check.type='checkbox';check.name=name;check.required=true;
      const text=el('span');text.append(el('strong','',title),el('small','',help));gate.append(check,text);gates.appendChild(gate);
    }
    form.appendChild(gates);
    const actions=el('div','actions');actions.appendChild(el('span','help','知识不缺只是检索未命中？先修召回，避免重复发布。'));
    const reject=el('button','button danger','取消');reject.type='button';reject.dataset.action='cancel';
    const approve=el('button','button primary','确认通过并入库 →');approve.type='submit';approve.dataset.action='approve';approve.disabled=true;
    actions.append(reject,approve);form.appendChild(actions);
    const draftWarning=el('p','help');draftWarning.setAttribute('role','status');form.appendChild(draftWarning);
    const sync=()=>{approve.disabled=!adminToken||!approvalReady(form);draftWarning.textContent=unresolvedEditorNotes(answer.value)?'请先处理“待核实 / 审核人补充”等编辑备注，核实并改成面向客户的最终答案后才能发布。':''};form.addEventListener('input',sync);form.addEventListener('change',sync);sync();
  }else{form.appendChild(el('p','help',`审核状态：${review.review_status} · 知识发布：${({done:'已建立检索索引',pending:'等待向量化',failed:'发布失败，需检查后台任务',not_requested:'未申请发布'})[review.publish_status]||review.publish_status}`))}
  decision.appendChild(form);byId('approvalContent').replaceChildren(content);
}
async function recheckKnowledge(id,button,target){
  button.disabled=true;target.replaceChildren(el('p','help','正在用这条问题的最新原话复测…'));
  try{
    const data=await api(`/api/admin/reviews/${encodeURIComponent(id)}/recheck`,{method:'POST'});
    const heading=el('p','help',data.note);target.replaceChildren(heading,el('p','source-meta',`原话：${data.question} · ${date(data.checked_at)}`));
    for(const item of data.evidence||[]){
      const block=el('details','source-row');block.open=data.status==='ok'&&(data.evidence||[])[0]===item;
      block.appendChild(el('summary','',`知识 #${item.chunk_id} · ${item.question} · 相关性 ${Number(item.score).toFixed(3)}`));
      block.append(el('p','source-meta',item.section_path||'未标注章节'),el('div','evidence-copy',item.answer));target.appendChild(block);
    }
    if(data.reason)target.appendChild(el('p','help',`检索说明：${data.reason}`));
    target.appendChild(el('p','help','复测仅检查当前召回，不代表完整生成评测通过。库内已有且内容正确时，应优先修检索；不要把 AI 草稿重复发布。'));
  }catch(error){target.replaceChildren(el('p','help',`复测失败：${error.message}`))}finally{button.disabled=false}
}
function reviewChecks(form){return Object.fromEntries(['not_junk','timely','worth_keeping'].map(name=>[name,form.elements[name]?.checked===true]))}
function unresolvedEditorNotes(answer){return /需由审核人|待(?:人工|审核人)?核实|审核人.{0,30}(?:核实|补充)|草稿不应视为|草稿未经审核/.test(answer)}
function approvalReady(form){return Boolean(form.elements.approved_category.value.trim()&&form.elements.approved_answer.value.trim()&&!unresolvedEditorNotes(form.elements.approved_answer.value)&&Object.values(reviewChecks(form)).every(Boolean))}
async function decideReview(event){
  const form=event.target.closest('#approvalForm');if(!form)return;event.preventDefault();
  if(unresolvedEditorNotes(form.elements.approved_answer.value)){setStatus('approvalStatus','答案仍含待核实的编辑备注，请核实并改成面向客户的最终答案后发布','warning');return}
  if(!approvalReady(form)){setStatus('reviewStatus','请填写分类和答案，并逐项确认三道审核闸','warning');return}
  const id=approvalReviewId;const approve=form.querySelector('[data-action="approve"]');const reject=form.querySelector('[data-action="cancel"]');approve.disabled=reject.disabled=true;
  try{const category=form.elements.approved_category.value.trim();const answer=form.elements.approved_answer.value.trim();if(!category||!answer)throw new Error('请填写知识分类和核准答案');const result=await api(`/api/admin/reviews/${encodeURIComponent(id)}/approve`,{method:'POST',body:JSON.stringify({approved_category:category,approved_answer:answer,review_checks:reviewChecks(form)})});closeApproval();selectedReviewId=null;await loadReviews();setStatus('reviewStatus',result.publish_status==='done'?'审核通过，知识已发布':'审核通过，原文已保存，正在后台建立检索索引','success')}catch(error){setStatus('approvalStatus',error.message,'error');approve.disabled=!approvalReady(form);reject.disabled=false}
}
async function rejectReview(id){if(!window.confirm('确定驳回这条知识缺口？'))return;try{await api(`/api/admin/reviews/${encodeURIComponent(id)}/reject`,{method:'POST'});selectedReviewId=null;await loadReviews();setStatus('reviewStatus','已驳回，原话与证据仍保留，可在“驳回”筛选中查看','success')}catch(error){setStatus('reviewStatus',error.message,'error')}}
function localDate(value){return new Date(value.getTime()-value.getTimezoneOffset()*60000).toISOString().slice(0,19)}
function initDates(){const now=new Date();byId('usageFrom').value=localDate(new Date(now.getTime()-7*86400000));byId('usageTo').value=localDate(now)}
function renderUsage(items,report={}){
  const target=byId('usageResults');target.replaceChildren();
  if(!items.length){target.appendChild(el('div','empty','所选时间内暂无可观测请求，请先在聊天页发起对话。'));return}
  const totals=items.reduce((s,r)=>({requests:s.requests+(r.requests||0),calls:s.calls+(r.llm_calls||0),tokens:s.tokens+(r.total_tokens||0),cost:s.cost+(r.cost||0),priced:s.priced&&r.cost!==null&&r.cost!==undefined}),{requests:0,calls:0,tokens:0,cost:0,priced:true});
  const summary=el('div','usage-summary');for(const [label,value] of [['最烧 Token 的意图',items[0]?.label||items[0]?.intent||'—'],['总 Token / 请求',`${count(totals.tokens)} / ${count(totals.requests)}`],['意图分类数',count(items.length)],['模型费用 · USD',totals.priced?`$${totals.cost.toFixed(4)}`:'未计价']]){const cell=el('div','summary-cell');cell.append(el('div','summary-label',label),el('div','summary-value',value));summary.appendChild(cell)}target.appendChild(summary);
  const wrap=el('div','table-wrap');const table=el('table');const head=el('thead');const header=el('tr');for(const text of ['用户意图 / 分类说明','请求 / 模型调用','输入 / 输出 Tokens','总量 / 占比 / 单均','模型费用 · USD'])header.appendChild(el('th','',text));head.appendChild(header);const body=el('tbody');
  for(const item of items){const row=el('tr');const intent=el('td');intent.append(el('div','intent-name',item.label||item.intent||'未分类记录'),el('span','intent-code',item.intent||'unclassified'),el('div','intent-description',item.description||'历史分类记录'));
    const requests=el('td');requests.append(el('strong','',`${count(item.requests)} 次请求`),el('div','intent-description',`${count(item.llm_calls)} 次模型调用`));
    const tokens=el('td');tokens.append(el('div','',`${count(item.input_tokens)} 输入`),el('div','intent-description',`${count(item.output_tokens)} 输出`));
    const share=Math.max(0,Math.min(1,Number(item.token_share)||0));const total=el('td');total.append(el('strong','',count(item.total_tokens)),el('div','intent-description',`${(share*100).toFixed(1)}% · 单次平均 ${count(item.average_tokens)} Token`));const track=el('div','share-track');const fill=el('div','share-fill');fill.style.width=`${share*100}%`;track.appendChild(fill);total.appendChild(track);
    row.append(intent,requests,tokens,total,el('td','',item.cost===null||item.cost===undefined?'未计价':`$${Number(item.cost).toFixed(4)}`));body.appendChild(row);
  }
  table.append(head,body);wrap.appendChild(table);target.appendChild(wrap);
}
async function loadUsage(event){
  event?.preventDefault();const version=++usageLoadVersion;const button=byId('loadUsage');button.disabled=true;
  setStatus('usageStatus',event?'正在重跑真实观测报告，原报告保留…':'正在加载已生成的观测报告…');
  try{
    let path='/api/admin/cost-report';let options={};
    if(event){const from=new Date(byId('usageFrom').value);const to=new Date(byId('usageTo').value);if(!Number.isFinite(from.getTime())||!Number.isFinite(to.getTime())||to<=from||to-from>31*86400000)throw new Error('请选择有效时间范围，每次最多 31 天');path+=`?${new URLSearchParams({from:from.toISOString(),to:to.toISOString()})}`;options={method:'POST'}}
    const data=await api(path,options);if(version!==usageLoadVersion)return;
    if(data.status!=='ok'){byId('usageResults').replaceChildren(el('div','empty','尚未生成报告，选择时间范围后点击“重跑观测报告”。'));setStatus('usageStatus','查看页面不会自动查询 Langfuse');return}
    renderUsage(data.items||[],data);setStatus('usageStatus',`报告更新：${date(data.generated_at)} · 统计 ${date(data.range?.from)} → ${date(data.range?.to)} · 仅手动重跑更新`,'success');
  }catch(error){if(version===usageLoadVersion){if(!byId('usageResults').children.length)byId('usageResults').replaceChildren(el('div','empty','用量面板暂时不可用，其他管理功能仍可使用'));setStatus('usageStatus',`${error.message} · 已有报告保留`,'error')}}finally{if(version===usageLoadVersion)button.disabled=false}
}

byId('authForm').addEventListener('submit',event=>{event.preventDefault();void connect()});
byId('disconnectButton').addEventListener('click',disconnect);
byId('refreshReviews').addEventListener('click',()=>{if(adminToken)void loadReviews().catch(()=>{})});
byId('reviewList').addEventListener('click',event=>{const approve=event.target.closest('[data-approve-id]');if(approve){void openApproval(approve.dataset.approveId);return}const open=event.target.closest('[data-review-id]');const reject=event.target.closest('[data-reject-id]');if(reject){void rejectReview(reject.dataset.rejectId);return}if(open){if(String(selectedReviewId)===open.dataset.reviewId){selectedReviewId=null;detailLoadVersion++;renderReviews()}else void loadReviewDetail(open.dataset.reviewId)}});
byId('approvalContent').addEventListener('submit',event=>{void decideReview(event)});
byId('approvalContent').addEventListener('click',event=>{if(event.target.closest('[data-action="cancel"]'))closeApproval()});
byId('reviewDetail').addEventListener('click',event=>{if(event.target.closest('[data-action="reject"]')&&selectedReviewId!==null)void rejectReview(selectedReviewId)});
byId('reviewSearch').addEventListener('input',()=>{selectedReviewId=null;detailLoadVersion++;renderReviews()});
document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{reviewFilter=button.dataset.filter;selectedReviewId=null;detailLoadVersion++;renderFilters();if(adminToken)void loadReviews().catch(()=>{})}));
document.querySelectorAll('[role="tab"]').forEach(tab=>tab.addEventListener('click',()=>showTab(tab.dataset.tab)));
byId('refreshEvaluations').addEventListener('click',()=>{if(adminToken)void loadEvaluations()});
byId('runEvaluation').addEventListener('click',()=>{void runEvaluation()});
byId('usageForm').addEventListener('submit',event=>{void loadUsage(event)});
byId('usageTo').addEventListener('input',()=>{byId('usageTo').dataset.fixed='true'});
function metricEntries(metrics){
  const labels={dense:'纯向量',bm25:'纯关键词 BM25',hybrid:'混合检索',hybrid_rerank:'混合 + 重排'};
  const fields={recall_at_10:'召回率 Recall@10',mrr_at_10:'首条证据排序 MRR@10',faithfulness:'忠实度 Faithfulness',recall_at_k:'召回率 Recall@K',mrr:'首条证据排序 MRR'};
  const result=[];const strategies=metrics?.strategies;
  for(const [strategy,values] of Object.entries(strategies||{'指标':metrics||{}})){
    const scores=values?.overall||values;
    for(const [key,label] of Object.entries(fields)){const value=scores?.[key];if(typeof value==='number'&&Number.isFinite(value))result.push([`${labels[strategy]||strategy} · ${label}`,value])}
  }
  return result;
}
    function emptyTableRow(message){const row=el('tr');const cell=el('td','empty',message);cell.colSpan=4;row.appendChild(cell);return row}
    async function loadEvaluations(){setStatus('evaluationStatus','正在加载评估轮次…');const body=byId('evaluationRows');body.replaceChildren();try{const data=await api('/api/admin/evaluations?limit=100');const runs=Array.isArray(data.eval_runs)?data.eval_runs:[];if(!runs.length)body.appendChild(emptyTableRow('还没有已完成的评估轮次'));for(const run of runs){const row=el('tr');row.append(el('td','',date(run.created_at)),el('td','',run.triggered_by||'—'),el('td','',run.dataset_size??'—'));const cell=el('td');const metrics=el('div','metric-list');const entries=metricEntries(run.metrics);if(!entries.length)metrics.appendChild(el('span','','暂无可读指标'));for(const [label,value] of entries){const item=el('div','metric-item');item.append(el('span','',label),el('strong','',Number(value).toFixed(3)));metrics.appendChild(item)}cell.appendChild(metrics);row.appendChild(cell);body.appendChild(row)}setStatus('evaluationStatus',`${runs.length} 个已完成轮次`,runs.length?'success':'')}catch(error){body.appendChild(emptyTableRow('评估趋势暂时不可用'));setStatus('evaluationStatus',error.message,'error')}}
    async function runEvaluation(){const button=byId('runEvaluation');button.disabled=true;setStatus('evaluationStatus','正在提交评估任务…');try{const result=await api('/api/admin/evaluations',{method:'POST'});await loadEvaluations();setStatus('evaluationStatus',`评估任务已提交（任务 #${result.job_id}）`,'success')}catch(error){setStatus('evaluationStatus',error.message,'error')}finally{button.disabled=false}}

function closeApproval(){approvalLoadVersion++;approvalReviewId=null;byId('approvalDialog').close();byId('approvalContent').replaceChildren();setStatus('approvalStatus','')}
async function openApproval(id){
  const version=++approvalLoadVersion;approvalReviewId=id;byId('approvalQuestion').textContent='';setStatus('approvalStatus','正在加载 AI 草稿…');byId('approvalContent').replaceChildren();byId('approvalDialog').showModal();
  try{const review=await api(`/api/admin/reviews/${encodeURIComponent(id)}`);if(version!==approvalLoadVersion||String(approvalReviewId)!==String(id))return;if(review.review_status!=='待审')throw new Error('这条缺口已处理，请刷新队列');byId('approvalQuestion').textContent=review.normalized_question;renderApprovalForm(review);setStatus('approvalStatus','AI 独立生成的建议，仅为待审核草稿。请核实并修改后确认。')}
  catch(error){if(version===approvalLoadVersion)setStatus('approvalStatus',error.message,'error')}
}
async function loadHome(){
  const version=++homeLoadVersion;setStatus('homeStatus','正在读取知识运营概况…');
  try{const [knowledge,queue,report]=await Promise.all([api('/api/admin/knowledge?limit=1'),api('/api/admin/reviews?limit=1'),api('/api/admin/cost-report')]);if(version!==homeLoadVersion)return;const target=byId('homeStats');target.replaceChildren();for(const [label,value] of [['知识原文',knowledge.counts.total],['已建立索引',knowledge.counts.done],['飞轮待审缺口',queue.counts['待审']],['观测请求',report.summary?.requests??'—']]){const cell=el('div','summary-cell');cell.append(el('div','summary-label',label),el('div','summary-value',typeof value==='number'?count(value):value));target.appendChild(cell)}setStatus('homeStatus',`实时读取知识与队列 · 观测报告 ${report.generated_at?date(report.generated_at):'尚未生成'}`,'success')}
  catch(error){if(version===homeLoadVersion)setStatus('homeStatus',error.message,'error')}
}
async function loadKnowledge(){
  const version=++knowledgeLoadVersion;setStatus('knowledgeStatus','正在加载知识原文…');
  try{const params=new URLSearchParams({limit:'20',offset:String(knowledgeOffset),q:byId('knowledgeSearch').value.trim()});if(byId('knowledgeCategory').value)params.set('category',byId('knowledgeCategory').value);const data=await api(`/api/admin/knowledge?${params}`);if(version!==knowledgeLoadVersion)return;
    const category=byId('knowledgeCategory');const selected=category.value;category.replaceChildren();const all=el('option','','全部分类');all.value='';category.appendChild(all);for(const value of data.categories||[]){const option=el('option','',value);option.value=value;category.appendChild(option)}category.value=selected;
    const list=byId('knowledgeList');list.replaceChildren();for(const row of data.items||[]){const item=el('details','knowledge-card');const title=el('summary');const state=el('span',`badge ${row.vectorize_status==='done'?'approved':''}`,row.vectorize_status==='done'?'可检索':'等待索引');title.append(el('span','knowledge-category',row.category),el('strong','',row.questions),state);const body=el('div','knowledge-body');body.append(el('div','source-meta',`知识 #${row.id} · ${row.section_path||'人工 FAQ'} · ${row.content_type||'未分类类型'}`),el('div','knowledge-answer',row.answer));item.append(title,body);list.appendChild(item)}if(!data.items?.length)list.appendChild(el('div','empty','没有匹配知识，可调整筛选或录入新知识。'));
    byId('knowledgePage').textContent=`${data.total?Math.floor(knowledgeOffset/20)+1:0} / ${Math.ceil(data.total/20)} 页 · ${count(data.total)} 条`;byId('knowledgePrev').disabled=knowledgeOffset===0;byId('knowledgeNext').disabled=knowledgeOffset+20>=data.total;setStatus('knowledgeStatus',`共 ${count(data.counts.total)} 条原文 · ${count(data.counts.done)} 条可检索 · ${count(data.counts.pending)} 条待索引`,'success');
  }catch(error){if(version===knowledgeLoadVersion)setStatus('knowledgeStatus',error.message,'error')}
}
async function saveKnowledge(event){
  event.preventDefault();const button=byId('saveKnowledge');if(button.disabled)return;const form=byId('knowledgeForm');const payload=Object.fromEntries(['category','questions','answer'].map(key=>[key,form.elements[key].value.trim()]));if(Object.values(payload).some(value=>!value)){setStatus('knowledgeSaveStatus','分类、问题、答案均不能为空','warning');return}button.disabled=true;setStatus('knowledgeSaveStatus','正在保存权威原文并创建索引任务…');
  try{const result=await api('/api/admin/knowledge',{method:'POST',body:JSON.stringify(payload)});byId('knowledgeDialog').close();knowledgeOffset=0;await loadKnowledge();setStatus('knowledgeStatus',result.duplicate?`内容已存在，复用知识 #${result.chunk_id}，未重复入库`:`知识 #${result.chunk_id} 已保存，后台正在建立索引`,'success')}
  catch(error){setStatus('knowledgeSaveStatus',error.message,'error')}finally{button.disabled=false}
}
async function loadQuality(){
  const credential=adminToken;try{const [data,config]=await Promise.all([api('/api/admin/evaluations?limit=2'),api('/api/admin/confidence-config')]);if(!adminToken||credential!==adminToken)return;const target=byId('qualityOverview');target.replaceChildren();target.append(el('h3','','质量趋势与证据闸：两件事，分别看'));
    const runs=data.eval_runs||[];const card=el('div','guide-card');card.append(el('h4','','最近两轮评估对比'),el('p','help','Recall@K 看能否找全标准证据；MRR 看正确证据排多前；Faithfulness 看回答是否忠于证据。数值越高越好，跨评估集或策略不可直接比较。'));
    if(runs.length<2)card.appendChild(el('p','','不足两轮已完成评估，请在 RAG 评估页运行。'));else{const earlier=new Map(metricEntries(runs[1].metrics));card.appendChild(el('p','help',`${date(runs[1].created_at)} → ${date(runs[0].created_at)} · 题数 ${runs[1].dataset_size} → ${runs[0].dataset_size}`));for(const [label,value] of metricEntries(runs[0].metrics)){const previous=earlier.get(label);if(previous===undefined)continue;const diff=value-previous;const row=el('div','metric-item');row.append(el('span','',label),el('strong',diff<0?'metric-down':'metric-up',`${previous.toFixed(3)} → ${value.toFixed(3)} (${diff>=0?'+':''}${diff.toFixed(3)})`));card.appendChild(row)}}
    const gate=el('div','guide-card');gate.append(el('h4','','当前生效的置信度阈值'),el('p','help','相关性分不是正确概率。这道闸只拦知识类问题，检索器最低分与后续证据覆盖检查分别生效。阈值用于拦截，评估指标用于验证效果。'));
    const labels={rerank_min_score:'检索器最低精排分',top1_min_score:'证据 Top1 最低分',min_evidence_count:'有效证据数',min_score_margin:'Top1 / Top2 最低分差'};for(const [key,value] of Object.entries(config.current||{})){const row=el('div','metric-item');row.append(el('span','',labels[key]||key),el('strong','',key==='min_evidence_count'?String(value):Number(value).toPrecision(5)));gate.appendChild(row)}gate.appendChild(el('p','help',`校准来源：${config.source} · ${config.calibration?.case_count??'未知'} 题。配置变动需重跑评估，不能把历史校准值当作当前实时准确率。`));target.append(card,gate);
  }catch(error){if(credential===adminToken)byId('qualityOverview').replaceChildren(el('p','help',`质量概览暂不可用：${error.message}`))}
}
byId('closeApproval').addEventListener('click',closeApproval);
byId('approvalDialog').addEventListener('cancel',event=>{event.preventDefault();closeApproval()});
byId('newKnowledge').addEventListener('click',()=>{byId('knowledgeForm').reset();setStatus('knowledgeSaveStatus','');byId('knowledgeDialog').showModal()});
byId('closeKnowledge').addEventListener('click',()=>byId('knowledgeDialog').close());
byId('cancelKnowledge').addEventListener('click',()=>byId('knowledgeDialog').close());
byId('knowledgeForm').addEventListener('submit',event=>{void saveKnowledge(event)});
byId('knowledgeSearchForm').addEventListener('submit',event=>{event.preventDefault();knowledgeOffset=0;void loadKnowledge()});
byId('knowledgePrev').addEventListener('click',()=>{knowledgeOffset=Math.max(0,knowledgeOffset-20);void loadKnowledge()});
byId('knowledgeNext').addEventListener('click',()=>{knowledgeOffset+=20;void loadKnowledge()});
byId('refreshHome').addEventListener('click',()=>{if(adminToken)void loadHome()});
document.querySelectorAll('[data-go]').forEach(button=>button.addEventListener('click',()=>showTab(button.dataset.go)));
initDates();
