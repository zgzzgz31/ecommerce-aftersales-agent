import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

function setup(){
  const document={createElement:tag=>node(tag),createTextNode:text=>node('#text',text)};
  function node(tag,text=''){return {tag,children:[],textContent:text,append(...items){this.children.push(...items)},appendChild(item){this.children.push(item)},replaceChildren(...items){this.children=items}}}
  const context=vm.createContext({document,window:{}});
  vm.runInContext(fs.readFileSync(new URL('../../static/chat-formatting.js',import.meta.url),'utf8'),context);
  return {render:context.window.ChatFormatting.render,root:document.createElement('div')};
}
const tags=(item)=>[item.tag,...item.children.flatMap(tags)];
const text=(item)=>item.textContent+item.children.map(text).join('');

test('answers render key conclusions and separate bullet points without losing citations',()=>{
  const {render,root}=setup();
  render(root,'电子产品提供 **1年保修**。[1]\n\n- **日用品**：30天质量问题可退换。[2]\n- 保留购买凭证。');
  assert.deepEqual(tags(root).filter(t=>['p','strong','ul','li'].includes(t)),['p','strong','ul','li','strong','li']);
  assert.ok(text(root).includes('1年保修'));
  assert.ok(text(root).includes('[1]'));
});

test('formatting preserves literal HTML instead of interpreting model content',()=>{
  const {render,root}=setup();const payload='<img src=x onerror=alert(1)> **重点**';
  render(root,payload);
  assert.ok(text(root).includes('<img src=x onerror=alert(1)>'));
  assert.ok(!tags(root).includes('img'));
  render(root,'1. 提交申请\n2. 等待审核');
  assert.deepEqual(tags(root).filter(t=>['ol','li'].includes(t)),['ol','li','li']);
});
