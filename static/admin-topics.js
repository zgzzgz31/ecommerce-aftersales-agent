'use strict';

window.createAdminTopics = function createAdminTopics({api, byId, el, setStatus, date, count, isConnected, isActive}) {
  const pageSize = 20;
  let generation = 0;
  let requestGeneration = 0;
  let taxonomy = null;
  let summary = null;
  let label = '';
  let offset = 0;

  const current = version => version === generation && isConnected() && isActive();
  const stat = (title, value) => {
    const cell = el('div', 'topic-stat');
    cell.append(el('span', 'summary-label', title), el('strong', 'summary-value', count(value)));
    return cell;
  };

  function renderSummary() {
    const stats = byId('topicStats');
    stats.replaceChildren(
      stat('原始问题', summary.total_questions),
      stat('已分类问题', summary.classified_questions),
      stat('未分类问题', summary.pending_questions),
      stat('标签分配次数', summary.label_assignments),
    );
    const state = !summary.enabled ? '分类任务未启用' : summary.service_ready ? '模型已就绪' : '模型尚未就绪';
    const model = summary.active_model_id || '尚无已生效模型';
    const latest = summary.last_classified_at ? date(summary.last_classified_at) : '尚无分类记录';
    const job = summary.active_job ? ` · 任务 #${summary.active_job.job_id} ${summary.active_job.status}` : '';
    const failure = summary.latest_error ? ` · 最近失败任务 #${summary.latest_error.job_id}: ${summary.latest_error.error}` : '';
    byId('topicMeta').textContent = `${state} · 已生效模型：${model} · 最近分类：${latest}${job}${failure}`;
    byId('topicRunBatch').disabled = !summary.service_ready || summary.pending_questions === 0 || !!summary.active_job;
    byId('topicReclassify').disabled = !summary.service_ready || !summary.target_model_id ||
      summary.target_model_id === summary.active_model_id || !!summary.active_job;

    const authority = new Map(taxonomy.labels.map((name, index) => [name, index]));
    const counts = new Map((summary.counts || []).map(item => [item.label, Number(item.count) || 0]));
    const names = [...taxonomy.labels].sort((a, b) => (counts.get(b) || 0) - (counts.get(a) || 0) || authority.get(a) - authority.get(b));
    const largest = Math.max(1, ...names.map(name => counts.get(name) || 0));
    const chart = byId('topicBars');
    chart.replaceChildren();
    for (const name of names) {
      const value = counts.get(name) || 0;
      const button = el('button', 'topic-bar');
      button.type = 'button';
      button.dataset.label = name;
      button.setAttribute('aria-pressed', String(name === label));
      button.setAttribute('aria-label', `${name}，${value} 道问题，查看原话`);
      const nameNode = el('span', 'topic-bar-name', name);
      const track = el('span', 'topic-bar-track');
      const fill = el('span', 'topic-bar-fill');
      fill.style.width = `${100 * value / largest}%`;
      track.append(fill);
      button.append(nameNode, track, el('strong', 'topic-bar-count', count(value)));
      button.addEventListener('click', () => selectLabel(name));
      chart.append(button);
    }
    byId('topicClearFilter').hidden = !label;
  }

  function renderQuestions(data) {
    const list = byId('topicQuestions');
    list.replaceChildren();
    const items = Array.isArray(data.items) ? data.items : [];
    for (const item of items) {
      const row = el('article', 'topic-question');
      row.append(el('p', 'topic-raw', item.raw_question));
      const tags = el('div', 'topic-tags');
      for (const name of item.labels || []) tags.append(el('span', 'badge', name));
      row.append(tags);
      const meta = el('div', 'row-meta');
      meta.append(el('span', '', `#${item.question_id}`),
        el('span', '', `来源：${item.source || '未知'}`),
        el('span', '', `分类时间：${date(item.classified_at)}`));
      if (item.matched_review_id != null) meta.append(el('span', '', `关联审核 #${item.matched_review_id}`));
      row.append(meta);
      list.append(row);
    }
    if (!items.length) list.append(el('div', 'empty', label ? '该主题暂无已分类原话' : '暂无已分类原话'));
    const first = data.total ? offset + 1 : 0;
    const last = Math.min(offset + items.length, data.total);
    byId('topicPage').textContent = `${first}-${last} / ${count(data.total)}`;
    byId('topicPrev').disabled = offset === 0;
    byId('topicNext').disabled = offset + pageSize >= data.total;
    setStatus('topicQuestionStatus', label ? `${label} · ${count(data.total)} 道已分类问题` : `全部已分类问题 · ${count(data.total)} 道`);
  }

  async function loadQuestions() {
    const version = generation;
    const request = ++requestGeneration;
    byId('topicQuestions').replaceChildren();
    setStatus('topicQuestionStatus', '正在加载原始问题…');
    try {
      const data = await api(`/api/admin/topics/questions?label=${encodeURIComponent(label)}&limit=${pageSize}&offset=${offset}`);
      if (!current(version) || request !== requestGeneration) return;
      renderQuestions(data);
    } catch (error) {
      if (!current(version) || request !== requestGeneration) return;
      byId('topicQuestions').replaceChildren(el('div', 'empty', '原始问题暂不可用，请重试'));
      setStatus('topicQuestionStatus', error.message, 'error');
    }
  }

  async function refresh() {
    const version = ++generation;
    ++requestGeneration;
    setStatus('topicStatus', '正在加载主题分布…');
    try {
      const [nextTaxonomy, nextSummary] = await Promise.all([
        api('/api/admin/topic-taxonomy'), api('/api/admin/topics'),
      ]);
      if (!current(version)) return;
      taxonomy = nextTaxonomy;
      summary = nextSummary;
      renderSummary();
      setStatus('topicStatus', `已更新 · ${taxonomy.version}`);
      void loadQuestions();
    } catch (error) {
      if (!current(version)) return;
      setStatus('topicStatus', `主题分布暂不可用，请重试：${error.message}`, 'error');
    }
  }

  function selectLabel(nextLabel) {
    if (!isConnected() || !isActive() || !taxonomy) return;
    label = nextLabel;
    offset = 0;
    renderSummary();
    void loadQuestions();
  }

  async function runJob(path, body) {
    const version = generation;
    setStatus('topicStatus', '正在提交分类任务…');
    try {
      const result = await api(path, {method: 'POST', body: JSON.stringify(body)});
      if (!current(version)) return;
      setStatus('topicStatus', `任务 #${result.job_id} 已入队`, 'success');
      void refresh();
    } catch (error) {
      if (current(version)) setStatus('topicStatus', error.message, 'error');
    }
  }

  byId('topicRefresh').addEventListener('click', () => { if (isConnected()) void refresh(); });
  byId('topicClearFilter').addEventListener('click', () => selectLabel(''));
  byId('topicPrev').addEventListener('click', () => { offset = Math.max(0, offset - pageSize); void loadQuestions(); });
  byId('topicNext').addEventListener('click', () => { offset += pageSize; void loadQuestions(); });
  byId('topicRunBatch').addEventListener('click', () => void runJob('/api/admin/topics/jobs', {force: true}));
  byId('topicReclassify').addEventListener('click', () => {
    if (summary?.target_model_id && window.confirm('将全部原始问题提交重新分类任务？'))
      void runJob('/api/admin/topics/reclassify', {model_id: summary.target_model_id});
  });

  return {
    show: () => void refresh(),
    leave: () => { ++generation; ++requestGeneration; },
    disconnect: () => {
      ++generation;
      ++requestGeneration;
      taxonomy = null;
      summary = null;
      label = '';
      offset = 0;
      for (const id of ['topicStats', 'topicBars', 'topicQuestions']) byId(id).replaceChildren();
      byId('topicMeta').textContent = '';
      byId('topicPage').textContent = '';
      byId('topicClearFilter').hidden = true;
      byId('topicRunBatch').disabled = true;
      byId('topicReclassify').disabled = true;
      setStatus('topicStatus', '连接管理员令牌后加载');
      setStatus('topicQuestionStatus', '');
    },
  };
};
