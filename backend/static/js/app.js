/* Agentic RAG 前端逻辑（纯原生 JS，无依赖） */
(function () {
  'use strict';

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // ── 通用工具 ──────────────────────────────────────────
  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function fmtTime(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    return isNaN(d) ? '—' : d.toLocaleString('zh-CN', { hour12: false });
  }

  // ── JWT 登录态 ──────────────────────────────────────────
  // sessionStorage（而非 localStorage）：降低存储型 XSS 的令牌窃取后果——
  // 关标签页即失效，且不会长期驻留磁盘
  const TOKEN_KEY = 'agentic_rag_token';

  function getToken() {
    try { return sessionStorage.getItem(TOKEN_KEY) || ''; } catch (e) { return ''; }
  }
  function setToken(t) {
    try {
      if (t) sessionStorage.setItem(TOKEN_KEY, t);
      else sessionStorage.removeItem(TOKEN_KEY);
    } catch (e) { /* 存储不可用时忽略 */ }
  }
  function authHeaders(extra) {
    const h = Object.assign({}, extra || {});
    const t = getToken();
    if (t) h['Authorization'] = 'Bearer ' + t;
    return h;
  }

  // 401 统一处理：清掉失效令牌、清空当前会话对话与进行中的流式请求，
  // 刷新登录态并弹登录框（不清 token 会停在“已登录却反复弹窗”的矛盾状态）
  function handleUnauthorized() {
    setToken('');
    clearConversationState('auth');
    refreshLoginStatus();
    showLoginModal();
  }

  // 统一 fetch 封装：JSON 解析 + 错误提示（自动带 Bearer Token，401 时弹登录）
  async function api(path, opts = {}) {
    const cfg = Object.assign({ headers: authHeaders() }, opts);
    if (cfg.body && !(cfg.body instanceof FormData) && typeof cfg.body === 'object') {
      cfg.body = JSON.stringify(cfg.body);
      cfg.headers['Content-Type'] = 'application/json';
    }
    let resp;
    try {
      resp = await fetch(path, cfg);
    } catch (e) {
      throw new Error('网络错误，请确认后端已启动');
    }
    if (!resp.ok) {
      if (resp.status === 401) { handleUnauthorized(); }
      let msg = '请求失败 (' + resp.status + ')';
      try {
        const j = await resp.json();
        msg = j.detail || j.message || msg;
      } catch (e) { /* ignore */ }
      throw new Error(msg);
    }
    const ct = resp.headers.get('content-type') || '';
    return ct.includes('application/json') ? resp.json() : resp.text();
  }

  // ── 视图切换 ──────────────────────────────────────────
  const NAV_VIEWS = {
    search: null, kb: loadDocs, report: loadReports, dashboard: loadDashboard,
  };
  function switchView(name) {
    $$('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
    $$('.view').forEach((v) => v.classList.toggle('active', v.id === 'view-' + name));
    const loader = NAV_VIEWS[name];
    if (loader) loader();
  }
  $$('.nav-item').forEach((b) => b.addEventListener('click', () => switchView(b.dataset.view)));

  // ── 智能搜索（SSE 流式）───────────────────────────────
  const STAGE_LABEL = {
    planning: '规划子查询…',
    planned: '子查询规划完成',
    retrieval: '检索中…',
    retrieved: '检索完成',
    critic: '审查信息充分性…',
    critiqued: '审查完成',
    synthesizing: '生成答案中…',
  };
  // 多轮对话状态：每轮完整记录（问题/答案/引用/置信度/耗时/反馈），localStorage 持久化
  const MAX_HISTORY_TURNS = 4;   // 带给后端做指代消解的历史轮数上限
  const MAX_HISTORY_CHARS = 2000; // 与后端 ChatMessage.content 的 max_length 对齐
  const STORAGE_KEY = 'agentic_rag_chat_v1';
  let turns = [];                // [{id, question, answer, citations, confidence, latency, queryLogId, feedback, agentic}]
  let currentTurnId = null;      // 正在流式渲染的 turn id
  let activeStream = null;       // 进行中的 SSE：{ controller, reason, aborted, turnId }

  // Agent 流程节点图：stage → 节点 + 状态
  const NODE_BY_STAGE = {
    planning: 'planner', planned: 'planner',
    retrieval: 'retrieval', retrieved: 'retrieval',
    critic: 'critic', critiqued: 'critic',
    synthesizing: 'synthesizer',
  };
  const DONE_STAGES = { planned: 1, retrieved: 1, critiqued: 1 };

  function setNodeState(node, state) {
    const el = document.querySelector('.flow-node[data-node="' + node + '"]');
    if (!el) return;
    el.classList.remove('active', 'done');
    if (state) el.classList.add(state);
  }

  function resetFlow() {
    $$('.flow-node').forEach((el) => el.classList.remove('active', 'done'));
    const round = $('#critic-round');
    if (round) round.textContent = '';
  }

  function resetTrace() {
    $('#trace-stage').textContent = '等待检索';
    $('#trace-subqueries').textContent = '—';
    $('#trace-iterations').textContent = '—';
    $('#trace-latency').textContent = '—';
    $('#trace-confidence').textContent = '—';
    resetFlow();
  }

  function currentTurnWrap() {
    return document.querySelector('.chat-turn[data-turn-id="' + currentTurnId + '"]');
  }
  function currentTurnBody() {
    const wrap = currentTurnWrap();
    return wrap ? wrap.querySelector('.msg-assistant .msg-body') : null;
  }

  function handleStreamEvent(event, data) {
    const turn = turns.find((t) => t.id === currentTurnId);
    if (!turn) return;

    if (event === 'retrieval') {
      // trace 面板：展示最近一轮的 Agent 流程可视化
      const stage = data.stage || 'retrieval';
      $('#trace-stage').textContent = STAGE_LABEL[stage] || stage;
      if (Array.isArray(data.sub_queries)) {
        $('#trace-subqueries').textContent = data.sub_queries.length;
      } else if (typeof data.total_sub_queries === 'number') {
        $('#trace-subqueries').textContent = data.total_sub_queries;
      }
      if (typeof data.iterations === 'number') {
        $('#trace-iterations').textContent = data.iterations;
      }
      if (typeof data.chunks_retrieved === 'number') {
        $('#trace-stage').textContent = STAGE_LABEL[stage] + '（已取 ' + data.chunks_retrieved + ' 片段）';
      }
      const node = NODE_BY_STAGE[stage];
      if (node) setNodeState(node, DONE_STAGES[stage] ? 'done' : 'active');
      if (typeof data.iterations === 'number') {
        const round = $('#critic-round');
        if (round) round.textContent = data.iterations + '/3';
      }
    } else if (event === 'token') {
      // 流式期用纯文本追加，避免 markdown 半成品抖动
      turn.answer += String(data);
      const body = currentTurnBody();
      if (body) { body.classList.add('streaming'); body.textContent = turn.answer; }
    } else if (event === 'citations') {
      turn.citations = Array.isArray(data) ? data : [];
    } else if (event === 'done') {
      setNodeState('synthesizer', 'done');
      if (typeof data.answer === 'string' && data.answer) turn.answer = data.answer;
      turn.error = null;
      turn.interrupted = false;
      turn.stopped = false;
      if (typeof data.confidence_score === 'number') turn.confidence = data.confidence_score;
      if (typeof data.latency_ms === 'number') turn.latency = data.latency_ms;
      turn.queryLogId = data.query_log_id;
      if (typeof data.confidence_score === 'number') {
        $('#trace-confidence').textContent = (data.confidence_score * 100).toFixed(0) + '%';
      }
      if (typeof data.latency_ms === 'number') {
        $('#trace-latency').textContent = (data.latency_ms / 1000).toFixed(1) + 's';
      }
      if (typeof data.trace === 'object' && data.trace) {
        if (Array.isArray(data.trace.sub_queries)) $('#trace-subqueries').textContent = data.trace.sub_queries.length;
        if (typeof data.trace.iterations === 'number') $('#trace-iterations').textContent = data.trace.iterations;
      }
      finalizeTurn(turn);
      currentTurnId = null;
      enableSearch(true);
    } else if (event === 'error') {
      // 保留错误态：answer 置空，交给 finalizeTurn/renderTurn 统一渲染，
      // 这样刷新页面从 localStorage 恢复时也不会退回「思考中…」或半截答案。
      turn.answer = '';
      turn.error = data.message || '未知错误';
      turn.interrupted = false;
      turn.stopped = false;
      finalizeTurn(turn);
      currentTurnId = null;
      enableSearch(true);
    }
  }

  function abortActiveStream(reason) {
    if (!activeStream) return;
    activeStream.reason = reason || 'user';
    activeStream.aborted = true;
    try { activeStream.controller.abort(); } catch (e) { /* 已结束 */ }
  }

  // 登出 / 401 / 清空对话共用：中止流、清内存与存储、DOM 回到占位提示、重置 trace。
  // 只删本应用的对话键，不碰其他 localStorage 数据。
  function clearConversationState(reason) {
    abortActiveStream(reason || 'clear');
    turns = [];
    currentTurnId = null;
    try { localStorage.removeItem(STORAGE_KEY); } catch (e) { /* 存储不可用时忽略 */ }
    showChatPlaceholder();
    resetTrace();
    enableSearch(true);
  }

  function saveTurns() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(turns)); } catch (e) { /* 存储满时忽略 */ }
  }
  function loadTurns() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      turns = raw ? (JSON.parse(raw) || []) : [];
    } catch (e) { turns = []; }
  }

  function enableSearch(on) {
    const btn = $('#search-btn');
    if (btn) {
      btn.disabled = !on;
      btn.textContent = on ? '发送' : '生成中…';
    }
    const stop = $('#stop-btn');
    if (stop) {
      stop.hidden = on;
      stop.disabled = on;
    }
  }

  // 助手气泡内容：错误态优先；中断保留已输出内容并附明确重试提示；停止不报错。
  function assistantBodyHtml(turn) {
    if (turn.error) {
      return '<span class="msg-error">出错了：' + esc(turn.error) + '</span>';
    }
    if (turn.answer) {
      let html = renderMarkdown(turn.answer);
      if (turn.interrupted) {
        html += '<div class="msg-interrupted">连接中断，回答可能不完整，请重新发送问题重试。</div>';
      } else if (turn.stopped) {
        html += '<div class="msg-stopped">已停止生成</div>';
      }
      return html;
    }
    if (turn.interrupted) return '<span class="msg-error">连接中断，请稍后重试</span>';
    if (turn.stopped) return '<span class="msg-typing">已停止生成</span>';
    return '<span class="msg-typing">思考中…</span>';
  }

  // ── 对话消息渲染 ────────────────────────────────
  function showChatPlaceholder() {
    $('#chat-container').innerHTML =
      '<div class="chat-placeholder">' +
        '<div class="chat-placeholder-title">开始多轮对话</div>' +
        '<div class="chat-placeholder-desc">支持上下文追问与指代消解——先问「什么是 RRF 混合检索」，再追问「它和 BM25 是什么关系？」试试。</div>' +
      '</div>';
  }
  function hideChatPlaceholder() {
    const ph = $('#chat-container .chat-placeholder');
    if (ph) ph.remove();
  }
  function scrollToBottom() {
    const c = $('#chat-container');
    c.scrollTop = c.scrollHeight;
  }

  function buildCitationCard(c) {
    const card = document.createElement('div');
    card.className = 'citation-card';
    const title = document.createElement('div');
    title.className = 'cite-title';
    title.textContent = '《' + (c.document_title || '未知来源') + '》' + (c.section ? ' · ' + c.section : '');
    card.appendChild(title);

    // F20：定位信息（页码 / 片段序号）。旧 localStorage 历史缺字段时整行不渲染。
    const locParts = [];
    if (typeof c.page_num === 'number' && isFinite(c.page_num)) locParts.push('第 ' + c.page_num + ' 页');
    if (typeof c.chunk_index === 'number' && isFinite(c.chunk_index)) locParts.push('片段 #' + c.chunk_index);
    if (locParts.length) {
      const loc = document.createElement('div');
      loc.className = 'cite-loc';
      loc.textContent = locParts.join(' · ');
      card.appendChild(loc);
    }

    const snip = document.createElement('div');
    snip.className = 'cite-snippet';
    snip.textContent = c.content_snippet || '';
    card.appendChild(snip);

    // F20：可展开的被引原文，供人工核对（chunk_content 上限 2000 字）。
    // 全程 textContent 写入，不做任何 HTML 字符串拼接。
    if (typeof c.chunk_content === 'string' && c.chunk_content) {
      const details = document.createElement('details');
      details.className = 'cite-original';
      const summary = document.createElement('summary');
      summary.textContent = '查看被引原文';
      const body = document.createElement('div');
      body.className = 'cite-original-body';
      body.textContent = c.chunk_content;
      details.appendChild(summary);
      details.appendChild(body);
      card.appendChild(details);
    }
    return card;
  }

  // 渲染一轮完整对话（骨架 + 已完成数据填充）
  function renderTurn(turn) {
    const container = $('#chat-container');
    const wrap = document.createElement('div');
    wrap.className = 'chat-turn';
    wrap.dataset.turnId = turn.id;

    // 用户气泡
    const userMsg = document.createElement('div');
    userMsg.className = 'msg msg-user';
    userMsg.textContent = turn.question;
    wrap.appendChild(userMsg);

    // 助手气泡
    const asst = document.createElement('div');
    asst.className = 'msg msg-assistant';

    const body = document.createElement('div');
    body.className = 'msg-body markdown-body';
    body.innerHTML = assistantBodyHtml(turn);
    asst.appendChild(body);

    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    asst.appendChild(meta);

    const cites = document.createElement('div');
    cites.className = 'msg-citations';
    asst.appendChild(cites);

    const fb = document.createElement('div');
    fb.className = 'msg-feedback';
    asst.appendChild(fb);

    wrap.appendChild(asst);
    container.appendChild(wrap);

    updateTurnMeta(turn, wrap);
    renderTurnCitations(turn, wrap);
    attachTurnFeedback(turn, wrap);
    scrollToBottom();
    return wrap;
  }

  function updateTurnMeta(turn, wrap) {
    const meta = wrap.querySelector('.msg-meta');
    const conf = turn.confidence != null ? (turn.confidence * 100).toFixed(0) + '%' : '—';
    const lat = turn.latency != null ? (turn.latency / 1000).toFixed(1) + 's' : '';
    const mode = turn.agentic ? 'Agentic 多步检索' : '单轮混合检索';
    let html = '<span class="msg-mode">' + mode + '</span>' +
      '<span>置信度 <b>' + conf + '</b></span>';
    if (lat) html += '<span>耗时 <b>' + lat + '</b></span>';
    meta.innerHTML = html;
  }

  function renderTurnCitations(turn, wrap) {
    const cites = wrap.querySelector('.msg-citations');
    cites.innerHTML = '';
    (turn.citations || []).forEach((c) => cites.appendChild(buildCitationCard(c)));
  }

  function attachTurnFeedback(turn, wrap) {
    const fb = wrap.querySelector('.msg-feedback');
    fb.innerHTML = '';
    const hb = document.createElement('button');
    hb.className = 'btn-feedback' + (turn.feedback === 'helpful' ? ' active' : '');
    hb.textContent = '👍 有帮助';
    const nb = document.createElement('button');
    nb.className = 'btn-feedback' + (turn.feedback === 'not_helpful' ? ' active' : '');
    nb.textContent = '👎 没帮助';
    const result = document.createElement('span');
    result.className = 'feedback-result';

    if (turn.queryLogId != null) {
      hb.addEventListener('click', () => sendTurnFeedback(turn, 'helpful', hb, nb, result));
      nb.addEventListener('click', () => sendTurnFeedback(turn, 'not_helpful', hb, nb, result));
    } else {
      hb.disabled = true;
      nb.disabled = true;
    }
    fb.appendChild(hb);
    fb.appendChild(nb);
    fb.appendChild(result);
  }

  // 流式结束后：补全 meta / 引用 / 反馈交互，并持久化
  function finalizeTurn(turn) {
    const wrap = currentTurnWrap();
    if (wrap) {
      const body = wrap.querySelector('.msg-assistant .msg-body');
      if (body) {
        body.classList.remove('streaming');
        // 错误态优先：不允许用 turn.answer（可能是空串或半截 token）覆盖错误提示
        body.innerHTML = assistantBodyHtml(turn);
      }
      updateTurnMeta(turn, wrap);
      renderTurnCitations(turn, wrap);
      attachTurnFeedback(turn, wrap);
    }
    saveTurns();
  }

  // 组装带历史的多轮检索请求（不含当前正在提问的轮次）
  function buildHistory() {
    const hist = [];
    const past = turns.slice(0, -1).slice(-MAX_HISTORY_TURNS);
    for (const t of past) {
      // 后端 ChatMessage.content 上限 2000 字：超长答案必须先裁掉，
      // 否则多轮请求会 422（答案越长越容易触发）。
      hist.push({ role: 'user', content: String(t.question || '').slice(0, MAX_HISTORY_CHARS) });
      if (t.answer) {
        hist.push({ role: 'assistant', content: String(t.answer).slice(0, MAX_HISTORY_CHARS) });
      }
    }
    return hist;
  }

  class StreamInterruptedError extends Error {
    constructor(message) {
      super(message || '连接中断，回答未完成，请重试');
      this.name = 'StreamInterruptedError';
    }
  }

  class HttpStatusError extends Error {
    constructor(status, message) {
      super(message || ('请求失败 (' + status + ')'));
      this.name = 'HttpStatusError';
      this.status = status;
    }
  }

  async function runSearch() {
    if (activeStream) return; // 并发发送防护：已有流进行中不启动第二个
    const question = $('#search-input').value.trim();
    if (!question) return;
    const useAgentic = $('#agentic-toggle').checked;

    hideChatPlaceholder();

    const turn = {
      id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      question: question,
      answer: '',
      citations: [],
      confidence: null,
      latency: null,
      queryLogId: null,
      feedback: null,
      agentic: useAgentic,
      stopped: false,
      interrupted: false,
    };
    turns.push(turn);
    currentTurnId = turn.id;

    renderTurn(turn);
    resetTrace();
    enableSearch(false);
    $('#search-input').value = '';

    const payload = {
      question: question, top_k: 5, use_agentic: useAgentic, history: buildHistory(),
    };
    await executeStream(turn, payload);
  }

  function resetTurnForRetry(turn) {
    turn.answer = '';
    turn.citations = [];
    turn.error = null;
    turn.interrupted = false;
    turn.stopped = false;
    const wrap = currentTurnWrap();
    if (wrap) {
      const body = wrap.querySelector('.msg-assistant .msg-body');
      if (body) {
        body.classList.remove('streaming');
        body.innerHTML = '<span class="msg-typing">连接中断，正在自动重试…</span>';
      }
    }
  }

  async function executeStream(turn, payload) {
    let retried = false;
    while (true) {
      const stream = {
        controller: new AbortController(),
        reason: null,
        aborted: false,
        turnId: turn.id,
      };
      activeStream = stream;
      enableSearch(false);
      try {
        await streamSSE('/api/search/chat/stream', payload, (event, data) => {
          if (!stream.aborted) handleStreamEvent(event, data);
        }, stream.controller.signal);
        if (activeStream === stream) activeStream = null;
        if (currentTurnId === turn.id) currentTurnId = null;
        enableSearch(true);
        return;
      } catch (e) {
        if (activeStream === stream) activeStream = null;
        if (e && e.name === 'AbortError') {
          // 登出/401/清空已自行清理并恢复 UI；主动停止只收尾当前轮，不报模型错误。
          if (stream.reason === 'logout' || stream.reason === 'clear' || stream.reason === 'auth') {
            return;
          }
          if (currentTurnId === turn.id) {
            turn.stopped = true;
            turn.interrupted = false;
            turn.error = null;
            finalizeTurn(turn);
            currentTurnId = null;
          }
          enableSearch(true);
          return;
        }
        if (stream.aborted) return; // 清理流程已 abort 该流，忽略后续异常
        if (e && e.name === 'HttpStatusError') {
          // 401 已由 streamSSE 走统一清理；429 等直接展示后端 detail，不自动重试
          if (currentTurnId === turn.id) {
            turn.answer = '';
            turn.error = e.message;
            turn.interrupted = false;
            turn.stopped = false;
            finalizeTurn(turn);
            currentTurnId = null;
            resetTrace();
          }
          enableSearch(true);
          return;
        }

        // 流提前结束/网络异常：首 token 前最多自动重试一次；已有输出则不重试。
        const hasOutput = Boolean(turn.answer) ||
          (Array.isArray(turn.citations) && turn.citations.length > 0);
        if (!hasOutput && !retried) {
          retried = true;
          resetTurnForRetry(turn);
          continue;
        }
        if (hasOutput) {
          turn.interrupted = true;
          turn.error = null;
          if (currentTurnId === turn.id) {
            finalizeTurn(turn);
            currentTurnId = null;
          }
        } else {
          turn.answer = '';
          turn.error = (e && e.message) || '连接中断，请稍后重试';
          turn.interrupted = false;
          if (currentTurnId === turn.id) {
            finalizeTurn(turn);
            currentTurnId = null;
            resetTrace();
          }
        }
        enableSearch(true);
        return;
      }
    }
  }

  // 基于 fetch 的手写 SSE 客户端（POST 无法用 EventSource）
  async function streamSSE(url, body, onEvent, signal) {
    let resp;
    try {
      resp = await fetch(url, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(body),
        signal: signal,
      });
    } catch (e) {
      if (e && e.name === 'AbortError') throw e;
      throw new StreamInterruptedError('网络连接中断，请检查网络后重试');
    }
    if (!resp.ok) {
      if (resp.status === 401) { handleUnauthorized(); }
      let msg = '请求失败 (' + resp.status + ')';
      try { const j = await resp.json(); msg = j.detail || msg; } catch (e) { /* ignore */ }
      throw new HttpStatusError(resp.status, msg);
    }
    if (!resp.body || typeof resp.body.getReader !== 'function') {
      throw new StreamInterruptedError('浏览器不支持流式响应');
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let terminal = false;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, '\n');
        let idx;
        while ((idx = buffer.indexOf('\n\n')) >= 0) {
          const raw = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          const evt = parseSSE(raw);
          if (evt) {
            if (evt.event === 'done' || evt.event === 'error') terminal = true;
            onEvent(evt.event, evt.data);
          }
        }
      }
    } catch (e) {
      if (e && e.name === 'AbortError') throw e;
      throw new StreamInterruptedError('连接中断，回答未完成，请重试');
    }
    // 流关闭前残留的最后一个事件（缺尾随空行时也尽量处理）
    if (buffer.trim()) {
      const evt = parseSSE(buffer);
      if (evt && (evt.event !== 'message' || evt.data !== '')) {
        if (evt.event === 'done' || evt.event === 'error') terminal = true;
        onEvent(evt.event, evt.data);
      }
    }
    if (!terminal) throw new StreamInterruptedError('连接中断，回答未完成，请重试');
  }

  function parseSSE(raw) {
    let event = 'message';
    const dataLines = [];
    for (const line of raw.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    if (event === 'message' && !dataLines.length) return null;
    let data = dataLines.join('\n');
    try { data = JSON.parse(data); } catch (e) { /* 保留原始字符串 */ }
    return { event: event, data: data };
  }

  // ── 登录 / 登出 ─────────────────────────────────────────
  function showLoginModal() {
    $('#login-modal').classList.remove('hidden');
    const u = $('#login-username');
    if (u) u.focus();
  }
  function hideLoginModal() {
    $('#login-modal').classList.add('hidden');
    $('#login-error').textContent = '';
  }

  async function doLogin() {
    const u = $('#login-username').value.trim();
    const p = $('#login-password').value;
    if (!u || !p) { $('#login-error').textContent = '请输入用户名和密码'; return; }
    $('#login-error').textContent = '';
    try {
      const resp = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: u, password: p }),
      });
      if (!resp.ok) {
        let msg = '登录失败 (' + resp.status + ')';
        try { const j = await resp.json(); msg = j.detail || msg; } catch (e) { /* ignore */ }
        throw new Error(msg);
      }
      const j = await resp.json();
      setToken(j.access_token);
      $('#login-password').value = '';
      hideLoginModal();
      refreshLoginStatus();
    } catch (e) {
      $('#login-error').textContent = e.message;
    }
  }

  function doLogout() {
    setToken('');
    clearConversationState('logout');
    refreshLoginStatus();
  }

  function refreshLoginStatus() {
    const el = $('#user-status');
    if (!el) return;
    const t = getToken();
    if (t) {
      el.textContent = '已登录 · 点击登出';
      el.classList.add('logged-in');
      // 静默校验令牌是否仍有效（401 时 api() 会走统一清理并提示重新登录）
      api('/api/auth/me').catch(() => { if (getToken()) handleUnauthorized(); });
    } else {
      el.textContent = '未登录 · 点击登录';
      el.classList.remove('logged-in');
    }
  }

  $('#user-status').addEventListener('click', () => {
    if (getToken()) { doLogout(); } else { showLoginModal(); }
  });
  $('#login-submit-btn').addEventListener('click', doLogin);
  $('#login-close-btn').addEventListener('click', hideLoginModal);
  $('#login-backdrop').addEventListener('click', hideLoginModal);
  // 用户名/密码框内回车均可提交（此前只有密码框响应）
  const loginOnEnter = (e) => { if (e.key === 'Enter') { e.preventDefault(); doLogin(); } };
  $('#login-username').addEventListener('keydown', loginOnEnter);
  $('#login-password').addEventListener('keydown', loginOnEnter);

  $('#search-btn').addEventListener('click', runSearch);
  $('#stop-btn').addEventListener('click', () => { abortActiveStream('user'); });
  $('#search-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); runSearch(); }
  });

  // 用户反馈（按轮次）
  async function sendTurnFeedback(turn, feedback, hb, nb, result) {
    if (turn.queryLogId == null) return;
    try {
      await api('/api/search/feedback', {
        method: 'POST',
        body: { query_log_id: turn.queryLogId, feedback: feedback },
      });
      turn.feedback = feedback;
      saveTurns();
      hb.classList.toggle('active', feedback === 'helpful');
      nb.classList.toggle('active', feedback === 'not_helpful');
      result.textContent = '感谢反馈！';
    } catch (e) {
      result.textContent = e.message;
    }
  }

  // 清空对话：复用统一对话清理（含中止流式请求），但不清除登录 token
  $('#clear-chat-btn').addEventListener('click', () => {
    if (!turns.length && !activeStream) return;
    if (!confirm('确认清空当前对话记录？')) return;
    clearConversationState('clear');
  });

  // ── 知识库 ────────────────────────────────────────────
  const DOC_STATUS = {
    queued: ['排队中', 'badge-uploaded'], uploaded: ['已上传', 'badge-uploaded'],
    parsing: ['解析中', 'badge-parsing'], embedding: ['向量化中', 'badge-embedded'],
    embedded: ['向量化中', 'badge-embedded'], ready: ['就绪', 'badge-ready'],
    error: ['失败', 'badge-error'],
  };

  async function loadDocs() {
    const tbody = $('#doc-tbody');
    try {
      const data = await api('/api/documents');
      if (!data.items.length) {
        tbody.innerHTML = '<tr class="empty-row"><td colspan="6">暂无文档，请上传</td></tr>';
        return;
      }
      tbody.innerHTML = data.items.map((d) => {
        const [label, cls] = DOC_STATUS[d.status] || [d.status, 'badge-uploaded'];
        return '<tr>' +
          '<td>' + esc(d.filename) + '</td>' +
          '<td>' + esc(d.file_type || '') + '</td>' +
          '<td><span class="badge ' + cls + '">' + label + '</span></td>' +
          '<td>' + d.total_chunks + '</td>' +
          '<td>' + esc(fmtTime(d.created_at)) + '</td>' +
          '<td><button class="btn btn-sm btn-danger" data-del="' + d.id + '">删除</button></td>' +
          '</tr>';
      }).join('');
    } catch (e) {
      tbody.innerHTML = '<tr class="empty-row"><td colspan="6">' + esc(e.message) + '</td></tr>';
    }
  }

  $('#upload-btn').addEventListener('click', () => $('#file-input').click());
  $('#file-input').addEventListener('change', async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    const status = $('#kb-status');
    status.classList.remove('error');
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    status.textContent = '上传中（共 ' + files.length + ' 个文件）…';
    try {
      const r = await api('/api/documents/upload-batch', { method: 'POST', body: fd });
      const ok = r.results.filter((x) => ['queued', 'ready'].includes(x.status)).length;
      const fail = r.results.filter((x) => x.status === 'failed').length;
      status.textContent = '已提交：' + ok + ' 个' + (fail ? '，失败 ' + fail + ' 个' : '') + '，后台入库中…';
      if (fail) status.classList.add('error');
      e.target.value = '';
      await loadDocs();
      for (let i = 0; i < 120; i++) {
        await new Promise((resolve) => setTimeout(resolve, 2000));
        const latest = await api('/api/documents');
        const pending = latest.items.filter((d) => ['queued', 'uploaded', 'parsing', 'embedding'].includes(d.status));
        await loadDocs();
        if (!pending.length) {
          status.textContent = '入库完成';
          break;
        }
      }
    } catch (err) {
      status.textContent = '上传失败：' + err.message;
      status.classList.add('error');
    }
  });

  $('#doc-tbody').addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-del]');
    if (!btn) return;
    if (!confirm('确认删除该文档及其分片？')) return;
    try {
      await api('/api/documents/' + btn.dataset.del, { method: 'DELETE' });
      await loadDocs();
    } catch (err) {
      alert('删除失败：' + err.message);
    }
  });

  // ── 调研报告 ──────────────────────────────────────────
  const REPORT_STATUS = {
    generating: ['生成中', 'badge-generating'], ready: ['就绪', 'badge-ready'],
    failed: ['失败', 'badge-failed'],
  };
  let reportPolling = false;

  // 下载必须走 fetch（<a href> 导航带不上 Authorization 头，鉴权开启后必然 401）
  async function downloadReport(id) {
    let resp;
    try {
      resp = await fetch('/api/reports/' + id + '/download', { headers: authHeaders() });
    } catch (e) {
      alert('下载失败：网络错误，请确认后端已启动');
      return;
    }
    if (!resp.ok) {
      if (resp.status === 401) { handleUnauthorized(); }
      let msg = '下载失败 (' + resp.status + ')';
      try { const j = await resp.json(); msg = j.detail || msg; } catch (e) { /* ignore */ }
      alert(msg);
      return;
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'report-' + id + '.md';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  async function loadReports() {
    const tbody = $('#report-tbody');
    try {
      const data = await api('/api/reports');
      if (!data.items.length) {
        tbody.innerHTML = '<tr class="empty-row"><td colspan="6">暂无报告</td></tr>';
        return;
      }
      const hasGenerating = data.items.some((r) => r.status === 'generating');
      tbody.innerHTML = data.items.map((r) => {
        const [label, cls] = REPORT_STATUS[r.status] || [r.status, 'badge-uploaded'];
        const conf = r.confidence == null ? '—' : (r.confidence * 100).toFixed(0) + '%';
        const actions = r.status === 'ready'
          ? '<button class="btn btn-sm btn-secondary" data-view="' + r.id + '">查看</button> ' +
            '<button class="btn btn-sm btn-secondary" data-download="' + r.id + '">下载</button>'
          : '<button class="btn btn-sm btn-secondary" data-view="' + r.id + '" disabled>待生成</button>';
        return '<tr>' +
          '<td>' + esc(r.topic) + '</td>' +
          '<td><span class="badge ' + cls + '">' + label + (r.status === 'generating' ? ' <span class="spinner"></span>' : '') + '</span></td>' +
          '<td>' + r.depth + '</td>' +
          '<td>' + conf + '</td>' +
          '<td>' + esc(fmtTime(r.created_at)) + '</td>' +
          '<td>' + actions + '</td>' +
          '</tr>';
      }).join('');
      // 有生成中的报告则轮询
      if (hasGenerating && !reportPolling) {
        reportPolling = true;
        const timer = setInterval(async () => {
          const cur = await api('/api/reports');
          const still = cur.items.some((r) => r.status === 'generating');
          await loadReports();
          if (!still) { clearInterval(timer); reportPolling = false; }
        }, 2000);
      }
    } catch (e) {
      tbody.innerHTML = '<tr class="empty-row"><td colspan="6">' + esc(e.message) + '</td></tr>';
    }
  }

  $('#report-generate-btn').addEventListener('click', async () => {
    const topic = $('#report-topic').value.trim();
    if (!topic) { $('#report-status').textContent = '请输入调研主题'; return; }
    const depth = parseInt($('#report-depth').value, 10);
    const status = $('#report-status');
    status.textContent = '正在创建…';
    status.classList.remove('error');
    const btn = $('#report-generate-btn');
    btn.disabled = true;
    try {
      const r = await api('/api/reports/generate', { method: 'POST', body: { topic: topic, depth: depth } });
      status.textContent = '已提交，报告 #' + r.report_id + ' 正在后台生成';
      $('#report-topic').value = '';
      await loadReports();
    } catch (e) {
      status.textContent = '创建失败：' + e.message;
      status.classList.add('error');
    } finally {
      btn.disabled = false;
    }
  });

  $('#report-tbody').addEventListener('click', async (e) => {
    const dl = e.target.closest('button[data-download]');
    if (dl) { downloadReport(dl.dataset.download); return; }
    const btn = e.target.closest('button[data-view]');
    if (!btn || btn.disabled) return;
    const id = btn.dataset.view;
    try {
      const md = await api('/api/reports/' + id + '/download');
      openReportModal(id, md);
    } catch (err) {
      alert('读取报告失败：' + err.message);
    }
  });

  let modalReportId = null;
  function openReportModal(id, md) {
    modalReportId = id;
    $('#modal-title').textContent = '报告 #' + id;
    $('#report-viewer').innerHTML = renderMarkdown(md);
    $('#report-modal').classList.remove('hidden');
  }
  function closeReportModal() { $('#report-modal').classList.add('hidden'); }
  $('#modal-close').addEventListener('click', closeReportModal);
  $('#modal-backdrop').addEventListener('click', closeReportModal);
  $('#modal-download').addEventListener('click', () => {
    if (modalReportId != null) downloadReport(modalReportId);
  });

  // ── 运营看板 ──────────────────────────────────────────
  async function loadDashboard() {
    try {
      const stats = await api('/api/dashboard/stats');
      $('#stat-docs').textContent = stats.document_count ?? 0;
      $('#stat-chunks').textContent = stats.chunk_count ?? 0;
      $('#stat-queries').textContent = stats.total_queries ?? 0;
      $('#stat-avg-conf').textContent = stats.avg_confidence != null ? (stats.avg_confidence * 100).toFixed(0) + '%' : '—';
    } catch (e) {
      $('#stat-docs').textContent = '—';
    }

    try {
      const hot = await api('/api/dashboard/hot-queries?limit=10');
      const hotUl = $('#hot-queries');
      if (!hot.length) { hotUl.innerHTML = '<li class="empty-row">暂无数据</li>'; }
      else {
        hotUl.innerHTML = hot.map((h) =>
          '<li><span class="hot-q">' + esc(h.question) + '</span>' +
          '<span class="hot-count">' + h.query_count + ' 次</span></li>'
        ).join('');
      }
    } catch (e) {
      $('#hot-queries').innerHTML = '<li class="empty-row">加载失败</li>';
    }

    try {
      const low = await api('/api/dashboard/low-confidence?limit=20');
      const lowUl = $('#low-confidence');
      if (!low.length) { lowUl.innerHTML = '<li class="empty-row">暂无数据</li>'; }
      else {
        lowUl.innerHTML = low.map((l) =>
          '<li><span class="low-conf-q">' + esc(l.question) + '</span>' +
          '<span class="low-conf-score">' + (l.confidence_score * 100).toFixed(0) + '%</span></li>'
        ).join('');
      }
    } catch (e) {
      $('#low-confidence').innerHTML = '<li class="empty-row">加载失败</li>';
    }
  }

  // 初始：恢复对话 + 刷新登录态，再加载搜索视图（默认）
  refreshLoginStatus();
  loadTurns();
  if (turns.length) {
    turns.forEach((t) => renderTurn(t));
  } else {
    showChatPlaceholder();
  }
  switchView('search');

  // 仅测试显式开启时暴露真实静态脚本内的函数/状态；生产页面不挂载。
  if (typeof window !== 'undefined' && window.__AGENTIC_RAG_TEST_HOOKS__) {
    window.__agenticRagTest = {
      parseSSE: parseSSE,
      streamSSE: streamSSE,
      runSearch: runSearch,
      doLogout: doLogout,
      handleUnauthorized: handleUnauthorized,
      clearConversationState: clearConversationState,
      abortActiveStream: abortActiveStream,
      getState: () => ({
        turns: turns,
        currentTurnId: currentTurnId,
        activeStream: activeStream,
      }),
    };
  }
})();
