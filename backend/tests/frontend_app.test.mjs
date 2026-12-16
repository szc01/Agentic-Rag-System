// F33：用 Node 内置 node:test 加载真实静态脚本（md.js + app.js），
// mock DOM/storage/fetch/ReadableStream 验证前端登出清理、SSE 中断重连与并发防护。
// 不引入任何 npm 依赖。
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STATIC_DIR = path.resolve(__dirname, '..', 'static');
const MD_JS = fs.readFileSync(path.join(STATIC_DIR, 'js', 'md.js'), 'utf8');
const APP_JS = fs.readFileSync(path.join(STATIC_DIR, 'js', 'app.js'), 'utf8');
const INDEX_HTML = fs.readFileSync(path.join(STATIC_DIR, 'index.html'), 'utf8');
const STYLE_CSS = fs.readFileSync(path.join(STATIC_DIR, 'css', 'style.css'), 'utf8');

class FakeStorage {
  constructor(initial = {}) {
    this.map = new Map(Object.entries(initial).map(([k, v]) => [k, String(v)]));
  }
  getItem(k) { return this.map.has(k) ? this.map.get(k) : null; }
  setItem(k, v) { this.map.set(String(k), String(v)); }
  removeItem(k) { this.map.delete(k); }
  clear() { this.map.clear(); }
  key(i) { return Array.from(this.map.keys())[i] ?? null; }
  get length() { return this.map.size; }
}

function matchesSimple(el, simple) {
  let rest = simple;
  const attrs = [];
  rest = rest.replace(/\[([^\]=]+)(?:="([^"]*)")?\]/g, (m, name, val) => {
    attrs.push([name, val]);
    return '';
  });
  for (const [name, val] of attrs) {
    const actual = el.getAttribute(name);
    if (val === undefined) {
      if (actual === null) return false;
    } else if (String(actual ?? '') !== val) {
      return false;
    }
  }
  const ids = [];
  rest = rest.replace(/#([\w-]+)/g, (m, id) => { ids.push(id); return ''; });
  for (const id of ids) if (el.id !== id) return false;
  const classes = [];
  rest = rest.replace(/\.([\w-]+)/g, (m, c) => { classes.push(c); return ''; });
  for (const c of classes) if (!el.classList.contains(c)) return false;
  if (rest && rest !== '*') {
    if (el.tagName.toLowerCase() !== rest.toLowerCase()) return false;
  }
  return true;
}

function matchesChain(el, segments, idx) {
  if (!el || !matchesSimple(el, segments[idx])) return false;
  if (idx === 0) return true;
  let p = el.parentNode;
  while (p) {
    if (matchesChain(p, segments, idx - 1)) return true;
    p = p.parentNode;
  }
  return false;
}

function queryAll(root, selector) {
  const segments = selector.trim().split(/\s+/);
  const out = [];
  const walk = (node) => {
    for (const child of node.children) {
      if (matchesChain(child, segments, segments.length - 1)) out.push(child);
      walk(child);
    }
  };
  walk(root);
  return out;
}

class FakeElement {
  constructor(tag = 'div', id = '', className = '') {
    this.tagName = String(tag).toUpperCase();
    this.id = id;
    this.className = className;
    this.dataset = {};
    this.children = [];
    this.parentNode = null;
    this.listeners = {};
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.textContent = '';
    this._innerHTML = '';
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.files = [];
    this.classList = {
      add: (...names) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        names.forEach((n) => set.add(n));
        this.className = Array.from(set).join(' ');
      },
      remove: (...names) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        names.forEach((n) => set.delete(n));
        this.className = Array.from(set).join(' ');
      },
      contains: (name) => this.className.split(/\s+/).includes(name),
      toggle: (name, force) => {
        const has = this.classList.contains(name);
        const on = force === undefined ? !has : Boolean(force);
        if (on) this.classList.add(name);
        else this.classList.remove(name);
        return on;
      },
    };
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) {
    this._innerHTML = String(v);
    this.children = [];
  }
  getAttribute(name) {
    if (name === 'id') return this.id || null;
    if (name === 'class') return this.className || null;
    if (name.startsWith('data-')) {
      const key = name.slice(5).replace(/-([a-z])/g, (m, c) => c.toUpperCase());
      return Object.prototype.hasOwnProperty.call(this.dataset, key)
        ? String(this.dataset[key]) : null;
    }
    return null;
  }
  appendChild(child) {
    if (child.parentNode) {
      const i = child.parentNode.children.indexOf(child);
      if (i >= 0) child.parentNode.children.splice(i, 1);
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  remove() {
    if (!this.parentNode) return;
    const i = this.parentNode.children.indexOf(this);
    if (i >= 0) this.parentNode.children.splice(i, 1);
    this.parentNode = null;
  }
  addEventListener(type, fn) {
    (this.listeners[type] ||= []).push(fn);
  }
  dispatchEvent(evt) {
    evt = Object.assign({ target: this, preventDefault() {} }, evt || {});
    for (const fn of this.listeners[evt.type] || []) fn(evt);
  }
  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', target: this });
  }
  querySelector(sel) { return queryAll(this, sel)[0] || null; }
  querySelectorAll(sel) { return queryAll(this, sel); }
  closest(sel) {
    let node = this;
    while (node) {
      const segments = sel.trim().split(/\s+/);
      if (matchesChain(node, segments, segments.length - 1)) return node;
      node = node.parentNode;
    }
    return null;
  }
  focus() {}
}

class FakeDocument {
  constructor() {
    this.body = new FakeElement('body');
  }
  createElement(tag) { return new FakeElement(tag); }
  querySelector(sel) { return queryAll(this.body, sel)[0] || null; }
  querySelectorAll(sel) { return queryAll(this.body, sel); }
}

class ControlledStream {
  constructor(signal) {
    this.queue = [];
    this.pending = null;
    this.closed = false;
    this.error = null;
    this.aborted = false;
    this.encoder = new TextEncoder();
    if (signal) {
      if (signal.aborted) this.abortWithError();
      else signal.addEventListener('abort', () => this.abortWithError());
    }
  }
  abortWithError() {
    this.aborted = true;
    this.queue = [];
    const err = new Error('The operation was aborted');
    err.name = 'AbortError';
    this.error = err;
    if (this.pending) {
      const p = this.pending;
      this.pending = null;
      p.reject(err);
    }
  }
  push(text) {
    if (this.aborted || this.error || this.closed) return;
    this.queue.push(this.encoder.encode(text));
    this.drain();
  }
  close() {
    if (this.closed) return;
    this.closed = true;
    this.drain();
  }
  drain() {
    if (!this.pending) return;
    if (this.queue.length) {
      const p = this.pending;
      this.pending = null;
      p.resolve({ done: false, value: this.queue.shift() });
    } else if (this.closed) {
      const p = this.pending;
      this.pending = null;
      p.resolve({ done: true, value: undefined });
    }
  }
  read() {
    if (this.queue.length) return Promise.resolve({ done: false, value: this.queue.shift() });
    if (this.error) return Promise.reject(this.error);
    if (this.closed) return Promise.resolve({ done: true, value: undefined });
    return new Promise((resolve, reject) => { this.pending = { resolve, reject }; });
  }
}

function makeHarness(options = {}) {
  const document = new FakeDocument();
  const localStorage = new FakeStorage(options.localStorage || {});
  const sessionStorage = new FakeStorage(options.sessionStorage || {});
  const body = document.body;

  const add = (tag, id, className = '', props = {}) => {
    const el = new FakeElement(tag, id, className);
    Object.assign(el, props);
    body.appendChild(el);
    return el;
  };
  for (const view of ['search', 'kb', 'report', 'dashboard']) {
    add('button', '', 'nav-item' + (view === 'search' ? ' active' : '')).dataset.view = view;
    add('section', 'view-' + view, 'view' + (view === 'search' ? ' active' : ''));
  }
  for (const node of ['planner', 'retrieval', 'critic', 'synthesizer']) {
    add('div', '', 'flow-node').dataset.node = node;
  }
  add('textarea', 'search-input', '', { value: '' });
  add('input', 'agentic-toggle', '', { checked: true });
  add('button', 'clear-chat-btn', 'btn btn-ghost btn-sm');
  add('button', 'stop-btn', 'btn btn-ghost btn-sm', { hidden: true, disabled: false });
  add('button', 'search-btn', 'btn btn-primary', { textContent: '发送' });
  add('div', 'chat-container', 'chat-container');
  add('div', 'trace-stage', 'flow-stage', { textContent: '等待检索' });
  add('b', 'trace-subqueries', '', { textContent: '—' });
  add('b', 'trace-iterations', '', { textContent: '—' });
  add('b', 'trace-latency', '', { textContent: '—' });
  add('b', 'trace-confidence', '', { textContent: '—' });
  add('span', 'critic-round', 'flow-round');
  add('button', 'user-status', 'user-status', { textContent: '未登录' });
  add('div', 'login-modal', 'modal hidden');
  add('input', 'login-username');
  add('input', 'login-password');
  add('div', 'login-error');
  add('button', 'login-submit-btn');
  add('button', 'login-close-btn');
  add('div', 'login-backdrop');
  add('button', 'upload-btn');
  add('input', 'file-input');
  add('span', 'kb-status');
  add('tbody', 'doc-tbody');
  add('input', 'report-topic');
  add('select', 'report-depth', '', { value: '2' });
  add('button', 'report-generate-btn');
  add('span', 'report-status');
  add('tbody', 'report-tbody');
  add('div', 'report-modal', 'modal hidden');
  add('h2', 'modal-title');
  add('div', 'report-viewer');
  add('button', 'modal-close');
  add('div', 'modal-backdrop');
  add('button', 'modal-download');

  const ctx = {
    fetchCalls: [],
    streams: [],
    handler: options.fetch || (() => { throw new Error('unexpected fetch: ' + arguments[0]); }),
    document,
    localStorage,
    sessionStorage,
  };

  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    AbortController,
    TextDecoder,
    TextEncoder,
    URL,
    FormData: globalThis.FormData,
    document,
    localStorage,
    sessionStorage,
    confirm: () => true,
    alert: () => {},
    fetch: async (url, opts = {}) => {
      ctx.fetchCalls.push({ url, opts });
      return ctx.handler(url, opts, ctx);
    },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.__AGENTIC_RAG_TEST_HOOKS__ = true;
  vm.createContext(sandbox);
  vm.runInContext(MD_JS, sandbox, { filename: 'md.js' });
  sandbox.window.__AGENTIC_RAG_TEST_HOOKS__ = true;
  vm.runInContext(APP_JS, sandbox, { filename: 'app.js' });
  ctx.sandbox = sandbox;
  ctx.hooks = vm.runInContext('window.__agenticRagTest', sandbox);
  ctx.$ = (sel) => document.querySelector(sel);
  return ctx;
}

function streamResponse(ctx, opts) {
  const stream = new ControlledStream(opts && opts.signal);
  ctx.streams.push(stream);
  return {
    ok: true,
    status: 200,
    headers: { get: () => 'text/event-stream' },
    body: { getReader: () => ({ read: () => stream.read() }) },
  };
}

function sse(event, data) {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

const tick = (n = 1) => new Promise((resolve) => {
  let left = n;
  const step = () => (--left <= 0 ? resolve() : setImmediate(step));
  setImmediate(step);
});

async function startSearch(h, question = '测试问题') {
  const input = h.$('#search-input');
  input.value = question;
  return h.hooks.runSearch();
}

test('SSE 解析保留跨 chunk、CRLF 与多行 data', async () => {
  const h = makeHarness({
    fetch: (url, opts, ctx) => streamResponse(ctx, opts),
  });
  const promise = startSearch(h, '解析测试');
  await tick();
  const stream = h.streams[0];
  stream.push('event: token\r\nda');
  stream.push('ta: "跨块"\r\n\r\n');
  stream.push('event: citations\r\ndata: [{"document_title":"文档A"}]\r\n\r\n');
  stream.push('event: done\r\ndata: {\r\n');
  stream.push('data: "answer": "完整答案",\r\n');
  stream.push('data: "confidence_score": 0.9\r\n');
  stream.push('data: }\r\n\r\n');
  stream.close();
  await promise;

  const state = h.hooks.getState();
  assert.equal(h.fetchCalls.length, 1);
  assert.equal(state.turns.length, 1);
  assert.equal(state.turns[0].answer, '完整答案');
  assert.equal(state.turns[0].confidence, 0.9);
  assert.equal(state.turns[0].citations.length, 1);
  assert.equal(state.turns[0].error, null);
  const body = h.$('#chat-container').querySelector('.msg-assistant .msg-body');
  assert.match(body.innerHTML, /完整答案/);

  const parsed = h.hooks.parseSSE('event: done\r\ndata: {\r\ndata: "a": 1\r\ndata: }\r\n');
  assert.equal(parsed.event, 'done');
  assert.equal(parsed.data.a, 1);
});

test('点击停止生成会中止 SSE、保留已展示内容且不报模型错误并恢复 UI', async () => {
  const h = makeHarness({ fetch: (url, opts, ctx) => streamResponse(ctx, opts) });
  const promise = startSearch(h, '停止测试');
  await tick();
  const stopBtn = h.$('#stop-btn');
  const searchBtn = h.$('#search-btn');
  assert.equal(stopBtn.hidden, false);
  assert.equal(stopBtn.disabled, false);
  assert.equal(searchBtn.disabled, true);

  const stream = h.streams[0];
  stream.push(sse('token', '部分回答'));
  await tick(2);
  assert.equal(h.$('#chat-container').querySelector('.msg-assistant .msg-body').textContent, '部分回答');

  stopBtn.click();
  await promise;
  stream.push(sse('token', '不应追加'));
  await tick(2);

  const state = h.hooks.getState();
  assert.equal(h.fetchCalls.length, 1);
  assert.equal(state.turns[0].answer, '部分回答');
  assert.equal(state.turns[0].stopped, true);
  assert.equal(state.turns[0].error, null);
  const body = h.$('#chat-container').querySelector('.msg-assistant .msg-body');
  assert.match(body.innerHTML, /部分回答/);
  assert.match(body.innerHTML, /已停止生成/);
  assert.equal(searchBtn.disabled, false);
  assert.equal(searchBtn.textContent, '发送');
  assert.equal(stopBtn.hidden, true);
  assert.equal(stopBtn.disabled, true);
});

test('首 token 前中断自动重试一次并成功', async () => {
  let calls = 0;
  const h = makeHarness({
    fetch: (url, opts, ctx) => {
      calls += 1;
      return streamResponse(ctx, opts);
    },
  });
  const promise = startSearch(h, '重试测试');
  await tick();
  assert.equal(h.fetchCalls.length, 1);
  h.streams[0].push(sse('retrieval', { stage: 'retrieval' }));
  await tick();
  h.streams[0].close();
  await tick(3);
  assert.equal(h.fetchCalls.length, 2);

  h.streams[1].push(sse('token', '重试后答案'));
  h.streams[1].push(sse('done', { answer: '重试后答案', confidence_score: 0.8, latency_ms: 1200 }));
  h.streams[1].close();
  await promise;

  const state = h.hooks.getState();
  assert.equal(calls, 2);
  assert.equal(state.turns.length, 1);
  assert.equal(state.turns[0].answer, '重试后答案');
  assert.equal(state.turns[0].interrupted, false);
  assert.equal(state.turns[0].error, null);
  assert.equal(h.$('#search-btn').disabled, false);
});

test('首 token 前连续两次中断只重试一次并给出失败提示', async () => {
  const h = makeHarness({ fetch: (url, opts, ctx) => streamResponse(ctx, opts) });
  const promise = startSearch(h, '两次中断');
  await tick();
  h.streams[0].close();
  await tick(3);
  assert.equal(h.fetchCalls.length, 2);
  h.streams[1].close();
  await promise;

  const state = h.hooks.getState();
  assert.equal(h.fetchCalls.length, 2);
  assert.equal(state.turns[0].answer, '');
  assert.match(state.turns[0].error, /连接中断/);
  assert.equal(h.$('#search-btn').disabled, false);
});

test('已有 token 后中断不自动重试，保留部分输出并提示连接中断', async () => {
  const h = makeHarness({ fetch: (url, opts, ctx) => streamResponse(ctx, opts) });
  const promise = startSearch(h, '部分中断');
  await tick();
  h.streams[0].push(sse('token', '半截内容'));
  await tick(2);
  h.streams[0].close();
  await promise;

  const state = h.hooks.getState();
  assert.equal(h.fetchCalls.length, 1);
  assert.equal(state.turns[0].answer, '半截内容');
  assert.equal(state.turns[0].interrupted, true);
  assert.equal(state.turns[0].error, null);
  const body = h.$('#chat-container').querySelector('.msg-assistant .msg-body');
  assert.match(body.innerHTML, /半截内容/);
  assert.match(body.innerHTML, /连接中断/);
  assert.equal(h.$('#search-btn').disabled, false);
});

test('HTTP 429 不自动重试并展示后端 detail', async () => {
  const h = makeHarness({
    fetch: async () => ({
      ok: false,
      status: 429,
      json: async () => ({ detail: '请求过于频繁，请 30 秒后再试' }),
    }),
  });
  await startSearch(h, '限流测试');
  const state = h.hooks.getState();
  assert.equal(h.fetchCalls.length, 1);
  assert.equal(state.turns[0].answer, '');
  assert.equal(state.turns[0].error, '请求过于频繁，请 30 秒后再试');
  const body = h.$('#chat-container').querySelector('.msg-assistant .msg-body');
  assert.match(body.innerHTML, /请求过于频繁/);
  assert.equal(h.$('#search-btn').disabled, false);
});

test('HTTP 401 不重试，统一清理 token、对话存储、DOM、trace 并弹登录框', async () => {
  const h = makeHarness({
    localStorage: {
      agentic_rag_chat_v1: JSON.stringify([{
        id: 'old', question: '旧问题', answer: '旧答案', citations: [], confidence: 0.5,
        latency: 100, queryLogId: 1, feedback: null, agentic: false,
      }]),
      keep_me: 'keep',
    },
    fetch: async () => ({
      ok: false,
      status: 401,
      json: async () => ({ detail: '登录已过期' }),
    }),
  });
  assert.equal(h.hooks.getState().turns.length, 1);
  h.sessionStorage.setItem('agentic_rag_token', 'token-401');
  await startSearch(h, '401 测试');
  await tick(2);

  const state = h.hooks.getState();
  assert.equal(h.fetchCalls.length, 1);
  assert.equal(state.turns.length, 0);
  assert.equal(h.sessionStorage.getItem('agentic_rag_token'), null);
  assert.equal(h.localStorage.getItem('agentic_rag_chat_v1'), null);
  assert.equal(h.localStorage.getItem('keep_me'), 'keep');
  assert.match(h.$('#chat-container').innerHTML, /chat-placeholder/);
  assert.equal(h.$('#trace-stage').textContent, '等待检索');
  assert.equal(h.$('#login-modal').classList.contains('hidden'), false);
  assert.equal(h.$('#search-btn').disabled, false);
  assert.equal(h.$('#stop-btn').hidden, true);
});

test('主动登出清理 token/对话/localStorage/DOM/trace，并中止进行中的 SSE，不删无关存储', async () => {
  const h = makeHarness({
    localStorage: {
      agentic_rag_chat_v1: JSON.stringify([{
        id: 'old', question: '旧问题', answer: '旧答案', citations: [], confidence: 0.5,
        latency: 100, queryLogId: null, feedback: null, agentic: false,
      }]),
      unrelated_key: 'keep',
    },
    fetch: (url, opts, ctx) => streamResponse(ctx, opts),
  });
  h.sessionStorage.setItem('agentic_rag_token', 'token-logout');
  const promise = startSearch(h, '登出时仍在流式');
  await tick();
  const stream = h.streams[0];
  stream.push(sse('token', '半截'));
  await tick(2);

  h.$('#user-status').click();
  await promise;
  await tick(2);

  const state = h.hooks.getState();
  assert.equal(state.turns.length, 0);
  assert.equal(state.activeStream, null);
  assert.equal(stream.aborted, true);
  assert.equal(h.sessionStorage.getItem('agentic_rag_token'), null);
  assert.equal(h.localStorage.getItem('agentic_rag_chat_v1'), null);
  assert.equal(h.localStorage.getItem('unrelated_key'), 'keep');
  assert.equal(h.fetchCalls.length, 1);
  assert.match(h.$('#chat-container').innerHTML, /chat-placeholder/);
  assert.equal(h.$('#trace-stage').textContent, '等待检索');
  assert.equal(h.$('#trace-subqueries').textContent, '—');
  assert.equal(h.$('#login-modal').classList.contains('hidden'), true);
  assert.equal(h.$('#user-status').textContent, '未登录 · 点击登录');
  assert.equal(h.$('#search-btn').disabled, false);
  assert.equal(h.$('#stop-btn').hidden, true);
});

test('清空对话复用统一清理并中止流，但不清 token、不弹登录框', async () => {
  const h = makeHarness({
    localStorage: { unrelated: 'stay' },
    fetch: (url, opts, ctx) => streamResponse(ctx, opts),
  });
  h.sessionStorage.setItem('agentic_rag_token', 'token-clear');
  const promise = startSearch(h, '清空进行中');
  await tick();
  h.streams[0].push(sse('token', '部分'));
  await tick(2);
  h.$('#clear-chat-btn').click();
  await promise;
  await tick(2);

  const state = h.hooks.getState();
  assert.equal(state.turns.length, 0);
  assert.equal(state.activeStream, null);
  assert.equal(h.streams[0].aborted, true);
  assert.equal(h.sessionStorage.getItem('agentic_rag_token'), 'token-clear');
  assert.equal(h.localStorage.getItem('agentic_rag_chat_v1'), null);
  assert.equal(h.localStorage.getItem('unrelated'), 'stay');
  assert.match(h.$('#chat-container').innerHTML, /chat-placeholder/);
  assert.equal(h.$('#login-modal').classList.contains('hidden'), true);
  assert.equal(h.$('#search-btn').disabled, false);
  assert.equal(h.$('#stop-btn').hidden, true);
});

test('已有流进行中时再次发送/回车不会启动第二个流', async () => {
  const h = makeHarness({ fetch: (url, opts, ctx) => streamResponse(ctx, opts) });
  const first = startSearch(h, '第一问');
  await tick();
  const input = h.$('#search-input');
  input.value = '第二问';
  const second = h.hooks.runSearch();
  input.dispatchEvent({ type: 'keydown', key: 'Enter', shiftKey: false });
  await tick(2);
  assert.equal(h.fetchCalls.length, 1);
  assert.equal(h.hooks.getState().turns.length, 1);

  h.streams[0].push(sse('done', { answer: '第一答', confidence_score: 0.7, latency_ms: 100 }));
  h.streams[0].close();
  await Promise.all([first, second]);
  assert.equal(h.fetchCalls.length, 1);
  assert.equal(h.hooks.getState().turns.length, 1);
});

test('页面包含可见停止按钮且 hidden 时由 CSS 隐藏', () => {
  assert.match(INDEX_HTML, /id="stop-btn"[^>]*\bhidden\b/);
  assert.match(STYLE_CSS, /#stop-btn\[hidden\]\s*\{\s*display:\s*none;/);
});
