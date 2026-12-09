/* ==========================================================================
   Workspace: assistants, documents, and the streaming chat.
   ========================================================================== */

(function () {
  'use strict';

  if (!Auth.require()) return;

  const LAST_BOT = 'rag_last_bot';

  const state = {
    bots: [],
    activeId: null,
    provider: '',
    files: [],
    stream: null,
    finalize: null,
    busy: false,
  };

  const el = {
    shell: document.getElementById('shell'),
    sidebar: document.getElementById('sidebar'),
    botList: document.getElementById('botList'),
    activeName: document.getElementById('activeName'),
    activeBadge: document.getElementById('activeBadge'),
    activeMeta: document.getElementById('activeMeta'),
    provider: document.getElementById('providerSelect'),
    thread: document.getElementById('thread'),
    threadInner: document.getElementById('threadInner'),
    input: document.getElementById('input'),
    sendBtn: document.getElementById('sendBtn'),
    streamNote: document.getElementById('streamNote'),
    panel: document.getElementById('panel'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('fileInput'),
    uploadStatus: document.getElementById('uploadStatus'),
    fileList: document.getElementById('fileList'),
    retrievalBody: document.getElementById('retrievalBody'),
    modalHost: document.getElementById('modalHost'),
  };

  /* ===================================================== assistant list */

  function renderBots() {
    el.botList.innerHTML = '';

    if (!state.bots.length) {
      el.botList.innerHTML =
        '<div class="empty" style="padding:26px 12px">' +
        '<div class="empty-icon">' +
        Icons.svg('bot', 'icon') +
        '</div><strong>No assistants yet</strong>' +
        '<p>Create one, upload a document, and start asking.</p>' +
        '</div>';
      const btn = document.createElement('button');
      btn.className = 'btn btn-primary btn-sm btn-block';
      btn.innerHTML = Icons.svg('plus', 'icon icon-sm') + 'New assistant';
      btn.addEventListener('click', openNewBot);
      el.botList.appendChild(btn);
      return;
    }

    state.bots.forEach(function (bot) {
      const files = Array.isArray(bot.files) ? bot.files.length : 0;
      const item = document.createElement('button');
      item.className = 'bot-item' + (bot.id === state.activeId ? ' is-active' : '');
      item.innerHTML =
        '<span class="bot-item-mark">' +
        escapeHtml(initials(bot.name)) +
        '</span>' +
        '<span class="grow" style="min-width:0">' +
        '<span class="truncate" style="display:block;font-weight:550">' +
        escapeHtml(bot.name) +
        '</span>' +
        '<span class="bot-item-meta">' +
        files +
        (files === 1 ? ' doc' : ' docs') +
        (bot.is_public ? ' &middot; public' : '') +
        '</span></span>';
      item.addEventListener('click', function () {
        selectBot(bot.id);
        closeSidebar();
      });
      el.botList.appendChild(item);
    });
  }

  async function loadBots(preferId) {
    try {
      const data = await API.chatbots();
      state.bots = (data && data.chatbots) || [];
    } catch (err) {
      state.bots = [];
      toast(err.detail || err.message, 'error');
    }

    const wanted =
      preferId ||
      new URLSearchParams(window.location.search).get('bot') ||
      localStorage.getItem(LAST_BOT);

    const exists = state.bots.some(function (b) {
      return b.id === wanted;
    });

    renderBots();

    if (exists) selectBot(wanted);
    else if (state.bots.length) selectBot(state.bots[0].id);
    else {
      state.activeId = null;
      // Drop a stale ?bot= pointing at something deleted or not ours.
      const url = new URL(window.location.href);
      url.searchParams.delete('bot');
      window.history.replaceState({}, '', url);
      renderIdle();
    }
  }

  /* ========================================================= active bot */

  function activeBot() {
    for (let i = 0; i < state.bots.length; i++) {
      if (state.bots[i].id === state.activeId) return state.bots[i];
    }
    return null;
  }

  function renderIdle() {
    el.activeName.textContent = 'No assistant selected';
    el.activeBadge.innerHTML = '';
    el.activeMeta.textContent = '';
    el.threadInner.innerHTML =
      '<div class="empty" style="padding:70px 20px">' +
      '<div class="empty-icon">' +
      Icons.svg('sparkles', 'icon') +
      '</div><strong>Create your first assistant</strong>' +
      '<p>Each assistant has its own documents and its own index. ' +
      'Upload a few files and ask away.</p>' +
      '</div>';

    const btn = document.createElement('button');
    btn.className = 'btn btn-primary';
    btn.style.margin = '0 auto';
    btn.innerHTML = Icons.svg('plus', 'icon icon-sm') + 'New assistant';
    btn.addEventListener('click', openNewBot);
    el.threadInner.querySelector('.empty').appendChild(btn);

    el.input.disabled = true;
    el.sendBtn.disabled = true;
    el.fileList.innerHTML = '';
  }

  async function selectBot(id) {
    if (state.stream) {
      state.stream.abort();
      state.stream = null;
      state.finalize = null;
      setBusy(false);
    }

    state.activeId = id;
    localStorage.setItem(LAST_BOT, id);

    // Keep the URL shareable without reloading the page.
    const url = new URL(window.location.href);
    url.searchParams.set('bot', id);
    window.history.replaceState({}, '', url);

    renderBots();

    const bot = activeBot();
    el.activeName.textContent = bot ? bot.name : id;
    el.activeBadge.innerHTML =
      bot && bot.is_public
        ? '<span class="badge badge-success"><span class="dot"></span>Public</span>'
        : '<span class="badge"><i data-icon="lock" class="icon icon-sm"></i>Private</span>';
    Icons.hydrate(el.activeBadge);

    el.input.disabled = false;
    el.sendBtn.disabled = false;

    el.threadInner.innerHTML =
      '<div class="stack gap-4" style="padding:10px 0">' +
      '<div class="skeleton" style="width:40%"></div>' +
      '<div class="skeleton" style="width:85%"></div>' +
      '<div class="skeleton" style="width:65%"></div>' +
      '</div>';

    // Sequenced, not parallel: the thread's empty state reads state.files,
    // which loadDetail() is what fills in.
    await loadDetail();
    await loadHistory();

    if (!el.panel.classList.contains('hidden')) loadRetrieval();
  }

  /**
   * Refresh the assistant list and the active assistant's documents without
   * touching the thread. Going through loadBots() here would re-run
   * loadHistory() and visibly wipe the conversation after every upload.
   */
  async function refreshDocuments() {
    try {
      const data = await API.chatbots();
      state.bots = (data && data.chatbots) || [];
    } catch (err) {
      toast(err.detail || err.message, 'error');
    }
    renderBots();
    await loadDetail();
  }

  async function loadDetail() {
    const id = state.activeId;
    try {
      const info = await API.chatbot(id);
      if (id !== state.activeId) return; // a different bot was picked meanwhile

      state.files = info.files || [];
      const stats = info.index_stats || {};
      const bits = [];
      bits.push(
        state.files.length +
          (state.files.length === 1 ? ' document' : ' documents')
      );
      if (stats.chunks) bits.push(fmtNumber(stats.chunks) + ' chunks');
      if (info.namespace) bits.push('ns: ' + info.namespace);
      if (info.legacy_index) bits.push('legacy index');
      el.activeMeta.textContent = bits.join(' · ');

      renderFiles(info.files_meta || {});
    } catch (err) {
      if (id !== state.activeId) return;
      el.activeMeta.textContent = '';
      toast(err.detail || err.message, 'error');
    }
  }

  /* ============================================================== files */

  function renderFiles(meta) {
    el.fileList.innerHTML = '';

    if (!state.files.length) {
      el.fileList.innerHTML =
        '<div class="empty" style="padding:22px 12px">' +
        '<div class="empty-icon">' +
        Icons.svg('file', 'icon') +
        '</div><strong>No documents</strong>' +
        '<p>Upload a PDF, DOCX or TXT to build the index.</p></div>';
      return;
    }

    state.files.forEach(function (name) {
      const info = meta[name] || {};
      const detail = [];
      if (info.chunks) detail.push(fmtNumber(info.chunks) + ' chunks');
      if (info.tokens) detail.push(fmtNumber(info.tokens) + ' tokens');
      if (info.pages) detail.push(info.pages + ' pages');

      const row = document.createElement('div');
      row.className = 'file-item';
      row.innerHTML =
        '<span class="file-icon">' +
        Icons.svg('file', 'icon icon-sm') +
        '</span>' +
        '<span class="grow" style="min-width:0">' +
        '<span class="truncate" style="display:block">' +
        escapeHtml(name) +
        '</span>' +
        (detail.length
          ? '<span class="subtle" style="font-size:var(--fs-xs)">' +
            escapeHtml(detail.join(' · ')) +
            '</span>'
          : '') +
        '</span>';

      const del = document.createElement('button');
      del.className = 'btn btn-ghost btn-icon btn-sm';
      del.title = 'Remove from the index';
      del.setAttribute('aria-label', 'Remove ' + name);
      del.innerHTML = Icons.svg('trash', 'icon icon-sm');
      del.addEventListener('click', function () {
        removeFile(name);
      });
      row.appendChild(del);

      el.fileList.appendChild(row);
    });
  }

  async function removeFile(name) {
    const ok = await confirmDialog({
      title: 'Remove this document?',
      body:
        name +
        ' will be deleted and its vectors removed from the index. Answers will no longer cite it.',
      confirmLabel: 'Remove',
    });
    if (!ok) return;

    try {
      await API.deleteFile(state.activeId, name);
      toast('Removed ' + name, 'success');
      await refreshDocuments();
    } catch (err) {
      toast(err.detail || err.message, 'error');
    }
  }

  async function upload(file) {
    if (!state.activeId) {
      toast('Select an assistant first.', 'warn');
      return;
    }

    // Progress cannot be reported from fetch(), so this is indeterminate.
    el.uploadStatus.innerHTML =
      '<div class="card card-pad" style="padding:12px">' +
      '<div class="row gap-2" style="font-size:var(--fs-sm)">' +
      '<span class="spinner"></span>' +
      '<span class="grow truncate">Indexing ' +
      escapeHtml(file.name) +
      '…</span></div>' +
      '<div class="progress progress-indeterminate" style="margin-top:9px">' +
      '<div class="progress-bar"></div></div>' +
      '<div class="hint" style="margin-top:7px">' +
      'Extracting text, chunking, then embedding. Large PDFs take a while.' +
      '</div></div>';

    try {
      const res = await API.upload(state.activeId, file);
      el.uploadStatus.innerHTML = '';

      const parts = [fmtNumber(res.chunks) + ' chunks'];
      if (res.parents) parts.push(fmtNumber(res.parents) + ' parents');
      if (res.tokens) parts.push(fmtNumber(res.tokens) + ' tokens');
      if (res.contextualized) parts.push('contextualised');

      toast(
        (res.replaced_existing ? 'Replaced ' : 'Indexed ') +
          res.filename +
          ' — ' +
          parts.join(', '),
        'success',
        5200
      );

      await refreshDocuments();
      if (!el.panel.classList.contains('hidden')) loadRetrieval();
    } catch (err) {
      el.uploadStatus.innerHTML = '';
      toast(err.detail || err.message, 'error');
    }
  }

  /* =========================================================== retrieval */

  async function loadRetrieval() {
    if (!state.activeId) {
      el.retrievalBody.innerHTML =
        '<div class="empty"><p>Select an assistant.</p></div>';
      return;
    }

    el.retrievalBody.innerHTML =
      '<div class="stack gap-2"><div class="skeleton"></div>' +
      '<div class="skeleton" style="width:70%"></div></div>';

    let d;
    try {
      d = await API.diagnostics(state.activeId);
    } catch (err) {
      el.retrievalBody.innerHTML =
        '<div class="empty"><p>' +
        escapeHtml(err.detail || err.message) +
        '</p></div>';
      return;
    }

    const chunks = d.chunks || {};
    const cacheStats = d.cache_stats || {};

    const kpi = function (label, value) {
      return (
        '<div class="kpi" style="padding:11px 12px">' +
        '<div class="kpi-label">' +
        escapeHtml(label) +
        '</div>' +
        '<div class="kpi-value" style="font-size:var(--fs-lg)">' +
        escapeHtml(value) +
        '</div></div>'
      );
    };

    const toggle = function (label, on) {
      return (
        '<div class="row-between" style="padding:6px 0;font-size:var(--fs-sm)">' +
        '<span class="muted">' +
        escapeHtml(label) +
        '</span>' +
        (on
          ? '<span class="badge badge-success">on</span>'
          : '<span class="badge">off</span>') +
        '</div>'
      );
    };

    const value = function (label, v) {
      return (
        '<div class="row-between" style="padding:6px 0;font-size:var(--fs-sm)">' +
        '<span class="muted">' +
        escapeHtml(label) +
        '</span>' +
        '<span class="mono">' +
        escapeHtml(v) +
        '</span></div>'
      );
    };

    const cfg = d.retrieval_config || {};

    el.retrievalBody.innerHTML =
      '<div class="stack gap-4">' +
      '<div class="grid-kpi" style="grid-template-columns:repeat(2,1fr)">' +
      kpi('Chunks', fmtNumber(chunks.chunks || 0)) +
      kpi('Parents', fmtNumber(chunks.parents || 0)) +
      kpi('BM25 docs', fmtNumber(d.sparse_documents || 0)) +
      kpi('Cached', fmtNumber(d.cache_entries || 0)) +
      '</div>' +
      '<div class="card card-pad" style="padding:13px 15px">' +
      '<div class="eyebrow" style="margin-bottom:5px">Pipeline stages</div>' +
      toggle('Hybrid search', cfg.hybrid_search) +
      toggle('Cross-encoder rerank', cfg.rerank) +
      toggle('Parent expansion', cfg.parent_expansion) +
      toggle('Multi-query', cfg.multi_query) +
      toggle('HyDE', cfg.hyde) +
      toggle('Corrective RAG', cfg.corrective_rag) +
      toggle('Contextual retrieval', cfg.contextual_retrieval) +
      '</div>' +
      '<div class="card card-pad" style="padding:13px 15px">' +
      '<div class="eyebrow" style="margin-bottom:5px">Parameters</div>' +
      value('Dense top-k', cfg.dense_top_k) +
      value('Rerank top-n', cfg.rerank_top_n) +
      value('Relevance threshold', cfg.relevance_threshold) +
      (cfg.rerank_model ? value('Rerank model', cfg.rerank_model) : '') +
      '</div>' +
      '<div class="card card-pad" style="padding:13px 15px">' +
      '<div class="eyebrow" style="margin-bottom:5px">Index</div>' +
      value('Index', d.index_name || '—') +
      value('Namespace', d.namespace || '(default)') +
      (d.legacy_index
        ? '<div class="row gap-2" style="margin-top:8px;font-size:var(--fs-xs);color:var(--warn)">' +
          Icons.svg('alert', 'icon icon-sm') +
          '<span>Legacy per-assistant index. Still served, but new assistants ' +
          'share one index with separate namespaces.</span></div>'
        : '') +
      '</div>' +
      (cacheStats.hits !== undefined || cacheStats.misses !== undefined
        ? '<div class="card card-pad" style="padding:13px 15px">' +
          '<div class="eyebrow" style="margin-bottom:5px">Semantic cache</div>' +
          value('Hits', fmtNumber(cacheStats.hits || 0)) +
          value('Misses', fmtNumber(cacheStats.misses || 0)) +
          '</div>'
        : '') +
      '</div>';

    const refresh = document.createElement('button');
    refresh.className = 'btn btn-secondary btn-sm btn-block';
    refresh.innerHTML = Icons.svg('refresh', 'icon icon-sm') + 'Refresh';
    refresh.addEventListener('click', loadRetrieval);
    el.retrievalBody.firstChild.appendChild(refresh);
  }

  /* ================================================================ chat */

  function clearThread() {
    el.threadInner.innerHTML = '';
  }

  function threadEmptyState() {
    const bot = activeBot();
    const count = state.files.length;

    clearThread();
    const box = document.createElement('div');
    box.className = 'empty';
    box.style.padding = '62px 20px';
    box.innerHTML =
      '<div class="empty-icon">' +
      Icons.svg(count ? 'sparkles' : 'upload', 'icon') +
      '</div>' +
      '<strong>' +
      (count
        ? 'Ask ' + escapeHtml(bot ? bot.name : 'this assistant') + ' anything'
        : 'No documents indexed yet') +
      '</strong>' +
      '<p>' +
      (count
        ? 'Answers are drawn only from the ' +
          count +
          (count === 1 ? ' document' : ' documents') +
          ' in this assistant, with citations you can check.'
        : 'Upload a PDF, DOCX or TXT in the Documents panel first — there is ' +
          'nothing to retrieve from yet.') +
      '</p>';

    if (!count) {
      const btn = document.createElement('button');
      btn.className = 'btn btn-primary btn-sm';
      btn.innerHTML = Icons.svg('upload', 'icon icon-sm') + 'Upload a document';
      btn.addEventListener('click', function () {
        openPanel('docs');
      });
      box.appendChild(btn);
    }

    el.threadInner.appendChild(box);
  }

  function addMessage(role, text, citations, diagnostics) {
    const placeholder = el.threadInner.querySelector('.empty');
    if (placeholder) placeholder.remove();

    const node = document.createElement('div');
    node.className = 'msg msg-' + role;
    node.innerHTML =
      '<div class="msg-avatar">' +
      Icons.svg(role === 'user' ? 'user' : 'sparkles', 'icon icon-sm') +
      '</div>' +
      '<div class="msg-content">' +
      '<div class="msg-role">' +
      (role === 'user' ? 'You' : 'Assistant') +
      '</div><div class="msg-body"></div></div>';

    const body = node.querySelector('.msg-body');
    if (role === 'user') {
      // A user's own text is never formatted, only escaped.
      body.textContent = text;
    } else {
      body.innerHTML = formatAnswer(text);
      const content = node.querySelector('.msg-content');
      content.insertAdjacentHTML('beforeend', renderSources(citations));
      content.insertAdjacentHTML('beforeend', renderDiagnostics(diagnostics));
    }

    el.threadInner.appendChild(node);
    return node;
  }

  function scrollDown() {
    el.thread.scrollTop = el.thread.scrollHeight;
  }

  async function loadHistory() {
    const id = state.activeId;
    let turns = [];
    try {
      const data = await API.history(id, Session.get());
      turns = (data && data.history) || [];
    } catch (err) {
      if (id !== state.activeId) return;
      toast(err.detail || err.message, 'error');
    }
    if (id !== state.activeId) return;

    if (!turns.length) {
      threadEmptyState();
      return;
    }

    clearThread();
    turns.forEach(function (t) {
      addMessage('user', t.query);
      addMessage('bot', t.answer, t.citations);
    });
    scrollDown();
  }

  function setBusy(on) {
    state.busy = on;
    el.sendBtn.innerHTML = on
      ? Icons.svg('stop', 'icon icon-sm')
      : Icons.svg('send', 'icon icon-sm');
    el.sendBtn.setAttribute('aria-label', on ? 'Stop generating' : 'Send');
    el.streamNote.innerHTML = on
      ? '<span class="row gap-2"><span class="spinner" style="width:11px;height:11px"></span>Generating…</span>'
      : '';
  }

  function ask(question) {
    addMessage('user', question);
    scrollDown();

    const bubble = document.createElement('div');
    bubble.className = 'msg msg-bot';
    bubble.innerHTML =
      '<div class="msg-avatar">' +
      Icons.svg('sparkles', 'icon icon-sm') +
      '</div>' +
      '<div class="msg-content"><div class="msg-role">Assistant</div>' +
      '<div class="msg-body"><span class="typing"><span></span><span></span><span></span></span></div>' +
      '</div>';
    el.threadInner.appendChild(bubble);
    scrollDown();

    const body = bubble.querySelector('.msg-body');
    const content = bubble.querySelector('.msg-content');
    let answer = '';
    let citations = [];
    let started = false;
    let failed = false;

    setBusy(true);

    // Called when the user presses stop: the fetch reader just throws
    // AbortError and returns, so without this the caret blinks forever and
    // the partial answer never gets formatted.
    state.finalize = function () {
      body.classList.remove('caret');
      if (answer) {
        body.innerHTML = formatAnswer(answer);
        content.insertAdjacentHTML('beforeend', renderSources(citations));
        content.insertAdjacentHTML(
          'beforeend',
          '<div class="diag"><span class="diag-chip">stopped</span></div>'
        );
      } else {
        body.innerHTML = '<span class="muted">Stopped before any answer arrived.</span>';
      }
      state.finalize = null;
    };

    const payload = {
      query: question,
      session_id: Session.get(),
      include_context: false,
    };
    if (state.provider) payload.model = state.provider;

    state.stream = streamAsk(state.activeId, payload, {
      onSources: function (data) {
        citations = (data && data.citations) || [];
      },

      onToken: function (piece) {
        if (!started) {
          started = true;
          body.textContent = '';
          body.classList.add('caret');
        }
        answer += piece;
        // Plain text while streaming, so a half-written ** or ``` never
        // renders as broken markup. Markdown is applied once at the end.
        body.textContent = answer;
        scrollDown();
      },

      onError: function (detail) {
        failed = true;
        body.classList.remove('caret');
        body.innerHTML =
          '<span class="badge badge-danger">' +
          Icons.svg('alert', 'icon icon-sm') +
          'Failed</span> <span class="muted">' +
          escapeHtml(detail) +
          '</span>';
        toast(detail, 'error');
        state.finalize = null;
        setBusy(false);
        state.stream = null;
      },

      onDone: function (data) {
        if (failed) return;
        body.classList.remove('caret');

        if (!answer) {
          body.innerHTML =
            '<span class="muted">The assistant returned an empty answer.</span>';
        } else {
          body.innerHTML = formatAnswer(answer);
        }

        const list =
          data && data.citations && data.citations.length
            ? data.citations
            : citations;
        content.insertAdjacentHTML('beforeend', renderSources(list));

        if (data && data.trace_id) {
          content.insertAdjacentHTML(
            'beforeend',
            '<div class="diag"><span class="diag-chip mono">trace ' +
              escapeHtml(data.trace_id) +
              '</span></div>'
          );
        }

        state.finalize = null;
        setBusy(false);
        state.stream = null;
        scrollDown();
      },
    });
  }

  function submit() {
    if (state.busy) {
      if (state.stream) state.stream.abort();
      if (state.finalize) state.finalize();
      setBusy(false);
      state.stream = null;
      return;
    }
    if (!state.activeId) {
      toast('Select an assistant first.', 'warn');
      return;
    }
    const question = el.input.value.trim();
    if (!question) return;

    el.input.value = '';
    autosize();
    ask(question);
  }

  function autosize() {
    el.input.style.height = 'auto';
    el.input.style.height = Math.min(el.input.scrollHeight, 184) + 'px';
  }

  /* ========================================================= new / delete */

  function openNewBot() {
    const overlay = document.createElement('div');
    overlay.className = 'overlay';
    overlay.innerHTML =
      '<div class="modal" role="dialog" aria-modal="true">' +
      '<div class="modal-head"><div>' +
      '<h4>New assistant</h4>' +
      '<p class="muted" style="font-size:var(--fs-sm);margin-top:4px">' +
      'It gets its own documents and its own namespace in the index.</p>' +
      '</div>' +
      '<button class="btn btn-ghost btn-icon btn-sm" data-close aria-label="Close">' +
      Icons.svg('x', 'icon icon-sm') +
      '</button></div>' +
      '<div class="modal-body stack gap-4">' +
      '<div class="field">' +
      '<label class="label" for="botName">Name</label>' +
      '<input class="input" id="botName" placeholder="handbook-assistant" autocomplete="off" />' +
      '<span class="hint">Letters, digits, dot, dash and underscore. Up to 80 characters.</span>' +
      '</div>' +
      '<div class="row-between gap-3">' +
      '<div><div style="font-weight:550;font-size:var(--fs-sm)">Make it public</div>' +
      '<div class="hint">Anyone with the link can read its documents through chat. ' +
      'Leave this off unless you mean it.</div></div>' +
      '<label class="switch"><input type="checkbox" id="botPublic" />' +
      '<span class="switch-track"></span></label>' +
      '</div>' +
      '<div data-error></div>' +
      '</div>' +
      '<div class="modal-foot">' +
      '<button class="btn btn-secondary" data-close>Cancel</button>' +
      '<button class="btn btn-primary" data-create>Create</button>' +
      '</div></div>';

    el.modalHost.appendChild(overlay);

    const name = overlay.querySelector('#botName');
    const pub = overlay.querySelector('#botPublic');
    const errBox = overlay.querySelector('[data-error]');
    const createBtn = overlay.querySelector('[data-create]');

    const close = function () {
      document.removeEventListener('keydown', onKey);
      overlay.remove();
    };
    const onKey = function (e) {
      if (e.key === 'Escape') close();
    };

    const fail = function (message) {
      errBox.innerHTML =
        '<div class="row gap-2" style="align-items:flex-start;color:var(--danger);font-size:var(--fs-sm)">' +
        Icons.svg('alert', 'icon') +
        '<span>' +
        escapeHtml(message) +
        '</span></div>';
    };

    const create = async function () {
      const value = name.value.trim();
      errBox.innerHTML = '';

      if (!value) {
        fail('Give the assistant a name.');
        return;
      }
      if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/.test(value)) {
        fail(
          'Start with a letter or digit, then letters, digits, dot, dash or underscore.'
        );
        return;
      }

      createBtn.disabled = true;
      createBtn.innerHTML = '<span class="spinner"></span>Creating';

      try {
        const res = await API.createChatbot(value, pub.checked);
        toast('Created ' + value, 'success');
        close();
        await loadBots(res.chatbot_id);
        openPanel('docs');
      } catch (err) {
        fail(err.detail || err.message);
        createBtn.disabled = false;
        createBtn.textContent = 'Create';
      }
    };

    overlay.addEventListener('click', function (e) {
      if (e.target === overlay || e.target.closest('[data-close]')) close();
      if (e.target.closest('[data-create]')) create();
    });
    name.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') create();
    });
    document.addEventListener('keydown', onKey);

    setTimeout(function () {
      name.focus();
    }, 50);
  }

  /* ================================================================ panel */

  function openPanel(tab) {
    el.panel.classList.remove('hidden');
    el.shell.classList.add('has-panel');
    if (tab) switchTab(tab);
    if (tab === 'retrieval') loadRetrieval();
  }

  function closePanel() {
    el.panel.classList.add('hidden');
    el.shell.classList.remove('has-panel');
  }

  function switchTab(which) {
    document.querySelectorAll('[data-ptab]').forEach(function (t) {
      t.classList.toggle('is-active', t.dataset.ptab === which);
    });
    document
      .getElementById('tabDocs')
      .classList.toggle('hidden', which !== 'docs');
    document
      .getElementById('tabRetrieval')
      .classList.toggle('hidden', which !== 'retrieval');
  }

  /* ======================================================= mobile drawer */

  function openSidebar() {
    el.sidebar.classList.add('is-open');
    if (!document.getElementById('scrim')) {
      const scrim = document.createElement('div');
      scrim.className = 'scrim';
      scrim.id = 'scrim';
      scrim.addEventListener('click', closeSidebar);
      document.body.appendChild(scrim);
    }
  }

  function closeSidebar() {
    el.sidebar.classList.remove('is-open');
    const scrim = document.getElementById('scrim');
    if (scrim) scrim.remove();
  }

  /* ============================================================== wiring */

  el.sendBtn.addEventListener('click', submit);
  el.input.addEventListener('input', autosize);
  el.input.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  });

  document.getElementById('newBotBtn').addEventListener('click', openNewBot);
  document.getElementById('openSidebar').addEventListener('click', openSidebar);
  document.getElementById('closeSidebar').addEventListener('click', closeSidebar);
  document.getElementById('closePanel').addEventListener('click', closePanel);

  document.getElementById('panelToggle').addEventListener('click', function () {
    if (el.panel.classList.contains('hidden')) openPanel('docs');
    else closePanel();
  });

  document.querySelectorAll('[data-ptab]').forEach(function (tab) {
    tab.addEventListener('click', function () {
      switchTab(tab.dataset.ptab);
      if (tab.dataset.ptab === 'retrieval') loadRetrieval();
    });
  });

  document
    .getElementById('clearChatBtn')
    .addEventListener('click', async function () {
      if (!state.activeId) return;
      const ok = await confirmDialog({
        title: 'Clear this conversation?',
        body:
          'Your messages with this assistant are deleted. The indexed documents are untouched.',
        confirmLabel: 'Clear',
      });
      if (!ok) return;

      try {
        await API.clearHistory(state.activeId, Session.get());
        threadEmptyState();
        toast('Conversation cleared', 'success');
      } catch (err) {
        toast(err.detail || err.message, 'error');
      }
    });

  el.provider.addEventListener('change', function () {
    state.provider = el.provider.value;
  });

  document.getElementById('retrievalBtn').addEventListener('click', function () {
    openPanel('retrieval');
  });

  document
    .getElementById('copyLinkBtn')
    .addEventListener('click', async function () {
      const link = window.location.origin + '/chat?bot=' + encodeURIComponent(state.activeId);
      try {
        await navigator.clipboard.writeText(link);
        toast('Link copied', 'success');
      } catch (_) {
        // Clipboard access needs a secure context and can be denied.
        toast(link, 'info', 9000);
      }
    });

  document
    .getElementById('deleteBotBtn')
    .addEventListener('click', async function () {
      const bot = activeBot();
      if (!bot) return;

      const ok = await confirmDialog({
        title: 'Delete "' + bot.name + '"?',
        body:
          'Its documents, chat history and vectors are deleted. This cannot be undone.',
        confirmLabel: 'Delete',
      });
      if (!ok) return;

      try {
        const res = await API.deleteChatbot(bot.id);
        if (res && res.warning) toast(res.warning, 'warn', 8000);
        else toast('Deleted ' + bot.name, 'success');
        localStorage.removeItem(LAST_BOT);
        state.activeId = null;
        await loadBots();
      } catch (err) {
        toast(err.detail || err.message, 'error');
      }
    });

  /* uploads */
  el.dropzone.addEventListener('click', function () {
    el.fileInput.click();
  });
  el.fileInput.addEventListener('change', function () {
    if (el.fileInput.files && el.fileInput.files[0]) {
      upload(el.fileInput.files[0]);
      el.fileInput.value = '';
    }
  });
  ['dragenter', 'dragover'].forEach(function (evt) {
    el.dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      el.dropzone.classList.add('is-over');
    });
  });
  ['dragleave', 'drop'].forEach(function (evt) {
    el.dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      el.dropzone.classList.remove('is-over');
    });
  });
  el.dropzone.addEventListener('drop', function (e) {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files[0]) upload(files[0]);
  });

  /* citation chips jump to their source row */
  el.threadInner.addEventListener('click', function (e) {
    const chip = e.target.closest('.cite');
    if (!chip) return;
    const content = chip.closest('.msg-content');
    if (!content) return;
    const row = content.querySelector(
      '.source[data-source="' + chip.dataset.cite + '"]'
    );
    content.querySelectorAll('.cite').forEach(function (c) {
      c.classList.remove('is-active');
    });
    chip.classList.add('is-active');
    if (!row) return;
    content.querySelectorAll('.source').forEach(function (s) {
      s.classList.remove('is-highlight');
    });
    row.classList.add('is-highlight');
    row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  });

  /* Ctrl/Cmd+K focuses the composer */
  document.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      el.input.focus();
    }
  });

  /* =============================================================== start */

  async function loadProviders() {
    try {
      const data = await API.providers();
      const list = (data && data.providers) || [];
      el.provider.innerHTML = '';

      if (!list.length) {
        el.provider.innerHTML = '<option value="">No provider configured</option>';
        el.provider.disabled = true;
        return;
      }

      list.forEach(function (name) {
        const opt = document.createElement('option');
        opt.value = name;
        opt.textContent = name;
        if (name === data.default) opt.selected = true;
        el.provider.appendChild(opt);
      });
      state.provider = el.provider.value;
    } catch (err) {
      // 503 here means no API key is configured server-side. Say so plainly
      // rather than letting the first question fail mysteriously.
      el.provider.innerHTML = '<option value="">No provider configured</option>';
      el.provider.disabled = true;
      toast(
        err.detail ||
          'No language-model provider is configured on the server. Set an API key in .env.',
        'warn',
        8000
      );
    }
  }

  initChrome();
  loadProviders();
  loadBots();

  // Wider screens have room for the panel from the start.
  if (window.innerWidth >= 1280) openPanel('docs');
})();
