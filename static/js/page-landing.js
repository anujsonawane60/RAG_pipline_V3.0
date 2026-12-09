/* ==========================================================================
   Landing page: list public assistants and let anonymous visitors chat with
   one in an overlay. Streaming, citations and diagnostics behave exactly as
   they do in the signed-in workspace.
   ========================================================================== */

(function () {
  'use strict';

  const listEl = document.getElementById('publicList');
  const hostEl = document.getElementById('chatHost');

  let provider = null; // default provider reported by the server
  let stream = null; // in-flight AbortController
  let finalize = null; // tidies a partially streamed answer when stopped

  /* ------------------------------------------------------- assistant list */

  function card(bot) {
    const files = Array.isArray(bot.files) ? bot.files.length : 0;
    const el = document.createElement('article');
    el.className = 'card card-pad card-hover';
    el.innerHTML =
      '<div class="row-between gap-3" style="align-items:flex-start">' +
      '<div class="row gap-3" style="align-items:flex-start;min-width:0">' +
      '<span class="bot-item-mark">' +
      escapeHtml(initials(bot.name)) +
      '</span>' +
      '<div style="min-width:0">' +
      '<div style="font-weight:600" class="truncate">' +
      escapeHtml(bot.name) +
      '</div>' +
      '<div class="subtle" style="font-size:var(--fs-xs)">' +
      files +
      (files === 1 ? ' document' : ' documents') +
      ' &middot; ' +
      escapeHtml(fmtDate(bot.date)) +
      '</div>' +
      '</div></div>' +
      '<span class="badge badge-success"><span class="dot"></span>Public</span>' +
      '</div>' +
      '<button class="btn btn-secondary btn-block" style="margin-top:14px">' +
      Icons.svg('chat', 'icon icon-sm') +
      'Ask a question</button>';

    el.querySelector('button').addEventListener('click', function () {
      openChat(bot);
    });
    return el;
  }

  function emptyState(title, body) {
    const el = document.createElement('div');
    el.className = 'card';
    el.style.gridColumn = '1 / -1';
    el.innerHTML =
      '<div class="empty">' +
      '<div class="empty-icon">' +
      Icons.svg('globe', 'icon') +
      '</div>' +
      '<strong>' +
      escapeHtml(title) +
      '</strong>' +
      '<p>' +
      escapeHtml(body) +
      '</p>' +
      '</div>';
    return el;
  }

  async function loadPublic() {
    try {
      const data = await API.publicChatbots();
      const bots = (data && data.chatbots) || [];
      listEl.innerHTML = '';

      if (!bots.length) {
        listEl.appendChild(
          emptyState(
            'No public assistants yet',
            'An administrator can publish one from the admin dashboard. Sign in to build your own.'
          )
        );
        return;
      }

      bots.forEach(function (bot) {
        listEl.appendChild(card(bot));
      });
    } catch (err) {
      listEl.innerHTML = '';
      listEl.appendChild(
        emptyState('Could not load assistants', err.detail || err.message)
      );
    }
  }

  async function loadProvider() {
    try {
      const data = await API.providers();
      provider = (data && data.default) || null;
    } catch (_) {
      // /providers answers 503 when no key is configured. Asking will fail
      // with a clear message, so there is nothing useful to do here.
      provider = null;
    }
  }

  /* --------------------------------------------------------- chat overlay */

  function openChat(bot) {
    const overlay = document.createElement('div');
    overlay.className = 'overlay';
    overlay.innerHTML =
      '<div class="modal modal-lg" role="dialog" aria-modal="true" aria-label="Chat with ' +
      escapeHtml(bot.name) +
      '" style="height:min(680px,calc(100vh - 40px))">' +
      '<div class="modal-head">' +
      '<div class="row gap-3" style="min-width:0">' +
      '<span class="bot-item-mark">' +
      escapeHtml(initials(bot.name)) +
      '</span>' +
      '<div style="min-width:0">' +
      '<h4 class="truncate">' +
      escapeHtml(bot.name) +
      '</h4>' +
      '<div class="subtle" style="font-size:var(--fs-xs)">Public assistant</div>' +
      '</div></div>' +
      '<button class="btn btn-ghost btn-icon" data-close aria-label="Close">' +
      Icons.svg('x', 'icon') +
      '</button>' +
      '</div>' +
      '<div class="thread" style="flex:1"><div class="thread-inner" data-thread></div></div>' +
      '<div class="composer-wrap" style="padding:10px 16px 14px">' +
      '<div class="composer">' +
      '<textarea rows="1" placeholder="Ask about this assistant&#39;s documents…" data-input></textarea>' +
      '<button class="send-btn" data-send aria-label="Send">' +
      Icons.svg('send', 'icon icon-sm') +
      '</button>' +
      '</div>' +
      '<div class="composer-meta">' +
      '<span><kbd>Enter</kbd> to send &middot; <kbd>Shift</kbd>+<kbd>Enter</kbd> for a new line</span>' +
      '<button class="btn btn-ghost btn-sm" data-clear>Clear</button>' +
      '</div></div></div>';

    hostEl.appendChild(overlay);

    const thread = overlay.querySelector('[data-thread]');
    const input = overlay.querySelector('[data-input]');
    const sendBtn = overlay.querySelector('[data-send]');

    const close = function () {
      if (stream) {
        stream.abort();
        stream = null;
      }
      finalize = null;
      document.removeEventListener('keydown', onKey);
      overlay.remove();
    };
    const onKey = function (e) {
      if (e.key === 'Escape') close();
    };

    overlay.addEventListener('click', function (e) {
      if (e.target === overlay) close();
      if (e.target.closest('[data-close]')) close();
    });
    document.addEventListener('keydown', onKey);

    // Citation chips scroll to and highlight their source row.
    thread.addEventListener('click', function (e) {
      const chip = e.target.closest('.cite');
      if (!chip) return;
      const msg = chip.closest('.msg-content');
      if (!msg) return;
      const row = msg.querySelector('.source[data-source="' + chip.dataset.cite + '"]');
      if (!row) return;
      msg.querySelectorAll('.source').forEach(function (s) {
        s.classList.remove('is-highlight');
      });
      row.classList.add('is-highlight');
      row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    });

    greet(thread, bot);
    wireComposer({ thread: thread, input: input, sendBtn: sendBtn, bot: bot, overlay: overlay });

    overlay.querySelector('[data-clear]').addEventListener('click', async function () {
      try {
        await API.clearHistory(bot.id, Session.get());
      } catch (_) {
        // Nothing persisted yet is not an error worth surfacing.
      }
      thread.innerHTML = '';
      greet(thread, bot);
    });

    loadHistory(thread, bot);
    setTimeout(function () {
      input.focus();
    }, 60);
  }

  function greet(thread, bot) {
    const el = document.createElement('div');
    el.className = 'empty';
    el.innerHTML =
      '<div class="empty-icon">' +
      Icons.svg('sparkles', 'icon') +
      '</div><strong>Ask ' +
      escapeHtml(bot.name) +
      ' anything</strong><p>Answers come only from this assistant&#39;s documents, with citations you can check.</p>';
    thread.appendChild(el);
  }

  async function loadHistory(thread, bot) {
    try {
      const data = await API.history(bot.id, Session.get());
      const turns = (data && data.history) || [];
      if (!turns.length) return;
      thread.innerHTML = '';
      turns.forEach(function (t) {
        addMessage(thread, 'user', t.query);
        addMessage(thread, 'bot', t.answer, t.citations);
      });
      scrollThread(thread);
    } catch (_) {
      // An anonymous visitor with no prior history is the normal case.
    }
  }

  /* ----------------------------------------------------------- rendering */

  function addMessage(thread, role, text, citations, diagnostics) {
    const placeholder = thread.querySelector('.empty');
    if (placeholder) placeholder.remove();

    const el = document.createElement('div');
    el.className = 'msg msg-' + role;
    el.innerHTML =
      '<div class="msg-avatar">' +
      Icons.svg(role === 'user' ? 'user' : 'sparkles', 'icon icon-sm') +
      '</div>' +
      '<div class="msg-content">' +
      '<div class="msg-role">' +
      (role === 'user' ? 'You' : 'Assistant') +
      '</div>' +
      '<div class="msg-body"></div>' +
      '</div>';

    const body = el.querySelector('.msg-body');
    if (role === 'user') {
      // A user's own text is never formatted, only escaped.
      body.textContent = text;
    } else {
      body.innerHTML = formatAnswer(text);
      const content = el.querySelector('.msg-content');
      content.insertAdjacentHTML('beforeend', renderSources(citations));
      content.insertAdjacentHTML('beforeend', renderDiagnostics(diagnostics));
    }

    thread.appendChild(el);
    return el;
  }

  function scrollThread(thread) {
    const box = thread.closest('.thread');
    if (box) box.scrollTop = box.scrollHeight;
  }

  /* ----------------------------------------------------------- composing */

  function wireComposer(ctx) {
    const input = ctx.input;
    const sendBtn = ctx.sendBtn;
    let busy = false;

    const autosize = function () {
      input.style.height = 'auto';
      input.style.height = Math.min(input.scrollHeight, 184) + 'px';
    };

    const setBusy = function (value) {
      busy = value;
      sendBtn.disabled = value;
      sendBtn.innerHTML = value
        ? Icons.svg('stop', 'icon icon-sm')
        : Icons.svg('send', 'icon icon-sm');
      sendBtn.setAttribute('aria-label', value ? 'Stop generating' : 'Send');
      if (value) sendBtn.disabled = false; // allow stopping
    };

    const submit = function () {
      if (busy) {
        if (stream) stream.abort();
        if (finalize) finalize();
        setBusy(false);
        stream = null;
        return;
      }
      const question = input.value.trim();
      if (!question) return;

      input.value = '';
      autosize();
      ask(ctx, question, setBusy);
    };

    input.addEventListener('input', autosize);
    input.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        submit();
      }
    });
    sendBtn.addEventListener('click', submit);
  }

  function ask(ctx, question, setBusy) {
    const thread = ctx.thread;

    addMessage(thread, 'user', question);
    scrollThread(thread);

    // Pending bubble: typing dots until the first token lands.
    const bubble = document.createElement('div');
    bubble.className = 'msg msg-bot';
    bubble.innerHTML =
      '<div class="msg-avatar">' +
      Icons.svg('sparkles', 'icon icon-sm') +
      '</div>' +
      '<div class="msg-content">' +
      '<div class="msg-role">Assistant</div>' +
      '<div class="msg-body"><span class="typing"><span></span><span></span><span></span></span></div>' +
      '</div>';
    thread.appendChild(bubble);
    scrollThread(thread);

    const body = bubble.querySelector('.msg-body');
    const content = bubble.querySelector('.msg-content');
    let answer = '';
    let citations = [];
    let started = false;
    let failed = false;

    setBusy(true);

    // Pressing stop aborts the fetch reader, which returns without calling
    // onDone; this formats whatever arrived instead of leaving a live caret.
    finalize = function () {
      body.classList.remove('caret');
      if (answer) {
        body.innerHTML = formatAnswer(answer);
        content.insertAdjacentHTML('beforeend', renderSources(citations));
      } else {
        body.innerHTML =
          '<span class="muted">Stopped before any answer arrived.</span>';
      }
      finalize = null;
    };

    const payload = {
      query: question,
      session_id: Session.get(),
      include_context: false,
    };
    if (provider) payload.model = provider;

    stream = streamAsk(ctx.bot.id, payload, {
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
        // Plain text while streaming — markdown is applied once at the end,
        // so a half-written ** or ``` never renders as broken markup.
        body.textContent = answer;
        scrollThread(thread);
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
        finalize = null;
        setBusy(false);
        stream = null;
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

        const fromDone = data && data.citations && data.citations.length
          ? data.citations
          : citations;
        content.insertAdjacentHTML('beforeend', renderSources(fromDone));

        finalize = null;
        setBusy(false);
        stream = null;
        scrollThread(thread);
      },
    });
  }

  /* --------------------------------------------------------------- start */

  initChrome();
  loadProvider();
  loadPublic();

  // Smooth in-page nav without losing the sticky header offset.
  document.querySelectorAll('a[href^="#"]').forEach(function (a) {
    a.addEventListener('click', function (e) {
      const target = document.querySelector(a.getAttribute('href'));
      if (!target) return;
      e.preventDefault();
      const top = target.getBoundingClientRect().top + window.scrollY - 70;
      window.scrollTo({ top: top, behavior: 'smooth' });
    });
  });
})();
