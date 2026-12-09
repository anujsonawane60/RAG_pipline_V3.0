/* ==========================================================================
   Shared front-end runtime
   --------------------------------------------------------------------------
   Every page loads this. It owns the things that must behave identically
   everywhere: theme, icons, toasts, auth storage, the fetch wrapper, and the
   answer formatter.

   The formatter is security-relevant. It escapes first and formats second, so
   a document (or an LLM repeating one) can never inject markup through an
   answer. Do not reorder those steps.
   ========================================================================== */

/* ------------------------------------------------------------------ theme */

const Theme = {
  KEY: 'rag_theme',

  get() {
    const saved = localStorage.getItem(this.KEY);
    if (saved === 'light' || saved === 'dark') return saved;
    return window.matchMedia('(prefers-color-scheme: light)').matches
      ? 'light'
      : 'dark';
  },

  set(mode) {
    localStorage.setItem(this.KEY, mode);
    document.documentElement.dataset.theme = mode;
    document.querySelectorAll('[data-theme-icon]').forEach((el) => {
      el.innerHTML = Icons.svg(mode === 'light' ? 'moon' : 'sun', 'icon');
    });
  },

  toggle() {
    this.set(this.get() === 'light' ? 'dark' : 'light');
  },
};

/* ------------------------------------------------------------------ icons */

const Icons = {
  paths: {
    spark: '<path d="M12 3v3m0 12v3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1M3 12h3m12 0h3M5.6 18.4l2.1-2.1m8.6-8.6 2.1-2.1"/><circle cx="12" cy="12" r="3.2"/>',
    bot: '<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 8V4M9 14h.01M15 14h.01M9 17.5h6"/>',
    chat: '<path d="M21 11.5a8.4 8.4 0 0 1-9 8.4 9.7 9.7 0 0 1-3.5-.6L3 21l1.7-5a8.1 8.1 0 0 1-.7-3.4 8.4 8.4 0 0 1 8.5-8.1 8.4 8.4 0 0 1 8.5 7.6z"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    trash: '<path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v5M14 11v5"/>',
    upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/>',
    file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M9 13h6M9 17h4"/>',
    settings: '<circle cx="12" cy="12" r="3"/><path d="M19.9 15.5a1.7 1.7 0 0 0 .3 1.9l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.2a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.9.4l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.9 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.2a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.4-1.9l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.9.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.2a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.9-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.9V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.2a1.7 1.7 0 0 0-1.5 1z"/>',
    logout: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/>',
    sun: '<circle cx="12" cy="12" r="4.2"/><path d="M12 2v2m0 16v2M4.2 4.2l1.4 1.4m12.8 12.8 1.4 1.4M2 12h2m16 0h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4"/>',
    moon: '<path d="M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10z"/>',
    users: '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8"/>',
    shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    layers: '<path d="m12 2 9 5-9 5-9-5 9-5zM3 12l9 5 9-5M3 17l9 5 9-5"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    checkCircle: '<circle cx="12" cy="12" r="9"/><path d="m8.5 12.5 2.5 2.5 4.5-5"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    alert: '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>',
    send: '<path d="M22 2 11 13M22 2l-7 20-4-9-9-4 20-7z"/>',
    panel: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M15 3v18"/>',
    menu: '<path d="M3 12h18M3 6h18M3 18h18"/>',
    chevronDown: '<path d="m6 9 6 6 6-6"/>',
    chevronRight: '<path d="m9 6 6 6-6 6"/>',
    copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    refresh: '<path d="M21 2v6h-6M3 22v-6h6"/><path d="M3.5 9a9 9 0 0 1 14.9-3.4L21 8M21 15a9 9 0 0 1-14.9 3.4L3 16"/>',
    eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/>',
    eyeOff: '<path d="M10.6 6.2A8.9 8.9 0 0 1 12 6c6.4 0 10 7 10 7a15.9 15.9 0 0 1-2.4 3.2M6.6 7.8A15.6 15.6 0 0 0 2 13s3.6 7 10 7a9 9 0 0 0 4-.9M3 3l18 18M10 10a3 3 0 0 0 4 4"/>',
    lock: '<rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/>',
    mail: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="m2.5 6 9.5 7 9.5-7"/>',
    user: '<path d="M19 21v-2a5 5 0 0 0-5-5h-4a5 5 0 0 0-5 5v2"/><circle cx="12" cy="7" r="4"/>',
    arrowRight: '<path d="M5 12h14M13 5l7 7-7 7"/>',
    database: '<ellipse cx="12" cy="5.5" rx="8" ry="3.2"/><path d="M4 5.5v6c0 1.8 3.6 3.2 8 3.2s8-1.4 8-3.2v-6M4 11.5v6c0 1.8 3.6 3.2 8 3.2s8-1.4 8-3.2v-6"/>',
    gauge: '<path d="M21 12a9 9 0 1 0-18 0"/><path d="m14.5 9.5-3 4.5"/><circle cx="12" cy="15" r="1.4"/>',
    book: '<path d="M2 4.5A2.5 2.5 0 0 1 4.5 2H11v18H4.5A2.5 2.5 0 0 0 2 22zM22 4.5A2.5 2.5 0 0 0 19.5 2H13v18h6.5a2.5 2.5 0 0 1 2.5 2z"/>',
    external: '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6M15 3h6v6M10 14 21 3"/>',
    globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a15 15 0 0 1 0 18A15 15 0 0 1 12 3z"/>',
    key: '<circle cx="7.5" cy="15.5" r="4.5"/><path d="m10.8 12.2 8-8M17 3l4 4-2.5 2.5-4-4z"/>',
    activity: '<path d="M22 12h-4l-3 8-4-16-3 8H2"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    sliders: '<path d="M4 20v-7M4 9V4M12 20v-9M12 7V4M20 20v-5M20 11V4M1 13h6M9 7h6M17 15h6"/>',
    zap: '<path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z"/>',
    filter: '<path d="M22 3H2l8 9.5V19l4 2v-8.5z"/>',
    sparkles: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
    stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    more: '<circle cx="12" cy="5" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="12" cy="19" r="1.6"/>',
  },

  svg(name, cls) {
    const body = this.paths[name] || '';
    return (
      '<svg class="' +
      (cls || 'icon') +
      '" viewBox="0 0 24 24" aria-hidden="true">' +
      body +
      '</svg>'
    );
  },

  // Replaces every <i data-icon="name"> placeholder with real inline SVG.
  // Keeps the markup readable without shipping a webfont or an icon CDN.
  hydrate(root) {
    (root || document).querySelectorAll('[data-icon]').forEach((el) => {
      const cls = el.getAttribute('class') || 'icon';
      el.outerHTML = this.svg(el.dataset.icon, cls);
    });
  },
};

/* ------------------------------------------------------------- escaping */

// The single source of truth for escaping. Also strips NUL, which the
// formatter uses as an internal placeholder delimiter.
function escapeHtml(value) {
  return String(value == null ? '' : value)
    .replace(/\u0000/g, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/* --------------------------------------------------------------- storage */

const Auth = {
  get token() {
    return localStorage.getItem('token');
  },
  get tokenType() {
    return localStorage.getItem('token_type') || 'bearer';
  },
  get username() {
    return localStorage.getItem('username');
  },

  save(token, tokenType, username) {
    localStorage.setItem('token', token);
    localStorage.setItem('token_type', tokenType || 'bearer');
    if (username) localStorage.setItem('username', username);
  },

  clear() {
    ['token', 'token_type', 'username'].forEach((k) =>
      localStorage.removeItem(k)
    );
  },

  get isAuthed() {
    return Boolean(this.token);
  },

  header() {
    if (!this.token) return null;
    const type = this.tokenType;
    return type.charAt(0).toUpperCase() + type.slice(1) + ' ' + this.token;
  },

  // Guard for pages that need a login. Returns false if it redirected.
  require() {
    if (this.isAuthed) return true;
    const next = encodeURIComponent(
      window.location.pathname + window.location.search
    );
    window.location.replace('/login?next=' + next);
    return false;
  },

  logout() {
    this.clear();
    window.location.href = '/';
  },
};

const Session = {
  KEY: 'rag_session_id',

  // Anonymous visitors still need a stable identity, otherwise the server
  // cannot keep one visitor's chat history out of another visitor's prompt.
  get() {
    let id = localStorage.getItem(this.KEY);
    if (!id) {
      id =
        window.crypto && window.crypto.randomUUID
          ? window.crypto.randomUUID()
          : 'sid-' +
            Date.now().toString(36) +
            '-' +
            Math.random().toString(36).slice(2, 10);
      localStorage.setItem(this.KEY, id);
    }
    return id;
  },

  reset() {
    localStorage.removeItem(this.KEY);
    return this.get();
  },
};

/* ------------------------------------------------------------ api client */

class ApiError extends Error {
  constructor(status, detail) {
    super(detail || 'Request failed');
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

// Pulls a human message out of FastAPI's several error shapes: a plain
// string detail, a Pydantic validation array, or neither.
function readDetail(payload, fallback) {
  if (!payload) return fallback;
  const d = payload.detail;
  if (typeof d === 'string') return d;
  if (Array.isArray(d)) {
    const first = d[0];
    if (first && first.msg) {
      const field = Array.isArray(first.loc) ? first.loc.slice(-1)[0] : '';
      return field ? field + ': ' + first.msg : first.msg;
    }
  }
  if (typeof payload.message === 'string') return payload.message;
  return fallback;
}

async function api(path, options) {
  const opts = options || {};
  const headers = Object.assign({}, opts.headers);

  if (opts.auth !== false) {
    const h = Auth.header();
    if (h) headers.Authorization = h;
  }

  let body = opts.body;
  if (opts.json !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(opts.json);
  }

  let res;
  try {
    res = await fetch(path, {
      method: opts.method || 'GET',
      headers,
      body,
      signal: opts.signal,
    });
  } catch (err) {
    if (err && err.name === 'AbortError') throw err;
    throw new ApiError(0, 'Cannot reach the server. Is it running?');
  }

  const text = await res.text();
  let payload = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch (_) {
      payload = null;
    }
  }

  if (!res.ok) {
    const detail = readDetail(payload, res.status + ' ' + res.statusText);
    if (res.status === 401 && opts.on401 !== 'throw' && Auth.isAuthed) {
      Auth.clear();
      toast('Your session expired. Please sign in again.', 'warn');
      setTimeout(() => window.location.replace('/login'), 900);
    }
    throw new ApiError(res.status, detail);
  }

  return payload;
}

/* Endpoint wrappers — one place to change if a route moves. */
const API = {
  // auth
  register: (data) =>
    api('/register', { method: 'POST', json: data, auth: false }),

  login(username, password) {
    const form = new URLSearchParams();
    form.set('username', username);
    form.set('password', password);
    // /token answers 401 for bad credentials, which must surface as a form
    // error rather than trigger the global "session expired" redirect.
    return api('/token', {
      method: 'POST',
      body: form,
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      auth: false,
      on401: 'throw',
    });
  },

  me: () => api('/users/me'),
  session: () => api('/session', { auth: false }),
  users: () => api('/users'),
  setUserDisabled: (username, disabled) =>
    api(
      '/users/' +
        encodeURIComponent(username) +
        (disabled ? '/disable' : '/enable'),
      { method: 'POST' }
    ),

  // chatbots
  providers: () => api('/providers', { auth: false }),
  chatbots: () => api('/chatbots'),
  publicChatbots: () => api('/public-chatbots', { auth: false }),
  chatbot: (id) => api('/chatbot/' + encodeURIComponent(id)),
  createChatbot: (name, isPublic) =>
    api('/chatbot/create', {
      method: 'POST',
      json: { name: name, is_public: !!isPublic },
    }),
  deleteChatbot: (id) =>
    api('/chatbot/' + encodeURIComponent(id), { method: 'DELETE' }),
  setVisibility: (id, isPublic) =>
    api('/chatbot/' + encodeURIComponent(id) + '/update-visibility', {
      method: 'POST',
      json: { is_public: !!isPublic },
    }),
  diagnostics: (id) => api('/chatbot/' + encodeURIComponent(id) + '/diagnostics'),

  // documents
  upload: (id, file) => {
    const fd = new FormData();
    fd.append('file', file);
    // No Content-Type header: the browser must set the multipart boundary.
    return api('/chatbot/' + encodeURIComponent(id) + '/upload', {
      method: 'POST',
      body: fd,
    });
  },
  deleteFile: (id, filename) =>
    api(
      '/chatbot/' +
        encodeURIComponent(id) +
        '/file/' +
        encodeURIComponent(filename),
      { method: 'DELETE' }
    ),

  // chat
  ask: (id, payload) =>
    api('/chatbot/' + encodeURIComponent(id) + '/ask', {
      method: 'POST',
      json: payload,
    }),

  history: (id, sessionId) =>
    api(
      '/chatbot/' +
        encodeURIComponent(id) +
        '/history' +
        (sessionId ? '?session_id=' + encodeURIComponent(sessionId) : '')
    ),

  clearHistory: (id, sessionId) =>
    api(
      '/chatbot/' +
        encodeURIComponent(id) +
        '/history' +
        (sessionId ? '?session_id=' + encodeURIComponent(sessionId) : ''),
      { method: 'DELETE' }
    ),

  health: () => api('/health', { auth: false }),
};

/* ------------------------------------------------------- SSE: ask/stream */

/**
 * Consume POST /chatbot/{id}/ask/stream.
 *
 * EventSource is not an option here: it only issues GET requests and cannot
 * carry an Authorization header, so the frames are parsed by hand off a
 * fetch body reader.
 *
 * handlers: { onSources, onToken, onDone, onError }
 * Returns an AbortController so the caller can stop generation.
 */
function streamAsk(chatbotId, payload, handlers) {
  const h = handlers || {};
  const controller = new AbortController();
  const headers = { 'Content-Type': 'application/json' };
  const auth = Auth.header();
  if (auth) headers.Authorization = auth;

  (async () => {
    let res;
    try {
      res = await fetch(
        '/chatbot/' + encodeURIComponent(chatbotId) + '/ask/stream',
        {
          method: 'POST',
          headers: headers,
          body: JSON.stringify(payload),
          signal: controller.signal,
        }
      );
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (h.onError) h.onError('Cannot reach the server. Is it running?');
      return;
    }

    if (!res.ok) {
      let text = '';
      try {
        text = await res.text();
      } catch (_) {
        text = '';
      }
      let parsed = null;
      try {
        parsed = JSON.parse(text);
      } catch (_) {
        parsed = null;
      }
      if (res.status === 401 && Auth.isAuthed) {
        Auth.clear();
        setTimeout(() => window.location.replace('/login'), 900);
      }
      if (h.onError) {
        h.onError(readDetail(parsed, res.status + ' ' + res.statusText));
      }
      return;
    }

    if (!res.body || !res.body.getReader) {
      if (h.onError) h.onError('This browser cannot read streaming responses.');
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let sawDone = false;

    const dispatch = (frame) => {
      let event = 'message';
      let data = '';
      frame.split('\n').forEach((line) => {
        const clean = line.replace(/\r$/, '');
        if (clean.indexOf('event:') === 0) event = clean.slice(6).trim();
        else if (clean.indexOf('data:') === 0) data += clean.slice(5).trim();
      });
      if (!data) return;

      let obj;
      try {
        obj = JSON.parse(data);
      } catch (_) {
        return;
      }

      if (event === 'sources') {
        if (h.onSources) h.onSources(obj);
      } else if (event === 'token') {
        if (h.onToken) h.onToken(obj.text || '');
      } else if (event === 'error') {
        if (h.onError) h.onError(obj.detail || 'Stream failed');
      } else if (event === 'done') {
        sawDone = true;
        if (h.onDone) h.onDone(obj);
      }
    };

    try {
      for (;;) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });

        let split;
        while ((split = buffer.indexOf('\n\n')) !== -1) {
          const frame = buffer.slice(0, split);
          buffer = buffer.slice(split + 2);
          if (frame.trim()) dispatch(frame);
        }
      }
      if (buffer.trim()) dispatch(buffer);
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (h.onError) h.onError('The connection dropped mid-answer.');
      return;
    }

    // A stream that ends without a `done` frame means the server died or a
    // proxy cut it. Tell the caller so the UI does not spin forever.
    if (!sawDone && h.onDone) h.onDone(null);
  })();

  return controller;
}

/* ----------------------------------------------------- answer formatting */

/**
 * Turn a model answer into safe HTML.
 *
 * Order matters: escape first, then add markup. Formatting before escaping
 * would let a poisoned document emit live tags through the answer, which is
 * exactly the stored-XSS bug this replaced.
 */
function formatAnswer(raw) {
  let text = escapeHtml(raw);

  // Park fenced code so markdown inside it is left alone.
  const blocks = [];
  text = text.replace(/```([\s\S]*?)```/g, function (_, code) {
    blocks.push(code.replace(/^\n/, '').replace(/\n$/, ''));
    return '\u0000B' + (blocks.length - 1) + '\u0000';
  });

  const spans = [];
  text = text.replace(/`([^`\n]+)`/g, function (_, code) {
    spans.push(code);
    return '\u0000S' + (spans.length - 1) + '\u0000';
  });

  // Links, restricted to http(s) so `javascript:` cannot sneak through. The
  // label and URL are already escaped, so quotes cannot break the attribute.
  text = text.replace(
    /\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
    function (_, label, url) {
      return (
        '<a href="' +
        url +
        '" target="_blank" rel="noopener noreferrer">' +
        label +
        '</a>'
      );
    }
  );

  text = text
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<em>$2</em>');

  // Citation markers become chips wired to the sources list below the answer.
  text = text.replace(/\[(\d{1,3})\]/g, function (_, n) {
    return (
      '<button type="button" class="cite" data-cite="' +
      n +
      '" title="Jump to source ' +
      n +
      '">' +
      n +
      '</button>'
    );
  });

  // Block structure, line by line: more predictable than one big regex.
  const out = [];
  let list = null; // 'ul' | 'ol' | null

  const closeList = function () {
    if (list) {
      out.push('</' + list + '>');
      list = null;
    }
  };

  text.split('\n').forEach(function (line) {
    const trimmed = line.trim();

    if (!trimmed) {
      closeList();
      return;
    }

    // A line that is only a parked code block must not be wrapped in <p>:
    // <pre> inside <p> is invalid and browsers silently restructure it.
    if (/^\u0000B\d+\u0000$/.test(trimmed)) {
      closeList();
      out.push(trimmed);
      return;
    }

    const heading = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      closeList();
      const level = Math.min(heading[1].length + 2, 6);
      out.push('<h' + level + '>' + heading[2] + '</h' + level + '>');
      return;
    }

    const bullet = trimmed.match(/^[-*•]\s+(.*)$/);
    if (bullet) {
      if (list !== 'ul') {
        closeList();
        out.push('<ul>');
        list = 'ul';
      }
      out.push('<li>' + bullet[1] + '</li>');
      return;
    }

    const numbered = trimmed.match(/^(\d{1,3})[.)]\s+(.*)$/);
    if (numbered) {
      if (list !== 'ol') {
        closeList();
        out.push('<ol>');
        list = 'ol';
      }
      out.push('<li>' + numbered[2] + '</li>');
      return;
    }

    closeList();
    out.push('<p>' + trimmed + '</p>');
  });

  closeList();
  let html = out.join('');

  // Restore the parked code.
  html = html.replace(/\u0000S(\d+)\u0000/g, function (_, i) {
    return '<code>' + spans[+i] + '</code>';
  });
  html = html.replace(/\u0000B(\d+)\u0000/g, function (_, i) {
    return '<pre><code>' + blocks[+i] + '</code></pre>';
  });

  return html;
}

/* Sources list under an answer. `citations` comes from AnswerResponse. */
function renderSources(citations) {
  if (!citations || !citations.length) return '';

  const items = citations
    .map(function (c) {
      const num = escapeHtml(c.number == null ? '?' : c.number);
      const where = [];
      if (c.page !== null && c.page !== undefined && c.page !== '') {
        where.push('p. ' + escapeHtml(c.page));
      }
      if (c.heading) where.push(escapeHtml(c.heading));
      const score =
        typeof c.score === 'number'
          ? '<span class="badge">' + c.score.toFixed(2) + '</span>'
          : '';

      return (
        '<button type="button" class="source" data-source="' +
        num +
        '">' +
        '<span class="source-num">' +
        num +
        '</span>' +
        '<span class="grow truncate">' +
        escapeHtml(c.source || c.citation || 'Unknown source') +
        (where.length
          ? '<span class="subtle"> &middot; ' + where.join(' &middot; ') + '</span>'
          : '') +
        '</span>' +
        score +
        '</button>'
      );
    })
    .join('');

  return (
    '<div class="sources">' +
    '<div class="eyebrow">' +
    citations.length +
    (citations.length === 1 ? ' source' : ' sources') +
    '</div>' +
    '<div class="sources-list">' +
    items +
    '</div>' +
    '</div>'
  );
}

/* Compact retrieval telemetry, from RetrievalDiagnostics. */
function renderDiagnostics(d) {
  if (!d) return '';

  const chip = function (label, value, icon) {
    return (
      '<span class="diag-chip">' +
      (icon ? Icons.svg(icon, 'icon icon-sm') : '') +
      escapeHtml(label) +
      (value === undefined || value === null || value === ''
        ? ''
        : ' ' + escapeHtml(value)) +
      '</span>'
    );
  };

  const chips = [];
  const total = d.timings_ms && d.timings_ms.total;
  if (typeof total === 'number') {
    chips.push(chip('', Math.round(total) + 'ms', 'clock'));
  }
  if (d.cached) chips.push(chip('cached', '', 'zap'));
  if (d.hybrid) chips.push(chip('hybrid', '', 'layers'));
  if (d.reranked) chips.push(chip('reranked', '', 'filter'));
  if (d.query_variants > 1) chips.push(chip('variants', d.query_variants, 'search'));
  if (d.candidates) chips.push(chip('candidates', d.candidates, 'database'));
  if (d.sources_used) chips.push(chip('used', d.sources_used, 'file'));
  if (typeof d.top_score === 'number') {
    chips.push(chip('top', d.top_score.toFixed(2), 'gauge'));
  }
  if (d.grade) chips.push(chip('grade', d.grade, 'checkCircle'));
  if (d.corrective_retries) {
    chips.push(chip('retries', d.corrective_retries, 'refresh'));
  }
  if (d.abstained) chips.push(chip('abstained', '', 'alert'));
  const tokens = (d.input_tokens || 0) + (d.output_tokens || 0);
  if (tokens) chips.push(chip('tok', tokens, 'activity'));
  if (typeof d.cost_usd === 'number' && d.cost_usd > 0) {
    chips.push(chip('', '$' + d.cost_usd.toFixed(5), 'key'));
  }

  if (!chips.length) return '';
  return '<div class="diag">' + chips.join('') + '</div>';
}

/* ----------------------------------------------------------------- toasts */

function toast(message, kind, timeout) {
  let host = document.querySelector('.toasts');
  if (!host) {
    host = document.createElement('div');
    host.className = 'toasts';
    host.setAttribute('role', 'status');
    host.setAttribute('aria-live', 'polite');
    document.body.appendChild(host);
  }

  const icons = {
    success: 'checkCircle',
    error: 'alert',
    warn: 'alert',
    info: 'info',
  };
  const type = kind || 'info';

  const el = document.createElement('div');
  el.className = 'toast is-' + type;
  el.innerHTML =
    Icons.svg(icons[type] || 'info', 'icon') +
    '<div class="grow">' +
    escapeHtml(message) +
    '</div>';
  host.appendChild(el);

  const life = timeout || (type === 'error' ? 6500 : 3800);
  setTimeout(function () {
    el.classList.add('is-out');
    setTimeout(function () {
      el.remove();
    }, 180);
  }, life);

  return el;
}

/* ----------------------------------------------------------------- dialog */

/** Promise-based replacement for window.confirm, so it matches the theme. */
function confirmDialog(opts) {
  const o = opts || {};
  return new Promise(function (resolve) {
    const overlay = document.createElement('div');
    overlay.className = 'overlay';
    overlay.innerHTML =
      '<div class="modal" role="dialog" aria-modal="true">' +
      '<div class="modal-head"><div>' +
      '<h4>' +
      escapeHtml(o.title || 'Are you sure?') +
      '</h4>' +
      (o.body
        ? '<p class="muted" style="font-size:var(--fs-sm);margin-top:5px">' +
          escapeHtml(o.body) +
          '</p>'
        : '') +
      '</div></div>' +
      '<div class="modal-foot">' +
      '<button class="btn btn-secondary" data-act="cancel">' +
      escapeHtml(o.cancelLabel || 'Cancel') +
      '</button>' +
      '<button class="btn ' +
      (o.danger === false ? 'btn-primary' : 'btn-danger') +
      '" data-act="ok">' +
      escapeHtml(o.confirmLabel || 'Delete') +
      '</button>' +
      '</div></div>';

    const finish = function (value) {
      document.removeEventListener('keydown', onKey);
      overlay.remove();
      resolve(value);
    };
    const onKey = function (e) {
      if (e.key === 'Escape') finish(false);
      if (e.key === 'Enter') finish(true);
    };

    overlay.addEventListener('click', function (e) {
      if (e.target === overlay) {
        finish(false);
        return;
      }
      const act = e.target.closest('[data-act]');
      if (act) finish(act.dataset.act === 'ok');
    });
    document.addEventListener('keydown', onKey);

    document.body.appendChild(overlay);
    const ok = overlay.querySelector('[data-act="ok"]');
    if (ok) ok.focus();
  });
}

/* ----------------------------------------------------------------- misc */

function fmtDate(value) {
  if (!value) return 'Unknown';
  // Stored as "YYYY-MM-DD HH:MM:SS" in UTC, which Safari will not parse
  // without the separator and zone made explicit.
  const iso = String(value).replace(' ', 'T');
  const d = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + 'Z');
  if (isNaN(d.getTime())) return String(value);
  return d.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

function fmtNumber(n) {
  if (typeof n !== 'number' || !isFinite(n)) return '0';
  return n.toLocaleString();
}

function initials(name) {
  const s = String(name || '?').trim();
  if (!s) return '?';
  const parts = s.split(/[\s._-]+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return s.slice(0, 2).toUpperCase();
}

/** Closes any open [data-menu] when clicking elsewhere or pressing Escape. */
function wireMenus() {
  document.addEventListener('click', function (e) {
    const trigger = e.target.closest('[data-menu-toggle]');
    document.querySelectorAll('[data-menu]').forEach(function (menu) {
      const own = trigger && trigger.dataset.menuToggle === menu.dataset.menu;
      if (own) menu.classList.toggle('hidden');
      else if (!e.target.closest('[data-menu]')) menu.classList.add('hidden');
    });
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') {
      document.querySelectorAll('[data-menu]').forEach(function (m) {
        m.classList.add('hidden');
      });
    }
  });
}

/** Shared page bootstrap: icons, theme button, menus, identity. */
function initChrome() {
  Icons.hydrate(document);
  Theme.set(Theme.get());
  wireMenus();

  document.querySelectorAll('[data-theme-toggle]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      Theme.toggle();
    });
  });
  document.querySelectorAll('[data-logout]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      Auth.logout();
    });
  });

  const name = Auth.username;
  document.querySelectorAll('[data-username]').forEach(function (el) {
    el.textContent = name || 'Guest';
  });
  document.querySelectorAll('[data-initials]').forEach(function (el) {
    el.textContent = initials(name);
  });
  document.querySelectorAll('[data-authed]').forEach(function (el) {
    const want = el.dataset.authed !== 'false';
    el.classList.toggle('hidden', want !== Auth.isAuthed);
  });
}
