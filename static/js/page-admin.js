/* ==========================================================================
   Admin dashboard: KPIs, service health, assistants and accounts.

   /users and the visibility endpoint are host-admin only. A signed-in
   non-admin lands here with a working page and clear 403 notices rather than
   a wall of errors.
   ========================================================================== */

(function () {
  'use strict';

  if (!Auth.require()) return;

  const el = {
    kpis: document.getElementById('kpis'),
    health: document.getElementById('healthBody'),
    botRows: document.getElementById('botRows'),
    userRows: document.getElementById('userRows'),
    usersWrap: document.getElementById('usersWrap'),
  };

  const state = { bots: [], users: [], isAdmin: false };

  /* ---------------------------------------------------------------- utils */

  function notice(colspan, message, icon) {
    return (
      '<tr><td colspan="' +
      colspan +
      '"><div class="empty" style="padding:28px 16px">' +
      '<div class="empty-icon">' +
      Icons.svg(icon || 'info', 'icon') +
      '</div><p>' +
      escapeHtml(message) +
      '</p></div></td></tr>'
    );
  }

  function kpi(label, value, sub, icon) {
    return (
      '<div class="kpi">' +
      '<div class="kpi-label">' +
      Icons.svg(icon, 'icon icon-sm') +
      escapeHtml(label) +
      '</div>' +
      '<div class="kpi-value">' +
      escapeHtml(value) +
      '</div>' +
      (sub ? '<div class="kpi-sub">' + escapeHtml(sub) + '</div>' : '') +
      '</div>'
    );
  }

  /* --------------------------------------------------------------- health */

  // /health answers 503 when degraded, and the body is the interesting part,
  // so it is read directly instead of through api(), which throws on !ok.
  async function loadHealth() {
    let data = null;
    let reachable = true;

    try {
      const res = await fetch('/health');
      const text = await res.text();
      try {
        data = JSON.parse(text);
      } catch (_) {
        data = null;
      }
    } catch (_) {
      reachable = false;
    }

    if (!reachable || !data) {
      el.health.innerHTML =
        '<div class="row gap-2" style="color:var(--danger)">' +
        Icons.svg('alert', 'icon') +
        '<span>Could not reach the health endpoint.</span></div>';
      return;
    }

    const ok = data.status === 'ok';
    const vector = data.vector_store || {};
    const providers = data.providers || [];
    const retrieval = data.retrieval || {};

    const line = function (label, value, good) {
      return (
        '<div class="row-between" style="padding:7px 0;font-size:var(--fs-sm);border-top:1px solid var(--border)">' +
        '<span class="muted">' +
        escapeHtml(label) +
        '</span>' +
        (good === undefined
          ? '<span class="mono">' + escapeHtml(value) + '</span>'
          : '<span class="badge ' +
            (good ? 'badge-success' : 'badge-danger') +
            '">' +
            escapeHtml(value) +
            '</span>') +
        '</div>'
      );
    };

    el.health.innerHTML =
      '<div class="row-between wrap gap-3" style="margin-bottom:5px">' +
      '<div class="row gap-2">' +
      '<span class="badge ' +
      (ok ? 'badge-success' : 'badge-warn') +
      '"><span class="dot dot-pulse"></span>' +
      escapeHtml(data.status || 'unknown') +
      '</span>' +
      '<span class="muted" style="font-size:var(--fs-sm)">' +
      (ok
        ? 'Vector store reachable and a provider is configured.'
        : 'Running, but something the pipeline needs is missing.') +
      '</span>' +
      '</div></div>' +
      line(
        'Vector index',
        vector.index ? vector.index : '—',
        undefined
      ) +
      line(
        'Vector store',
        vector.reachable ? 'reachable' : 'unreachable',
        !!vector.reachable
      ) +
      (vector.error
        ? '<div class="hint" style="color:var(--danger);padding-bottom:6px">' +
          escapeHtml(vector.error) +
          '</div>'
        : '') +
      line(
        'LLM providers',
        providers.length ? providers.join(', ') : 'none configured',
        providers.length > 0
      ) +
      line('Hybrid search', retrieval.hybrid_search ? 'on' : 'off', !!retrieval.hybrid_search) +
      line('Rerank', retrieval.rerank ? 'on' : 'off', !!retrieval.rerank) +
      line(
        'Contextual retrieval',
        retrieval.contextual_retrieval ? 'on' : 'off',
        !!retrieval.contextual_retrieval
      );
  }

  /* ----------------------------------------------------------- assistants */

  function renderBots() {
    el.botRows.innerHTML = '';

    if (!state.bots.length) {
      el.botRows.innerHTML = notice(6, 'No assistants have been created yet.', 'bot');
      return;
    }

    state.bots.forEach(function (bot) {
      const files = Array.isArray(bot.files) ? bot.files.length : 0;
      const row = document.createElement('tr');

      row.innerHTML =
        '<td><div class="row gap-3" style="min-width:0">' +
        '<span class="bot-item-mark">' +
        escapeHtml(initials(bot.name)) +
        '</span>' +
        '<div style="min-width:0"><div class="truncate" style="font-weight:550">' +
        escapeHtml(bot.name) +
        '</div><div class="subtle mono" style="font-size:var(--fs-xs)">' +
        escapeHtml(bot.id) +
        '</div></div></div></td>' +
        '<td>' +
        (bot.user_id
          ? escapeHtml(bot.user_id)
          : '<span class="badge">unowned</span>') +
        '</td>' +
        '<td class="mono">' +
        files +
        '</td>' +
        '<td class="nowrap">' +
        escapeHtml(fmtDate(bot.date)) +
        '</td>' +
        '<td></td>' +
        '<td></td>';

      // visibility switch
      const visCell = row.children[4];
      const label = document.createElement('label');
      label.className = 'switch';
      label.title = state.isAdmin
        ? 'Toggle public access'
        : 'Only administrators can change visibility';
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = !!bot.is_public;
      box.disabled = !state.isAdmin;
      const track = document.createElement('span');
      track.className = 'switch-track';
      label.appendChild(box);
      label.appendChild(track);
      visCell.appendChild(label);

      box.addEventListener('change', function () {
        setVisibility(bot, box);
      });

      // delete
      const actionCell = row.children[5];
      actionCell.style.textAlign = 'right';
      const del = document.createElement('button');
      del.className = 'btn btn-ghost btn-icon btn-sm';
      del.title = 'Delete assistant';
      del.setAttribute('aria-label', 'Delete ' + bot.name);
      del.innerHTML = Icons.svg('trash', 'icon icon-sm');
      del.addEventListener('click', function () {
        removeBot(bot);
      });
      actionCell.appendChild(del);

      el.botRows.appendChild(row);
    });
  }

  async function setVisibility(bot, box) {
    const wanted = box.checked;

    if (wanted) {
      const ok = await confirmDialog({
        title: 'Make "' + bot.name + '" public?',
        body:
          'Anyone with the link will be able to query its documents without ' +
          'signing in, and read whatever those documents contain.',
        confirmLabel: 'Make public',
      });
      if (!ok) {
        box.checked = false;
        return;
      }
    }

    box.disabled = true;
    try {
      await API.setVisibility(bot.id, wanted);
      bot.is_public = wanted;
      toast(
        bot.name + ' is now ' + (wanted ? 'public' : 'private'),
        'success'
      );
      renderKpis();
    } catch (err) {
      box.checked = !wanted;
      toast(err.detail || err.message, 'error');
    }
    box.disabled = !state.isAdmin;
  }

  async function removeBot(bot) {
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
      await loadBots();
      renderKpis();
    } catch (err) {
      toast(err.detail || err.message, 'error');
    }
  }

  /* ---------------------------------------------------------------- users */

  function renderUsers() {
    el.userRows.innerHTML = '';

    if (!state.isAdmin) {
      el.userRows.innerHTML = notice(
        6,
        'Account management is restricted to the host administrator.',
        'lock'
      );
      return;
    }

    if (!state.users.length) {
      el.userRows.innerHTML = notice(6, 'No accounts found.', 'users');
      return;
    }

    state.users.forEach(function (user) {
      const row = document.createElement('tr');
      row.innerHTML =
        '<td><div class="row gap-3">' +
        '<span class="avatar">' +
        escapeHtml(initials(user.username)) +
        '</span>' +
        '<span style="font-weight:550">' +
        escapeHtml(user.username) +
        '</span></div></td>' +
        '<td class="muted">' +
        escapeHtml(user.email || '—') +
        '</td>' +
        '<td class="muted">' +
        escapeHtml(user.full_name || '—') +
        '</td>' +
        '<td>' +
        (user.is_host
          ? '<span class="badge badge-accent">host admin</span>'
          : '<span class="badge">user</span>') +
        '</td>' +
        '<td>' +
        (user.disabled
          ? '<span class="badge badge-danger">disabled</span>'
          : '<span class="badge badge-success">active</span>') +
        '</td>' +
        '<td></td>';

      const cell = row.children[5];
      cell.style.textAlign = 'right';

      if (user.is_host) {
        cell.innerHTML =
          '<span class="subtle" style="font-size:var(--fs-xs)">protected</span>';
      } else {
        const btn = document.createElement('button');
        btn.className =
          'btn btn-sm ' + (user.disabled ? 'btn-secondary' : 'btn-danger');
        btn.textContent = user.disabled ? 'Enable' : 'Disable';
        btn.addEventListener('click', function () {
          toggleUser(user, btn);
        });
        cell.appendChild(btn);
      }

      el.userRows.appendChild(row);
    });
  }

  async function toggleUser(user, btn) {
    const wanted = !user.disabled;

    if (wanted) {
      const ok = await confirmDialog({
        title: 'Disable "' + user.username + '"?',
        body: 'They will not be able to sign in. Their data is kept.',
        confirmLabel: 'Disable',
      });
      if (!ok) return;
    }

    btn.disabled = true;
    try {
      await API.setUserDisabled(user.username, wanted);
      user.disabled = wanted;
      toast(
        user.username + ' is now ' + (wanted ? 'disabled' : 'active'),
        'success'
      );
      renderUsers();
      renderKpis();
    } catch (err) {
      btn.disabled = false;
      toast(err.detail || err.message, 'error');
    }
  }

  /* ----------------------------------------------------------------- KPIs */

  function renderKpis() {
    const publicCount = state.bots.filter(function (b) {
      return b.is_public;
    }).length;
    const docs = state.bots.reduce(function (sum, b) {
      return sum + (Array.isArray(b.files) ? b.files.length : 0);
    }, 0);
    const disabled = state.users.filter(function (u) {
      return u.disabled;
    }).length;

    el.kpis.innerHTML =
      kpi('Assistants', fmtNumber(state.bots.length), publicCount + ' public', 'bot') +
      kpi('Documents', fmtNumber(docs), 'across all assistants', 'file') +
      kpi(
        'Accounts',
        state.isAdmin ? fmtNumber(state.users.length) : '—',
        state.isAdmin ? disabled + ' disabled' : 'admin only',
        'users'
      ) +
      kpi(
        'Public exposure',
        fmtNumber(publicCount),
        publicCount ? 'readable without sign-in' : 'nothing public',
        'globe'
      );
  }

  /* ---------------------------------------------------------------- load */

  async function loadBots() {
    try {
      const data = await API.chatbots();
      state.bots = (data && data.chatbots) || [];
    } catch (err) {
      state.bots = [];
      el.botRows.innerHTML = notice(6, err.detail || err.message, 'alert');
      return;
    }
    renderBots();
  }

  async function loadUsers() {
    try {
      const data = await API.users();
      state.users = (data && data.users) || [];
      state.isAdmin = true;
    } catch (err) {
      state.users = [];
      // 403 is the expected answer for a normal account, not a failure.
      state.isAdmin = false;
      if (err.status !== 403) {
        toast(err.detail || err.message, 'error');
      }
    }
    renderUsers();
  }

  async function loadAll() {
    await loadUsers(); // sets isAdmin, which the bot rows depend on
    await loadBots();
    renderKpis();
    loadHealth();
  }

  document.getElementById('refreshBtn').addEventListener('click', function () {
    loadAll();
  });

  initChrome();
  loadAll();
})();
