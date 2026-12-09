/* ==========================================================================
   Sign in / create account.
   ========================================================================== */

(function () {
  'use strict';

  const MIN_PASSWORD = 10; // matches Config.MIN_PASSWORD_LENGTH on the server

  const forms = {
    signin: document.getElementById('signinForm'),
    signup: document.getElementById('signupForm'),
  };
  const errors = {
    signin: document.getElementById('signinError'),
    signup: document.getElementById('signupError'),
  };

  /* --------------------------------------------------------------- where */

  const params = new URLSearchParams(window.location.search);

  // Only same-origin paths are honoured, so ?next= cannot be used to bounce
  // a freshly signed-in user to another site.
  function safeNext() {
    const raw = params.get('next');
    if (!raw) return '/chat';
    if (raw.charAt(0) !== '/' || raw.indexOf('//') === 0) return '/chat';
    return raw;
  }

  function go() {
    window.location.replace(safeNext());
  }

  /* ---------------------------------------------------------------- tabs */

  function show(which) {
    Object.keys(forms).forEach(function (key) {
      forms[key].classList.toggle('hidden', key !== which);
      hideError(key);
    });
    document.querySelectorAll('[data-tab]').forEach(function (tab) {
      tab.classList.toggle('is-active', tab.dataset.tab === which);
    });
    const first = forms[which].querySelector('input');
    if (first) first.focus();
  }

  document.querySelectorAll('[data-tab]').forEach(function (tab) {
    tab.addEventListener('click', function () {
      show(tab.dataset.tab);
    });
  });
  document.querySelectorAll('[data-goto]').forEach(function (link) {
    link.addEventListener('click', function (e) {
      e.preventDefault();
      show(link.dataset.goto);
    });
  });

  /* -------------------------------------------------------------- errors */

  function showError(which, message) {
    const el = errors[which];
    el.className = 'card';
    el.style.cssText =
      'padding:10px 12px;border-color:transparent;background:var(--danger-soft)';
    el.innerHTML =
      '<div class="row gap-2" style="align-items:flex-start;color:var(--danger);font-size:var(--fs-sm)">' +
      Icons.svg('alert', 'icon') +
      '<span>' +
      escapeHtml(message) +
      '</span></div>';
  }

  function hideError(which) {
    errors[which].className = 'hidden';
    errors[which].innerHTML = '';
  }

  function busy(form, on, label) {
    const btn = form.querySelector('button[type="submit"]');
    btn.disabled = on;
    btn.innerHTML = on
      ? '<span class="spinner"></span>' + escapeHtml(label)
      : escapeHtml(label);
  }

  /* ------------------------------------------------------ password reveal */

  document.querySelectorAll('[data-reveal]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      const input = document.getElementById(btn.dataset.reveal);
      const hidden = input.type === 'password';
      input.type = hidden ? 'text' : 'password';
      btn.innerHTML = Icons.svg(hidden ? 'eyeOff' : 'eye', 'icon icon-sm');
      btn.setAttribute('aria-label', hidden ? 'Hide password' : 'Show password');
      input.focus();
    });
  });

  /* ----------------------------------------------------- strength meter */

  const pwInput = document.getElementById('regPass');
  const pwBar = document.getElementById('pwBar');
  const pwHint = document.getElementById('pwHint');

  pwInput.addEventListener('input', function () {
    const value = pwInput.value;

    // Deliberately simple: length does most of the work, variety adds a
    // little. This is a hint for the user, not the server's policy.
    let score = 0;
    if (value.length >= MIN_PASSWORD) score += 2;
    else if (value.length >= 6) score += 1;
    if (/[a-z]/.test(value) && /[A-Z]/.test(value)) score += 1;
    if (/\d/.test(value)) score += 1;
    if (/[^A-Za-z0-9]/.test(value)) score += 1;
    if (value.length >= 16) score += 1;

    const pct = Math.min(100, Math.round((score / 6) * 100));
    pwBar.style.width = pct + '%';

    if (!value.length) {
      pwBar.style.background = 'var(--accent)';
      pwHint.textContent = 'At least ' + MIN_PASSWORD + ' characters.';
      return;
    }

    if (value.length < MIN_PASSWORD) {
      pwBar.style.background = 'var(--danger)';
      pwHint.textContent =
        'Too short — ' + (MIN_PASSWORD - value.length) + ' more to go.';
    } else if (score <= 3) {
      pwBar.style.background = 'var(--warn)';
      pwHint.textContent = 'Acceptable. Mixed case or a symbol would help.';
    } else {
      pwBar.style.background = 'var(--success)';
      pwHint.textContent = 'Strong.';
    }
  });

  /* -------------------------------------------------------------- submit */

  forms.signin.addEventListener('submit', async function (e) {
    e.preventDefault();
    hideError('signin');

    const username = document.getElementById('loginUser').value.trim();
    const password = document.getElementById('loginPass').value;

    if (!username || !password) {
      showError('signin', 'Enter your username and password.');
      return;
    }

    busy(forms.signin, true, 'Signing in');
    try {
      const data = await API.login(username, password);
      Auth.save(data.access_token, data.token_type, username);
      toast('Signed in', 'success');
      go();
    } catch (err) {
      // The server answers identically for an unknown user and a wrong
      // password; the copy here must not imply otherwise.
      showError(
        'signin',
        err.status === 401
          ? 'Those credentials were not accepted.'
          : err.detail || err.message
      );
      busy(forms.signin, false, 'Sign in');
    }
  });

  forms.signup.addEventListener('submit', async function (e) {
    e.preventDefault();
    hideError('signup');

    const payload = {
      username: document.getElementById('regUser').value.trim(),
      email: document.getElementById('regEmail').value.trim(),
      password: document.getElementById('regPass').value,
      full_name: document.getElementById('regName').value.trim() || null,
    };

    if (payload.username.length < 3) {
      showError('signup', 'Usernames must be at least 3 characters.');
      return;
    }
    if (!/^[A-Za-z0-9._-]+$/.test(payload.username)) {
      showError(
        'signup',
        'Usernames may contain only letters, digits, dot, dash and underscore.'
      );
      return;
    }
    if (payload.email.indexOf('@') < 1) {
      showError('signup', 'Enter a valid email address.');
      return;
    }
    if (payload.password.length < MIN_PASSWORD) {
      showError(
        'signup',
        'Passwords must be at least ' + MIN_PASSWORD + ' characters.'
      );
      return;
    }

    busy(forms.signup, true, 'Creating account');
    try {
      await API.register(payload);
    } catch (err) {
      showError('signup', err.detail || err.message);
      busy(forms.signup, false, 'Create account');
      return;
    }

    // Registered, so sign straight in rather than making them retype it.
    try {
      const data = await API.login(payload.username, payload.password);
      Auth.save(data.access_token, data.token_type, payload.username);
      toast('Account created', 'success');
      go();
    } catch (_) {
      toast('Account created. Please sign in.', 'success');
      busy(forms.signup, false, 'Create account');
      document.getElementById('loginUser').value = payload.username;
      show('signin');
    }
  });

  /* --------------------------------------------------------------- start */

  initChrome();

  // Already signed in? Nothing to do here.
  if (Auth.isAuthed) {
    go();
    return;
  }

  show(params.get('register') === 'true' ? 'signup' : 'signin');
})();
