/* Show / hide toggle (eye icon) for every password field on the page. */
(function () {
  function eye(open) {
    return open
      ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3"/></svg>'
      : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-7 11-7a11 11 0 0 1 5.1 1.2M23 12s-4 7-11 7a11 11 0 0 1-5.1-1.2"/><path d="M9.9 9.9a3 3 0 0 0 4.2 4.2"/><path d="M3 3l18 18"/></svg>';
  }
  function enhance(input) {
    if (input.dataset.pwEnhanced) return;
    input.dataset.pwEnhanced = '1';
    var wrap = document.createElement('span');
    wrap.className = 'pw-wrap';
    var mw = input.style.maxWidth;
    input.parentNode.insertBefore(wrap, input);
    wrap.appendChild(input);
    if (mw) { wrap.style.maxWidth = mw; input.style.maxWidth = 'none'; input.style.width = '100%'; }
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'pw-eye';
    btn.tabIndex = -1;
    btn.setAttribute('aria-label', 'Show password');
    btn.innerHTML = eye(false);
    btn.addEventListener('click', function () {
      var show = input.type === 'password';
      input.type = show ? 'text' : 'password';
      btn.innerHTML = eye(show);
      btn.setAttribute('aria-label', show ? 'Hide password' : 'Show password');
      try { input.focus(); } catch (e) {}
    });
    wrap.appendChild(btn);
  }
  function run() {
    document.querySelectorAll('input[type=password]').forEach(enhance);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run);
  else run();
  window.SSPwToggle = run;
})();
