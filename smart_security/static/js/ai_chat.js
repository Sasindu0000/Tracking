/* Smart Security - AI chat UI, shared by the AI Assistant page and the dashboard widget.
   Usage: SSAIChat.mount(element, {compact: true|false, provider: 'Google Gemini', masked: true, limit: 150, onUsage: fn}) */
(function () {
  'use strict';
  var TOOL_LABEL = {
    search_events: 'events', count_crossings: 'IN/OUT counts', list_crossings: 'IN/OUT list', who_is_inside: 'who is inside',
    visit_history: 'visits', person_summary: 'person summary', list_people: 'people', daily_summary: 'daily summary',
    system_status: 'system status', security_check: 'security check', camera_activity: 'camera activity',
    explain_system: 'how the system works'
  };
  var EXAMPLES = [
    'Anything suspicious today?', 'Was anyone here last night?', 'Who is inside right now?',
    'How many came IN and OUT today?', 'Show the photo of the last blocked person', 'What does Candidate mean?'
  ];

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function svgIcon(path, size) {
    var s = '<svg width="' + (size || 18) + '" height="' + (size || 18) + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' + path + '</svg>';
    var w = document.createElement('span'); w.innerHTML = s; return w.firstChild;
  }

  /* ---------- photo / video viewer (one per page) ---------- */
  var viewer;
  function getViewer() {
    if (viewer) return viewer;
    viewer = el('div', 'ssai-viewer'); viewer.setAttribute('role', 'dialog'); viewer.setAttribute('aria-modal', 'true');
    var card = el('div', 'ssai-viewer-card'), close = el('button', 'ssai-viewer-close', '×'), body = el('div'), cap = el('div', 'ssai-viewer-cap');
    close.type = 'button'; close.setAttribute('aria-label', 'Close');
    card.append(close, body, cap); viewer.appendChild(card); document.body.appendChild(viewer);
    function hide() { viewer.classList.remove('open'); body.innerHTML = ''; }
    close.addEventListener('click', hide);
    viewer.addEventListener('click', function (e) { if (e.target === viewer) hide(); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && viewer.classList.contains('open')) { e.stopPropagation(); hide(); } }, true);
    viewer._show = function (kind, url, caption, link) {
      body.innerHTML = '';
      var media;
      if (kind === 'video') { media = document.createElement('video'); media.controls = true; media.autoplay = true; media.playsInline = true; }
      else { media = document.createElement('img'); media.alt = caption || 'Snapshot'; }
      media.src = url; body.appendChild(media);
      cap.textContent = caption || '';
      if (link) { cap.appendChild(document.createTextNode(' · ')); var a = el('a', null, 'Open video page'); a.href = link; cap.appendChild(a); }
      viewer.classList.add('open');
    };
    return viewer;
  }

  function fmtTime(t) {
    if (!t) return '';
    var d = new Date(String(t).replace(' ', 'T'));
    if (isNaN(d)) return t;
    var today = new Date(), y = new Date(); y.setDate(today.getDate() - 1);
    var hm = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    if (d.toDateString() === today.toDateString()) return 'Today ' + hm;
    if (d.toDateString() === y.toDateString()) return 'Yesterday ' + hm;
    return d.toLocaleDateString([], { month: 'short', day: 'numeric' }) + ' ' + hm;
  }

  function mediaCards(list) {
    var grid = el('div', 'ssai-media');
    (list || []).forEach(function (m) {
      var card = el('div', 'ssai-card'), thumbs = el('div', 'ssai-thumbs');
      var caption = (m.title || 'Unknown') + ' · ' + fmtTime(m.time) + (m.camera ? ' · ' + m.camera : '');
      if (m.images && m.images.length) {
        m.images.forEach(function (im) {
          var b = el('button', 'ssai-thumb'); b.type = 'button'; b.title = 'View photo';
          var img = document.createElement('img'); img.src = im.url; img.alt = caption; img.loading = 'lazy';
          img.onerror = function () { b.replaceWith(el('div', 'ssai-noimg', 'Photo unavailable')); };
          b.appendChild(img);
          if (m.images.length > 1) b.appendChild(el('span', 'ssai-tag', im.label));
          b.addEventListener('click', function () { getViewer()._show('image', im.url, caption + (m.images.length > 1 ? ' · ' + im.label : '')); });
          thumbs.appendChild(b);
        });
      } else {
        thumbs.appendChild(el('div', 'ssai-noimg', '🎬 Video'));
      }
      card.appendChild(thumbs);
      var body = el('div', 'ssai-card-body');
      body.appendChild(el('b', null, m.title || 'Unknown'));
      body.appendChild(el('span', null, fmtTime(m.time) + (m.camera ? ' · ' + m.camera : '')));
      body.appendChild(document.createElement('br'));
      body.appendChild(el('i', 'ssai-st ' + String(m.status || '').toLowerCase(), m.status || 'Unknown'));
      if (m.video) {
        var play = el('button', 'ssai-play'); play.type = 'button';
        play.appendChild(svgIcon('<path d="M8 5v14l11-7z"/>', 14)); play.appendChild(document.createTextNode('Play video'));
        play.addEventListener('click', function () { getViewer()._show('video', m.video, caption, m.player); });
        body.appendChild(play);
      }
      card.appendChild(body); grid.appendChild(card);
    });
    return grid;
  }

  /* Safe formatting: only text nodes, **bold** and "- " / "1." lists. */
  function inline(parent, text) {
    String(text).split(/(\*\*[^*]+\*\*)/g).forEach(function (part) {
      if (/^\*\*[^*]+\*\*$/.test(part)) parent.appendChild(el('b', null, part.slice(2, -2)));
      else if (part) parent.appendChild(document.createTextNode(part));
    });
  }
  function format(node, text) {
    var list = null;
    String(text || '').split('\n').forEach(function (line) {
      var m = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)$/);
      if (m) { if (!list) { list = el('ul'); node.appendChild(list); } var li = el('li'); inline(li, m[1]); list.appendChild(li); return; }
      list = null; if (!line.trim()) return;
      var p = el('p'); inline(p, line); node.appendChild(p);
    });
  }

  function mount(root, opts) {
    opts = opts || {};
    root.classList.add('ssai-chat');
    root.innerHTML = '';
    var log = el('div', 'ssai-log'); log.setAttribute('aria-live', 'polite');
    var welcome = el('div', 'ssai-welcome');
    var bubble = el('div', 'ssai-bubble');
    bubble.appendChild(svgIcon('<path d="M21 11.5a8.4 8.4 0 0 1-8.5 8.4 8.6 8.6 0 0 1-3.9-.9L3 20.5l1.6-5.1a8.3 8.3 0 0 1-.9-3.9A8.4 8.4 0 0 1 12.2 3h.3A8.4 8.4 0 0 1 21 11.2z"/>', 40));
    welcome.appendChild(bubble);
    welcome.appendChild(el('h3', null, 'Hi! 👋 How can I help you today?'));
    welcome.appendChild(el('p', null, 'Ask about what your cameras recorded: who came, IN/OUT counts, Unknown visitors, photos and videos. I only read the data.'));
    var chips = el('div', 'ssai-chips');
    (opts.compact ? EXAMPLES.slice(0, 4) : EXAMPLES).forEach(function (q) {
      var c = el('button', 'ssai-chip', q); c.type = 'button';
      c.addEventListener('click', function () { ask(q); });
      chips.appendChild(c);
    });
    welcome.appendChild(chips);
    log.appendChild(welcome);

    var form = el('form', 'ssai-composer'); form.autocomplete = 'off';
    var input = el('textarea'); input.rows = 1; input.maxLength = 1000;
    input.placeholder = opts.compact ? 'Ask me anything…' : 'Type a question… (Enter to send, Shift+Enter for a new line)';
    input.setAttribute('aria-label', 'Question');
    var send = el('button', 'ssai-send'); send.type = 'submit'; send.setAttribute('aria-label', 'Send');
    send.appendChild(svgIcon('<path d="M22 2L11 13"/><path d="M22 2l-7 20-4-9-9-4z"/>', 18));
    form.append(input, send);
    var note = el('div', 'ssai-note', (opts.masked ? '🔒 Names are replaced by IDs before sending to ' : 'Questions are sent to ') +
      (opts.provider || 'the AI provider') + '. Photos and face data never leave this PC.');
    root.append(log, form, note);

    function scroll() { log.scrollTop = log.scrollHeight; }
    function add(role, text, extra) {
      if (welcome.parentNode) welcome.remove();
      extra = extra || {};
      var row = el('div', 'ssai-row ' + role), msg = el('div', 'ssai-msg');
      if (role !== 'user') row.appendChild(el('div', 'ssai-avatar', role === 'error' ? '!' : '✨'));
      if (role === 'user') msg.textContent = text; else format(msg, text);
      if (extra.media && extra.media.length) msg.appendChild(mediaCards(extra.media));
      var meta = [];
      if (extra.tools && extra.tools.length) meta.push('Checked: ' + extra.tools.map(function (t) { return TOOL_LABEL[t] || t; }).join(', '));
      if (extra.seconds) meta.push(extra.seconds + ' s');
      if (meta.length) msg.appendChild(el('span', 'ssai-meta', meta.join(' · ')));
      row.appendChild(msg); log.appendChild(row); scroll();
      msg.querySelectorAll('img').forEach(function (img) { img.addEventListener('load', scroll, { once: true }); });
      return row;
    }

    var loaded = false;
    function loadHistory() {
      if (loaded) return; loaded = true;
      fetch('/api/agent/history', { cache: 'no-store', credentials: 'same-origin' })
        .then(function (r) { return r.json(); })
        .then(function (d) { (d.messages || []).forEach(function (m) { add(m.role, m.content, { tools: m.tools, media: m.media }); }); })
        .catch(function () {});
    }
    function ask(q) {
      q = String(q || '').trim(); if (!q || send.disabled) return;
      add('user', q); input.value = ''; input.style.height = '';
      send.disabled = true;
      var typing = el('div', 'ssai-typing'); typing.appendChild(el('div', 'ssai-avatar', '✨'));
      var dots = el('span', 'ssai-dots'); dots.innerHTML = '<i></i><i></i><i></i>'; typing.appendChild(dots);
      log.appendChild(typing); scroll();
      fetch('/api/agent/chat', { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message: q }) })
        .then(function (r) { return r.json().catch(function () { return { ok: false, message: 'Server error ' + r.status }; }); })
        .then(function (d) {
          typing.remove();
          if (!d.ok) { add('error', d.message || 'Something went wrong.'); return; }
          add('assistant', d.answer, { tools: d.tools, media: d.media, seconds: d.seconds });
          if (d.usage && opts.onUsage) opts.onUsage(d.usage, d.limit);
        })
        .catch(function (e) { typing.remove(); add('error', 'Could not reach the server: ' + e.message); })
        .then(function () { send.disabled = false; input.focus(); });
    }
    form.addEventListener('submit', function (e) { e.preventDefault(); ask(input.value); });
    input.addEventListener('keydown', function (e) { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(input.value); } });
    input.addEventListener('input', function () { input.style.height = 'auto'; input.style.height = Math.min(130, input.scrollHeight) + 'px'; });

    var api = {
      loadHistory: loadHistory, ask: ask, focus: function () { input.focus(); },
      clear: function () {
        return fetch('/api/agent/clear', { method: 'POST', credentials: 'same-origin' }).then(function () {
          log.innerHTML = ''; log.appendChild(welcome);
        });
      }
    };
    if (opts.autoload !== false) loadHistory();
    return api;
  }

  window.SSAIChat = { mount: mount };
})();
