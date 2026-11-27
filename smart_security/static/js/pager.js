/* Smart Security — shared numbered pager: ‹ 1 2 3 … 9 › */
window.ssRenderPager = function (container, page, pages, onGo) {
  if (!container) return;
  container.innerHTML = '';
  pages = Math.max(1, pages || 1);
  page = Math.min(Math.max(1, page || 1), pages);
  function btn(label, target, opts) {
    opts = opts || {};
    var b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    if (opts.active) b.className = 'active';
    if (opts.aria) b.setAttribute('aria-label', opts.aria);
    if (opts.disabled) b.disabled = true;
    else b.addEventListener('click', function () { onGo(target); });
    container.appendChild(b);
  }
  btn('‹', page - 1, { disabled: page <= 1, aria: 'Previous page' });
  var shown = [1, pages, page - 1, page, page + 1];
  if (page <= 3) shown.push(2, 3, 4, 5);
  if (page >= pages - 2) shown.push(pages - 1, pages - 2, pages - 3, pages - 4);
  shown = shown.filter(function (n, i, a) { return n >= 1 && n <= pages && a.indexOf(n) === i; }).sort(function (a, b) { return a - b; });
  var prev = 0;
  shown.forEach(function (n) {
    if (n - prev > 1) { var gap = document.createElement('span'); gap.className = 'gap'; gap.textContent = '…'; container.appendChild(gap); }
    btn(String(n), n, { active: n === page });
    prev = n;
  });
  btn('›', page + 1, { disabled: page >= pages, aria: 'Next page' });
};
