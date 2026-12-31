(() => {
  const one = selector => document.querySelector(selector);
  const items = [...document.querySelectorAll('.item')];
  const filters = [...document.querySelectorAll('[data-filter]')];
  const search = one('input[type="search"]');
  const workspace = one('.workspace');
  const nav = one('nav');
  const panel = item => document.getElementById(item.getAttribute('aria-controls'));
  let filter = 'all';
  let current;
  function select(item) {
    if (current) {
      current.removeAttribute('aria-current');
      panel(current).hidden = true;
    }
    current = item;
    if (item) {
      item.setAttribute('aria-current', 'true');
      panel(item).hidden = false;
    }
  }
  function applyFilters() {
    const term = search.value.toLowerCase().trim();
    for (const item of items) {
      const match = item.dataset.tags.split(' ').includes(filter)
        && item.textContent.toLowerCase().includes(term);
      item.hidden = !match;
    }
    select(items.find(item => !item.hidden));
    nav.scrollTop = 0;
    workspace.hidden = !current;
    one('.empty').hidden = !!current;
  }
  for (const item of items) {
    panel(item).hidden = true;
    item.addEventListener('click', () => select(item));
  }
  for (const button of filters) {
    button.addEventListener('click', () => {
      filter = button.dataset.filter;
      for (const other of filters) other.setAttribute('aria-pressed', String(other === button));
      applyFilters();
    });
  }
  search.addEventListener('input', applyFilters);
  nav.hidden = false;
  one('.tools').hidden = false;
  workspace.classList.add('interactive');
  applyFilters();
})();
