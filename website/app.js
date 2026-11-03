(() => {
  const cases = {
    libero: { label: 'Standard scene', detail: 'LIBERO spatial · task 4 · trial 1' },
    viewpoint: { label: 'Shifted camera', detail: 'LIBERO-plus · view_0_0_148 · task 742 · trial 0' },
    occlusion: { label: 'Occluded scene', detail: 'LIBERO-Occ · task 2 · trial 1' }
  };
  let activeCase = 'libero';
  let activeView = 'camera';
  const tabs = [...document.querySelectorAll('[data-case]')];
  const views = [...document.querySelectorAll('[data-view]')];
  const video = document.getElementById('demo-video');
  function updateDemo() {
    const info = cases[activeCase];
    const suffix = activeView === 'cloud' ? '-cloud' : '';
    video.pause();
    video.poster = `assets/${activeCase}${suffix}-poster.jpg`;
    video.querySelector('source').src = `assets/${activeCase}${suffix}.mp4`;
    video.setAttribute('aria-label', `${info.label}: ${activeView === 'cloud' ? 'reconstructed 4D point cloud and recorded trajectory' : 'recorded simulation camera'}`);
    video.load();
    document.getElementById('case-label').textContent = info.label;
    document.getElementById('case-detail').textContent = info.detail;
    document.getElementById('demo-panel').setAttribute('aria-labelledby', `tab-${activeCase}`);
    document.getElementById('announcement').textContent = `Showing ${info.label}, ${activeView === 'cloud' ? '4D reconstruction' : 'camera view'}.`;
    tabs.forEach(tab => { const on = tab.dataset.case === activeCase; tab.setAttribute('aria-selected', String(on)); tab.tabIndex = on ? 0 : -1; });
    views.forEach(view => { const on = view.dataset.view === activeView; view.setAttribute('aria-pressed', String(on)); view.classList.toggle('active', on); });
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => { activeCase = tab.dataset.case; updateDemo(); });
    tab.addEventListener('keydown', event => {
      let next;
      if (event.key === 'ArrowRight') next = (i + 1) % tabs.length;
      if (event.key === 'ArrowLeft') next = (i + tabs.length - 1) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      if (next !== undefined) { event.preventDefault(); tabs[next].focus(); tabs[next].click(); }
    });
  });
  views.forEach(view => view.addEventListener('click', () => { activeView = view.dataset.view; updateDemo(); }));
  document.getElementById('copy-code').addEventListener('click', async event => {
    const button = event.currentTarget;
    try {
      await navigator.clipboard.writeText(document.getElementById('clone-code').textContent.trim());
      button.textContent = 'Copied ✓';
      document.getElementById('announcement').textContent = 'Repository commands copied.';
      setTimeout(() => { button.textContent = 'Copy ⧉'; }, 2200);
    } catch {
      button.textContent = 'Select code below';
      const selection = window.getSelection(); const range = document.createRange();
      range.selectNodeContents(document.getElementById('clone-code')); selection.removeAllRanges(); selection.addRange(range);
    }
  });
})();
