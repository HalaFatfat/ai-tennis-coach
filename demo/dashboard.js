(() => {
  const video = document.querySelector('#source');
  const status = document.querySelector('#seek-status');
  const panels = [...document.querySelectorAll('[data-panel]')];
  const selectors = [...document.querySelectorAll('[data-select]')];
  const moments = [...document.querySelectorAll('[data-moment]')];
  const previous = document.querySelector('#previous');
  const next = document.querySelector('#next');
  let selected = 0;
  let pending = null;

  function seek(time) {
    if (video.readyState < 1) {
      pending = time;
      status.textContent = 'Waiting for video metadata.';
      return;
    }
    pending = null;
    video.currentTime = time;
  }

  function select(index, seekStart = false) {
    if (!panels[index]) return;
    selected = index;
    panels.forEach((panel, i) => { panel.hidden = i !== index; });
    selectors.forEach(button => {
      button.setAttribute('aria-pressed', String(Number(button.dataset.select) === index));
    });
    moments.forEach(marker => { marker.hidden = Number(marker.dataset.moment) !== index; });
    previous.disabled = index === 0;
    next.disabled = index === panels.length - 1;
    if (seekStart) seek(Number(panels[index].querySelector('[data-seek]').dataset.seek));
  }

  selectors.forEach(button => button.addEventListener('click', () => select(Number(button.dataset.select), true)));
  document.querySelectorAll('[data-seek]').forEach(button => {
    button.addEventListener('click', () => seek(Number(button.dataset.seek)));
  });
  previous.addEventListener('click', () => select(selected - 1, true));
  next.addEventListener('click', () => select(selected + 1, true));
  video.addEventListener('loadedmetadata', () => { if (pending !== null) seek(pending); });
  video.addEventListener('seeked', () => {
    status.textContent = 'Approximate playback position: ' + video.currentTime.toFixed(3) + ' s';
  });
  const unavailable = () => {
    status.textContent = 'This browser could not play the video. Use the original-video link to open it separately.';
  };
  video.addEventListener('error', unavailable);
  if (video.error) unavailable();
  select(0);
})();
