// Without this script the cover opens the corresponding work in the gallery.
(() => {
  const films = document.querySelectorAll('.voxel-film');
  const observer = 'IntersectionObserver' in window && new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) entry.target.querySelector('video').pause();
    }
  });

  for (const film of films) {
    const cover = film.querySelector('a');
    const video = film.querySelector('video');
    const title = video.getAttribute('aria-label');
    // BlogCli resolves the final still and the film in both offline and web views.
    const finalStill = video.poster;
    video.removeAttribute('poster');
    film.dataset.player = '';
    cover.setAttribute('aria-label', '播放' + title);
    if (observer) observer.observe(film);

    async function play(event) {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button > 0) return;
      event.preventDefault();
      for (const other of films) {
        if (other !== film) other.querySelector('video').pause();
      }
      if (video.ended) video.currentTime = 0;
      try {
        await video.play();
        if (video.paused) return;
        cover.hidden = true;
        video.hidden = false;
        video.focus({preventScroll: true});
      } catch (error) {
        if (error.name !== 'AbortError') location.href = cover.href;
      }
    }

    function finish() {
      if (!video.ended || document.fullscreenElement || video.webkitDisplayingFullscreen) return;
      const focused = document.activeElement === video;
      const image = cover.querySelector('img');
      image.src = finalStill;
      image.alt = title + '片尾';
      film.dataset.seen = '';
      cover.setAttribute('aria-label', '重看' + title);
      video.hidden = true;
      cover.hidden = false;
      if (focused) cover.focus({preventScroll: true});
    }

    cover.addEventListener('click', play);
    cover.addEventListener('keydown', event => {
      if (event.key === ' ') play(event);
    });
    video.addEventListener('ended', finish);
    video.addEventListener('webkitendfullscreen', finish);
    document.addEventListener('fullscreenchange', finish);
  }

  // Leave direct MP4 links for feed readers and browsers without dialogs.
  const notes = document.querySelectorAll('.voxel-poem a[data-place]');
  const dialog = document.createElement('dialog');
  if (!notes.length || !dialog.showModal) return;
  dialog.className = 'voxel-note';
  dialog.innerHTML = `
    <video muted playsinline></video>
    <footer>
      <span></span>
      <button type="button" autofocus>播放</button>
      <button type="button">关闭</button>
    </footer>`;
  document.body.append(dialog);
  const clip = dialog.querySelector('video');
  const caption = dialog.querySelector('span');
  const [toggle, close] = dialog.querySelectorAll('button');
  let opener;

  function playClip() {
    clip.play().catch(() => {
      // Keep the play button available when the browser blocks playback.
      if (clip.error && dialog.open) {
        dialog.close();
        location.href = opener.href;
      }
    });
  }

  for (const link of notes) {
    const whenAndWhere = link.dataset.place + ' ' + link.dataset.date;
    link.setAttribute('aria-haspopup', 'dialog');
    link.title = '播放实拍短片 · ' + whenAndWhere;
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button > 0) return;
      event.preventDefault();
      for (const film of films) film.querySelector('video').pause();
      opener = link;
      const label = link.textContent + ' · ' + whenAndWhere;
      dialog.setAttribute('aria-label', label);
      clip.setAttribute('aria-label', label);
      caption.textContent = whenAndWhere;
      toggle.textContent = '播放';
      clip.src = link.href;
      dialog.showModal();
      playClip();
    });
  }

  toggle.addEventListener('click', () => clip.paused ? playClip() : clip.pause());
  clip.addEventListener('click', () => toggle.click());
  clip.addEventListener('play', () => { toggle.textContent = '暂停'; });
  clip.addEventListener('pause', () => { toggle.textContent = '播放'; });
  clip.addEventListener('ended', () => { toggle.textContent = '重看'; });
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', () => {
    clip.pause();
    clip.removeAttribute('src');
    clip.load();
    opener.focus({preventScroll: true});
  });
})();
