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
})();
