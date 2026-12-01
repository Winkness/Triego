// Media interfaces: use paths relative to index.html, or HTTPS file URLs.
// Empty values keep the placeholders visible and trigger no media requests.
const MEDIA = {
  imageSrc: './static/images/fig1.png',
  imageAlt: 'Method Overview: TriEgo connects egocentric video understanding, motion estimation, and human-scene reconstruction for joint optimization.',
  videoSrc: '', // Example: './static/videos/triego-demo.mp4' (not a video watch-page URL)
  videoPoster: '' // Optional: './static/images/triego-video-poster.jpg'
};

function attachMedia(elementId, placeholderId, src, configure) {
  if (!src) return;
  const element = document.getElementById(elementId);
  const placeholder = document.getElementById(placeholderId);
  element.addEventListener('error', () => {
    element.hidden = true;
    placeholder.hidden = false;
    placeholder.textContent = 'Media is currently unavailable.';
  });
  configure(element);
  element.hidden = false;
  placeholder.hidden = true;
  element.src = src;
}

attachMedia('project-figure', 'image-placeholder', MEDIA.imageSrc, image => {
  image.alt = MEDIA.imageAlt || 'TriEgo project overview';
});
attachMedia('project-demo', 'video-placeholder', MEDIA.videoSrc, video => {
  if (MEDIA.videoPoster) video.poster = MEDIA.videoPoster;
});
