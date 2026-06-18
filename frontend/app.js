const video = document.getElementById('input_video');
const canvas = document.getElementById('output_canvas');
const ctx = canvas.getContext('2d');
/*
  Minimal client-side face filter app using MediaPipe FaceMesh and HTML5 Canvas.
  Uses a hidden video element as the camera source and draws processed frames
  onto the visible canvas. Implements a simple cartoon quantize effect and
  geometric sticker drawing (glasses/hat) based on landmarks 130, 359, and 10.
*/

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: false });
const status = document.getElementById('status');
const filtersEl = document.getElementById('filters');
const snapshotBtn = document.getElementById('snapshot');

const state = {
  filter: 'None',
  stickers: {
    sunglasses: false,
    hat: false,
    mustache: false,
    nose: false,
    ears: false,
    blush: false,
  },
  assets: {},
};

// --- Helpers ---
function setStatus(text) {
  status.textContent = text;
}

function toCanvasCoord(landmark) {
  return { x: landmark.x * canvas.width, y: landmark.y * canvas.height };
}

function applyCartoonEffect() {
  try {
    const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = image.data;
    const step = 64; // color quantization step
    for (let i = 0; i < data.length; i += 4) {
      data[i] = Math.floor(data[i] / step) * step;
      data[i + 1] = Math.floor(data[i + 1] / step) * step;
      data[i + 2] = Math.floor(data[i + 2] / step) * step;
    }
    ctx.putImageData(image, 0, 0);
  } catch (e) {
    // silently continue on browsers that restrict pixel access
  }
}

function drawSimpleSticker(landmarks) {
  // Landmarks: 130 (left), 359 (right), 10 (forehead/top)
  try {
    const pLeft = toCanvasCoord(landmarks[130]);
    const pRight = toCanvasCoord(landmarks[359]);
    const pTop = toCanvasCoord(landmarks[10]);

    const centerX = (pLeft.x + pRight.x) / 2;
    const centerY = (pLeft.y + pRight.y) / 2;
    const width = Math.hypot(pRight.x - pLeft.x, pRight.y - pLeft.y) * 1.6;
    const angle = Math.atan2(pRight.y - pLeft.y, pRight.x - pLeft.x);

    // Draw glasses (if selected)
    if (state.filter === 'Glasses' || state.stickers.sunglasses) {
      ctx.save();
      ctx.translate(centerX, centerY);
      ctx.rotate(angle);
      // If an SVG/PNG asset is available, draw it
      const img = state.assets['sunglasses'];
      if (img) {
        ctx.drawImage(img, -width / 2, -width * 0.12, width, width * 0.24);
      } else {
        ctx.fillStyle = 'rgba(10,10,10,0.85)';
        ctx.fillRect(-width / 2, -width * 0.12, width * 0.45, width * 0.24);
        ctx.fillRect(width * 0.05, -width * 0.12, width * 0.45, width * 0.24);
        ctx.fillStyle = 'rgba(255,255,255,0.12)';
        ctx.fillRect(-width / 3, -width * 0.08, width * 0.26, width * 0.12);
        ctx.fillRect(width * 0.09, -width * 0.08, width * 0.26, width * 0.12);
      }
      ctx.restore();
    }

    // Draw hat (if selected)
    if (state.filter === 'Hat' || state.stickers.hat) {
      const hatWidth = width * 1.1;
      const hatHeight = hatWidth * 0.35;
      ctx.save();
      ctx.translate(centerX, pTop.y - hatHeight * 0.6);
      ctx.rotate(angle);
      const img = state.assets['hat'];
      if (img) {
        ctx.drawImage(img, -hatWidth / 2, -hatHeight * 1.2, hatWidth, hatHeight * 1.2);
      } else {
        ctx.fillStyle = 'rgba(20,20,30,0.95)';
        ctx.beginPath();
        ctx.ellipse(0, 0, hatWidth / 2, hatHeight / 2, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = 'rgba(40, 120, 160, 0.9)';
        ctx.fillRect(-hatWidth * 0.28, -hatHeight * 0.65, hatWidth * 0.56, hatHeight * 0.7);
      }
      ctx.restore();
    }
  } catch (e) {
    // ignore if landmarks missing
  }
}

async function loadStickerAssets() {
  try {
    const res = await fetch('/api/stickers');
    const json = await res.json();
    const list = json.stickers || [];
    await Promise.all(
      list.map(async (name) => {
        const key = name.replace(/\.(png|svg)$/i, '');
        const img = new Image();
        img.src = `/static/stickers/${name}`;
        await new Promise((resolve) => (img.onload = resolve));
        state.assets[key] = img;
      })
    );
  } catch (e) {
    console.warn('Failed loading sticker assets', e);
  }
}

function takeSnapshot() {
  const url = canvas.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = `snapshot-${Date.now()}.png`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// --- MediaPipe setup ---
function onResults(results) {
  // Ensure canvas matches video
  if (!canvas.width || canvas.width !== results.image.width) {
    canvas.width = results.image.width;
    canvas.height = results.image.height;
  }

  // Draw the camera image
  ctx.save();
  // Mirror horizontally for a natural selfie view
  ctx.scale(-1, 1);
  ctx.drawImage(results.image, -canvas.width, 0, canvas.width, canvas.height);
  ctx.restore();

  const landmarks = results.multiFaceLandmarks?.[0];

  // Apply chosen filter
  if (landmarks) {
    // For filters that depend on face bounding, we draw stickers after image
    if (state.filter === 'Cartoon') {
      applyCartoonEffect();
    }

    if (state.filter === 'Glasses' || state.filter === 'Hat') {
      drawSimpleSticker(landmarks);
    }
  }
}

const faceMesh = new FaceMesh({
  locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
});
faceMesh.setOptions({
  maxNumFaces: 1,
  refineLandmarks: true,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5,
});
faceMesh.onResults(onResults);

async function startCamera() {
  setStatus('Requesting camera...');
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
  video.srcObject = stream;
  await video.play();

  const camera = new Camera(video, {
    onFrame: async () => {
      await faceMesh.send({ image: video });
    },
    width: 1280,
    height: 720,
  });
  camera.start();
  setStatus('Live');
}

// --- UI wiring ---
filtersEl.addEventListener('click', (ev) => {
  const btn = ev.target.closest('button');
  if (!btn) return;
  const filter = btn.dataset.filter;
  state.filter = filter;

  // Update active styles
  filtersEl.querySelectorAll('button').forEach((b) => b.classList.remove('ring', 'ring-cyan-400'));
  btn.classList.add('ring', 'ring-cyan-400');
});

snapshotBtn.addEventListener('click', takeSnapshot);

// Start
startCamera().catch((err) => {
  console.error(err);
  setStatus('Camera unavailable');
});

// Initialize sticker UI toggles
document.querySelectorAll('.sticker-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const key = btn.dataset.sticker;
    state.stickers[key] = !state.stickers[key];
    btn.classList.toggle('ring', state.stickers[key]);
  });
});

// Load assets in background
loadStickerAssets();
