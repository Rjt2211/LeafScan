/* LeafScan AI — Frontend Logic */

const dropZone    = document.getElementById('dropZone');
const fileInput   = document.getElementById('fileInput');
const dropInner   = document.getElementById('dropInner');
const previewPane = document.getElementById('previewPane');
const previewImg  = document.getElementById('previewImg');
const clearBtn    = document.getElementById('clearBtn');
const analyzeBtn  = document.getElementById('analyzeBtn');
const loadingWrap = document.getElementById('loadingWrap');
const resultSection = document.getElementById('resultSection');

let currentFile = null;

// ── File Selection ─────────────────────────────────────────────────────────
dropZone.addEventListener('click', e => {
  if (e.target === dropZone || dropInner.contains(e.target)) fileInput.click();
});

fileInput.addEventListener('change', e => {
  if (e.target.files[0]) handleFile(e.target.files[0]);
});

// ── Drag & Drop ────────────────────────────────────────────────────────────
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('dragging');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragging'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragging');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleFile(file);
});

// ── Paste from Clipboard ───────────────────────────────────────────────────
document.addEventListener('paste', e => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      handleFile(item.getAsFile());
      break;
    }
  }
});

// ── Handle File ────────────────────────────────────────────────────────────
function handleFile(file) {
  currentFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  dropInner.classList.add('hidden');
  previewPane.classList.remove('hidden');
  resultSection.classList.add('hidden');
}

clearBtn.addEventListener('click', () => {
  currentFile = null;
  fileInput.value = '';
  previewImg.src = '';
  previewPane.classList.add('hidden');
  dropInner.classList.remove('hidden');
  resultSection.classList.add('hidden');
});

// ── Analyze ────────────────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', runAnalysis);

async function runAnalysis() {
  if (!currentFile) return;

  analyzeBtn.disabled = true;
  loadingWrap.classList.remove('hidden');
  resultSection.classList.add('hidden');

  // Animate steps
  const steps = ['step1', 'step2', 'step3'];
  steps.forEach(s => document.getElementById(s).classList.remove('active'));
  document.getElementById('step1').classList.add('active');
  const stepTimer1 = setTimeout(() => document.getElementById('step2').classList.add('active'), 800);
  const stepTimer2 = setTimeout(() => document.getElementById('step3').classList.add('active'), 1600);

  const formData = new FormData();
  formData.append('file', currentFile);

  try {
    const res  = await fetch('/predict', { method: 'POST', body: formData });
    const data = await res.json();

    clearTimeout(stepTimer1); clearTimeout(stepTimer2);
    loadingWrap.classList.add('hidden');
    analyzeBtn.disabled = false;

    if (data.error) { showError(data.error); return; }
    renderResult(data);
  } catch (err) {
    clearTimeout(stepTimer1); clearTimeout(stepTimer2);
    loadingWrap.classList.add('hidden');
    analyzeBtn.disabled = false;
    showError('Network error. Is Flask running?');
  }
}

// ── Render Result ──────────────────────────────────────────────────────────
function renderResult(data) {
  // Image
  document.getElementById('resultImg').src = data.image_url;

  // Badge
  const badge = document.getElementById('resultBadge');
  if (data.is_healthy) {
    badge.textContent = '✅ Healthy';
    badge.className = 'result-badge badge-healthy';
  } else if (data.confidence > 70) {
    badge.textContent = '⚠️ Disease Detected';
    badge.className = 'result-badge badge-diseased';
  } else {
    badge.textContent = '🔎 Low Confidence';
    badge.className = 'result-badge badge-warning';
  }

  document.getElementById('resultTitle').textContent = data.display_name;
  document.getElementById('resultPlant').textContent = `Crop: ${data.plant}`;
  document.getElementById('resultDesc').textContent = data.description;
  document.getElementById('treatmentText').textContent = data.treatment;

  // Confidence bar
  const conf = data.confidence;
  document.getElementById('confValue').textContent = `${conf.toFixed(1)}%`;
  setTimeout(() => {
    document.getElementById('confBar').style.width = `${conf}%`;
  }, 80);

  // Top-5
  const list = document.getElementById('top5List');
  list.innerHTML = '';
  data.top5.forEach((item, i) => {
    const el = document.createElement('div');
    el.className = 'top5-item';
    el.innerHTML = `
      <span class="top5-rank">#${i + 1}</span>
      <span class="top5-label">${item.label}</span>
      <div class="top5-bar-wrap">
        <div class="top5-bar" style="width:${item.confidence}%"></div>
      </div>
      <span class="top5-pct">${item.confidence.toFixed(1)}%</span>
    `;
    list.appendChild(el);
  });

  resultSection.classList.remove('hidden');
  resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ── Error ──────────────────────────────────────────────────────────────────
function showError(msg) {
  alert(`Error: ${msg}`);
}

// ── Try Again ──────────────────────────────────────────────────────────────
document.getElementById('tryAgainBtn').addEventListener('click', () => {
  currentFile = null;
  fileInput.value = '';
  previewImg.src = '';
  previewPane.classList.add('hidden');
  dropInner.classList.remove('hidden');
  resultSection.classList.add('hidden');
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ── Classes Modal ──────────────────────────────────────────────────────────
async function showInfo() {
  document.getElementById('classesModal').classList.remove('hidden');
  const grid = document.getElementById('classesGrid');
  if (grid.children.length > 0) return; // already loaded

  try {
    const res = await fetch('/classes');
    const classes = await res.json();
    grid.innerHTML = '';
    classes.forEach(c => {
      const chip = document.createElement('div');
      const isHealthy = c.class.includes('healthy');
      chip.className = `class-chip${isHealthy ? ' is-healthy' : ''}`;
      const plant = c.class.split('___')[0].replace(/_/g, ' ');
      chip.innerHTML = `<strong>${c.label}</strong>${plant}`;
      grid.appendChild(chip);
    });
  } catch (e) {
    grid.innerHTML = '<p style="color:var(--muted);padding:20px">Failed to load classes.</p>';
  }
}

function hideInfo() {
  document.getElementById('classesModal').classList.add('hidden');
}

document.getElementById('classesModal').addEventListener('click', e => {
  if (e.target === document.getElementById('classesModal')) hideInfo();
});
