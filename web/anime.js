/**
 * anime.js —— 人像动漫化系统（固定模型版）
 *
 * 模型：models/int8_protect.onnx（AnimeGANv3 Ghibli-c1 的 INT8 per-channel QDQ 版）
 * 接口约定（已在 docs/CURRENT_MODEL_STATE.md 与 09/11/33 脚本中核实）：
 *   输入 [1,3,512,512] float32 NCHW = (p/255 − ImageNet均值) / ImageNet标准差
 *   输出 [1,3,512,512] float32 = 像素值 [0,255]
 * 数值链路与 Python 侧逐像素对账过（web/playground_core.js，22 项断言全通过）。
 */
import * as ort from './vendor/ort/ort.webgpu.bundle.min.mjs';
import * as core from './playground_core.js';

const MODEL_URL = 'models/int8_protect.onnx';
const el = (id) => document.getElementById(id);
const S = { session: null, bytes: null, ep: '-', images: [], results: [], cur: 0, busy: false, size: 512 };

/* ---------------- 日志 / 状态 ---------------- */
function log(m, k = '') {
  const d = document.createElement('div');
  d.className = k;
  d.textContent = `[${new Date().toLocaleTimeString()}] ${m}`;
  el('log').appendChild(d);
  el('log').scrollTop = el('log').scrollHeight;
  while (el('log').childElementCount > 200) el('log').removeChild(el('log').firstChild);
}
function busy(b) {
  S.busy = b;
  el('prog').classList.toggle('on', b);
  el('btnRun').disabled = b || !S.session || !S.images.length;
  el('btnCam').disabled = b;
  el('file').disabled = b;
}

/* ---------------- 模型加载 ---------------- */
async function boot() {
  ort.env.wasm.wasmPaths = 'vendor/ort/';
  const cores = navigator.hardwareConcurrency || 4;
  ort.env.wasm.numThreads = (typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated)
    ? Math.max(1, Math.min(4, cores - 1)) : 1;
  ort.env.logLevel = 'warning';
  log(`推理引擎初始化：WASM 线程 ${ort.env.wasm.numThreads}，WebGPU=${'gpu' in navigator}`);

  const eps = ('gpu' in navigator) ? ['webgpu', 'wasm'] : ['wasm'];
  try {
    const t0 = performance.now();
    S.bytes = new Uint8Array(await (await fetch(MODEL_URL)).arrayBuffer());
    S.session = await ort.InferenceSession.create(S.bytes, {
      executionProviders: eps, graphOptimizationLevel: 'all',
    });
    S.ep = (S.session.executionProviders || eps).join(',');
    const dt = (performance.now() - t0).toFixed(0);
    el('stModel').textContent = (S.bytes.length / 1048576).toFixed(2) + ' MB';
    el('stEp').textContent = S.ep;
    el('modelInfo').innerHTML =
      `模型 <b>AnimeGANv3-INT8</b> · ${(S.bytes.length / 1048576).toFixed(2)} MB<br>` +
      `输入 <b>${S.session.inputNames[0]}</b> · 输出 <b>${S.session.outputNames[0]}</b><br>` +
      `尺寸 <b>512×512 固定</b> · 预处理 <b>ImageNet 标准化</b> · 后处理 <b>[0,255]</b>`;
    log(`模型就绪（${dt} ms），后端 ${S.ep}`, 'ok');
    busy(false);
  } catch (e) {
    el('stModel').textContent = '加载失败';
    el('modelInfo').textContent = `模型加载失败：${e.message || e}`;
    log(`模型加载失败：${e.message || e}`, 'err');
  }
}

/* ---------------- 图片 ---------------- */
async function addFiles(files) {
  for (const f of files) {
    if (!/^image\//.test(f.type) && !/\.(png|jpe?g|webp|bmp)$/i.test(f.name)) continue;
    const url = URL.createObjectURL(f);
    const img = new Image();
    await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
    S.images.push({ name: f.name, img });
    log(`加入 ${f.name}（${img.naturalWidth}×${img.naturalHeight}）`);
  }
  el('fname').textContent = S.images.length
    ? `${S.images.length} 张：${S.images.map((x) => x.name).join(', ').slice(0, 90)}`
    : '尚未选择图片';
  busy(false);
}

/* ---------------- 转换 ---------------- */
function targetSize() {
  const want = parseInt(el('size').value, 10) || 512;
  return want === 512 ? 512 : want;      // 静态模型只认 512；其它尺寸会走 resize 后仍喂 512
}

async function convertOne(item, W) {
  const mode = el('keepBar').checked ? 'letterbox' : 'letterbox';
  const rect = core.resolveRect(item.img.naturalWidth, item.img.naturalHeight, W, W, mode);
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = W;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, W, W);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(item.img, rect.dx, rect.dy, rect.dw, rect.dh);
  const rgba = ctx.getImageData(0, 0, W, W);
  const { data, dims } = core.preprocessRGBA({ data: rgba.data, width: W, height: W },
    { layout: 'NCHW', preproc: 'imagenet' });
  const t0 = performance.now();
  const res = await S.session.run({ [S.session.inputNames[0]]: new ort.Tensor('float32', data, dims) });
  const ms = performance.now() - t0;
  const y = res[S.session.outputNames[0]];
  const out = core.toRGBA(y.data, y.dims, { postproc: '255' });
  const tmp = document.createElement('canvas');
  tmp.width = out.width; tmp.height = out.height;
  tmp.getContext('2d').putImageData(new ImageData(out.data, out.width, out.height), 0, 0);

  const crop = el('keepBar').checked ? { x: 0, y: 0, w: W, h: W }
    : core.contentRect(rect, W, W);
  const fit = el('fit').checked;
  const ow = fit ? item.img.naturalWidth : crop.w;
  const oh = fit ? item.img.naturalHeight : crop.h;
  const c2 = document.createElement('canvas');
  c2.width = ow; c2.height = oh;
  c2.getContext('2d').drawImage(tmp, crop.x, crop.y, crop.w, crop.h, 0, 0, ow, oh);
  return { name: item.name, src: item.img, canvas: c2, ms };
}

async function runAll() {
  if (!S.session || !S.images.length) return;
  busy(true);
  S.results = [];
  el('strip').innerHTML = '';
  el('stripPanel').style.display = 'block';
  const W = 512;
  let tot = 0;
  for (const it of S.images) {
    try {
      const r = await convertOne(it, W);
      S.results.push(r);
      tot += r.ms;
      const avg = tot / S.results.length;
      el('stMs').textContent = `${r.ms.toFixed(0)} ms`;
      el('stFps').textContent = `${(1000 / avg).toFixed(2)} 张/秒`;
      log(`${r.name}：${r.ms.toFixed(0)} ms → ${r.canvas.width}×${r.canvas.height}`, 'ok');
    } catch (e) {
      log(`${it.name} 失败：${e.message || e}`, 'err');
    }
  }
  renderStrip();
  if (S.results.length) {
    el('emptyPanel').style.display = 'none';
    el('resultPanel').style.display = 'block';
    show(0);
  }
  busy(false);
}

/* ---------------- 对比视图 ---------------- */
function show(i) {
  const r = S.results[i];
  if (!r) return;
  S.cur = i;
  const a = el('cvA'), b = el('cvB');
  for (const [c, src] of [[a, r.src], [b, r.canvas]]) {
    c.width = src instanceof HTMLCanvasElement ? src.width : src.naturalWidth;
    c.height = src instanceof HTMLCanvasElement ? src.height : src.naturalHeight;
    const g = c.getContext('2d');
    if (src instanceof HTMLCanvasElement) g.drawImage(src, 0, 0);
    else g.drawImage(src, 0, 0, c.width, c.height);
  }
  el('cap').textContent = `${r.name} · ${r.canvas.width}×${r.canvas.height} · ${r.ms.toFixed(0)} ms`;
  [...el('strip').children].forEach((c, k) => c.classList.toggle('sel', k === i));
  el('btnSave').disabled = false;
  setSplit(50);
}

function setSplit(pct) {
  const p = Math.max(0, Math.min(100, pct));
  el('after').style.width = p + '%';
  el('bar').style.left = p + '%';
  const after = el('after'), cvB = el('cvB'), cvA = el('cvA');
  cvB.style.width = cvA.getBoundingClientRect().width + 'px';
  after.style.height = cvA.getBoundingClientRect().height + 'px';
}

function renderStrip() {
  const box = el('strip');
  box.innerHTML = '';
  S.results.forEach((r, i) => {
    const d = document.createElement('div');
    d.className = 'th';
    const im = document.createElement('img');
    const t = document.createElement('canvas');
    const w = 76, h = Math.max(1, Math.round(r.canvas.height / r.canvas.width * w));
    t.width = w; t.height = h;
    t.getContext('2d').drawImage(r.canvas, 0, 0, w, h);
    im.src = t.toDataURL('image/jpeg', 0.75);
    d.appendChild(im);
    d.onclick = () => show(i);
    box.appendChild(d);
  });
}

function download() {
  const r = S.results[S.cur];
  if (!r) return;
  r.canvas.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = r.name.replace(/\.[^.]+$/, '') + '_anime.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, 'image/png');
  log(`已导出 ${r.name.replace(/\.[^.]+$/, '')}_anime.png`);
}

/* ---------------- 摄像头 ---------------- */
async function useCamera() {
  try {
    const v = el('video');
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
    v.srcObject = stream;
    await v.play();
    const shot = document.createElement('canvas');
    shot.width = v.videoWidth; shot.height = v.videoHeight;
    shot.getContext('2d').drawImage(v, 0, 0);
    const blob = await new Promise((res) => shot.toBlob(res, 'image/jpeg', 0.95));
    const f = new File([blob], `camera_${Date.now()}.jpg`, { type: 'image/jpeg' });
    await addFiles([f]);
    log('已捕获一帧摄像头画面', 'ok');
    stream.getTracks().forEach((t) => t.stop());
  } catch (e) {
    log(`摄像头不可用：${e.message || e}（需要 http://localhost 与设备权限）`, 'warn');
  }
}

/* ---------------- 事件 ---------------- */
function wire() {
  const drop = el('drop');
  drop.onclick = () => el('file').click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); addFiles([...e.dataTransfer.files]); };
  el('file').onchange = (e) => addFiles([...e.target.files]);
  el('btnRun').onclick = runAll;
  el('btnSave').onclick = download;
  el('btnCam').onclick = useCamera;
  el('btnClear').onclick = () => {
    S.images = []; S.results = []; S.cur = 0;
    el('fname').textContent = '尚未选择图片';
    el('emptyPanel').style.display = 'block';
    el('resultPanel').style.display = 'none';
    el('stripPanel').style.display = 'none';
    el('stMs').textContent = '-'; el('stFps').textContent = '-';
    el('btnSave').disabled = true;
    busy(false);
  };
  // 拖动对比
  let dragging = false;
  const onMove = (e) => {
    if (!dragging) return;
    const box = el('cmp').getBoundingClientRect();
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - box.left;
    setSplit((x / box.width) * 100);
  };
  el('bar').onmousedown = () => { dragging = true; };
  el('bar').ontouchstart = () => { dragging = true; };
  window.onmouseup = () => { dragging = false; };
  window.ontouchend = () => { dragging = false; };
  window.onmousemove = onMove;
  window.ontouchmove = onMove;
  el('cmp').onclick = (e) => {
    const box = el('cmp').getBoundingClientRect();
    setSplit(((e.clientX - box.left) / box.width) * 100);
  };
  window.addEventListener('resize', () => setSplit(parseFloat(el('bar').style.left) || 50));
}

wire();
boot().then(() => { el('btnCam').disabled = false; });
