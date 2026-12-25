/**
 * playground.js —— ONNX 图像转换工作台（手动上传模型 + 图片）
 *
 * 与 index.html/app.js 的区别：那边是"固定模型"，这里是"任意模型"。
 * 所以这里的核心工作是**探测模型约定**并让用户可覆盖：
 *
 *   1) 输入布局与固定尺寸：用一次 32×32 的探针跑一遍，
 *      NCHW 探针失败 → 试 NHWC；两个都失败 → 从 ORT 报错文本里抠出期望形状。
 *   2) 预处理 / 后处理：按探测结果给默认值（NCHW 固定尺寸 → 平台 ImageNet 标准化；
 *      NHWC 动态 → [-1,1]），后处理再按**实际输出值域**自动判定，都可手动覆盖。
 *   3) 所有数学都在 playground_core.js 里（已用 Node + Python 真值逐像素对账）。
 */
import * as ort from './vendor/ort/ort.webgpu.bundle.min.mjs';
import * as core from './playground_core.js';

const el = (id) => document.getElementById(id);
const S = {
  session: null,
  bytes: null,                 // 模型字节，WebGPU 失败时可重建会话
  model: null,                 // {name, mb, inName, outName, ep}
  det: { layout: 'NCHW', H: 512, W: 512, isStatic: true, note: '' },
  images: [],                  // [{name, img, url}]
  cur: 0,
  results: [],                 // [{name, canvas, modelMs, totalMs, inRange, outRange}]
  busy: false,
  lastResolved: null,
};

/* ------------------------------------------------------------------ */
/* 日志 / 状态                                                         */
/* ------------------------------------------------------------------ */
function log(msg, kind = 'info') {
  const box = el('log');
  const d = document.createElement('div');
  d.className = `line ${kind}`;
  d.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
  box.appendChild(d);
  box.scrollTop = box.scrollHeight;
  while (box.childElementCount > 400) box.removeChild(box.firstChild);
}
function setBusy(b) {
  S.busy = b;
  el('prog').classList.toggle('on', b);
  el('btnConvert').disabled = b || !S.session || !S.images.length;
  el('modelInput').disabled = b;
  el('imgInput').disabled = b;
  el('presetSelect').disabled = b;
  el('btnReprobe').disabled = b || !S.session;
}
const fmtMB = (b) => (b / 1048576).toFixed(2) + ' MB';

/* ------------------------------------------------------------------ */
/* 下拉框初始化                                                        */
/* ------------------------------------------------------------------ */
function fillSelect(sel, options) {
  sel.innerHTML = '';
  for (const o of options) {
    const op = document.createElement('option');
    op.value = o.id;
    op.textContent = o.label;
    sel.appendChild(op);
  }
}

/* ------------------------------------------------------------------ */
/* ORT 环境                                                            */
/* ------------------------------------------------------------------ */
let ORT_READY = false;
function initOrtEnv() {
  if (ORT_READY) return;
  ort.env.wasm.wasmPaths = 'vendor/ort/';
  // 多线程需要 crossOriginIsolated（服务端要发 COOP/COEP 头）；没有就退回单线程
  const cores = navigator.hardwareConcurrency || 4;
  ort.env.wasm.numThreads = (typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated)
    ? Math.max(1, Math.min(4, cores - 1)) : 1;
  ort.env.logLevel = 'warning';
  ORT_READY = true;
  el('envInfo').textContent =
    `WASM 线程 ${ort.env.wasm.numThreads} · crossOriginIsolated=${!!crossOriginIsolated} · ` +
    `WebGPU=${'gpu' in navigator}`;
}
function epList(choice) {
  if (choice === 'wasm') return ['wasm'];
  return ('gpu' in navigator) ? ['webgpu', 'wasm'] : ['wasm'];
}

/* ------------------------------------------------------------------ */
/* 模型加载 + 约定探测                                                  */
/* ------------------------------------------------------------------ */
async function createSession(bytes, eps) {
  return ort.InferenceSession.create(bytes, {
    executionProviders: eps,
    graphOptimizationLevel: 'all',
  });
}

/**
 * 探测模型输入约定。
 * 思路：用 32×32 的探针真跑一次 —— 能跑通说明是动态尺寸；跑不通时 ORT 的报错里
 * 会带"期望形状"，正好用来定静态尺寸与布局。
 */
async function detectInput(sess) {
  const inName = sess.inputNames[0];
  const outName = sess.outputNames[0];
  let errText = '';

  for (const cand of core.probeCandidates()) {
    try {
      const t = new ort.Tensor('float32', cand.fill(), cand.dims);
      await sess.run({ [inName]: t });
      return { layout: cand.layout, H: null, W: null, isStatic: false,
        note: `动态尺寸：${cand.layout} 探针通过（32×32）` };
    } catch (e) {
      errText += `\n[${cand.layout}] ${String(e.message || e)}`;
    }
  }

  const shape = core.parseExpectedShape(errText);
  const cfg = core.configFromShape(shape);
  if (cfg) {
    return { layout: cfg.layout, H: cfg.H, W: cfg.W, isStatic: true,
      note: `固定尺寸 ${cfg.W}×${cfg.H}，布局 ${cfg.layout}（由 ORT 报错推断）` };
  }
  return { layout: 'NCHW', H: 512, W: 512, isStatic: true,
    note: '未能探测，回退为 NCHW 512×512 —— 若报错请手动改布局/尺寸' };
}

async function loadModel(bytes, name) {
  initOrtEnv();
  setBusy(true);
  try {
    el('modelInfo').textContent = '正在创建会话…';
    const eps = epList(el('epSel').value);
    const t0 = performance.now();
    const sess = await createSession(bytes, eps);
    const dt = performance.now() - t0;
    S.session = sess;
    S.bytes = bytes;
    S.model = {
      name, mb: bytes.byteLength,
      inName: sess.inputNames[0], outName: sess.outputNames[0],
      ep: (sess.executionProviders || eps).join(','),
    };
    log(`模型已加载：${name}（${fmtMB(bytes.byteLength)}，${dt.toFixed(0)} ms）`, 'ok');
    log(`输入 ${S.model.inName} / 输出 ${S.model.outName} / 后端 ${S.model.ep}`);

    S.det = await detectInput(sess);
    log(`约定探测：${S.det.note}`, S.det.note.includes('未能') ? 'warn' : 'ok');

    applyDefaults();
    renderModelInfo();
    el('btnSave').disabled = !S.results.length;
    log('提示：若结果偏色/发灰，改「预处理」；若是彩色噪声，改「输入布局」。', 'warn');
  } catch (e) {
    log(`模型加载失败：${e.message || e}`, 'err');
    el('modelInfo').textContent = `加载失败：${e.message || e}`;
    S.session = null;
  } finally {
    setBusy(false);
  }
}

function renderModelInfo() {
  const m = S.model, d = S.det;
  const size = d.isStatic ? `${d.W}×${d.H}（固定）` : '动态（按右侧尺寸）';
  el('modelInfo').innerHTML =
    `模型 <b>${m.name}</b> · ${fmtMB(m.mb)}<br>` +
    `输入 <b>${m.inName}</b> · 输出 <b>${m.outName}</b><br>` +
    `布局 <b>${d.layout}</b> · 尺寸 <b>${size}</b><br>` +
    `后端 <b>${m.ep}</b>`;
}

/** 把探测结果写进控件（只在控件还是 auto 时改，避免覆盖用户手选） */
function applyDefaults() {
  const d = S.det;
  if (el('layoutSel').value === 'auto') el('layoutSel').value = d.layout;
  const auto = core.autoConfig({ layout: d.layout, isStatic: d.isStatic });
  el('preprocSel').value = auto.preproc;
  el('sizeInput').disabled = d.isStatic;
  if (d.isStatic) el('sizeInput').value = d.W;
  log(`默认预处理：${auto.preproc}（${auto.reason}）`);
}

/* ------------------------------------------------------------------ */
/* 图片                                                                */
/* ------------------------------------------------------------------ */
async function loadImageFiles(files) {
  for (const f of files) {
    if (!/^image\//.test(f.type) && !/\.(png|jpe?g|webp|bmp)$/i.test(f.name)) continue;
    const url = URL.createObjectURL(f);
    const img = new Image();
    img.decoding = 'async';
    await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
    S.images.push({ name: f.name, img, url });
    log(`已加入图片：${f.name}（${img.naturalWidth}×${img.naturalHeight}）`);
  }
  if (S.images.length) {
    S.cur = S.images.length - 1;
    showInput(S.cur);
    el('imgName').textContent = `${S.images.length} 张：${S.images.map((x) => x.name).join(', ')}`;
    el('resultPanel').style.display = 'none';
    el('emptyPanel').style.display = 'block';
  }
  el('btnConvert').disabled = S.busy || !S.session || !S.images.length;
}

function showInput(i) {
  const it = S.images[i];
  if (!it) return;
  el('inImg').src = it.url;
  el('capIn').textContent = `${it.name} · ${it.img.naturalWidth}×${it.img.naturalHeight}`;
}

/* ------------------------------------------------------------------ */
/* 转换                                                                */
/* ------------------------------------------------------------------ */
function targetSize() {
  const d = S.det;
  if (d.isStatic) return { W: d.W, H: d.H };
  let n = parseInt(el('sizeInput').value, 10) || 512;
  n = Math.max(32, Math.min(2048, Math.round(n / 32) * 32));
  el('sizeInput').value = n;
  return { W: n, H: n };
}

function resolveCfg() {
  const layout = el('layoutSel').value === 'auto' ? S.det.layout : el('layoutSel').value;
  const preproc = el('preprocSel').value === 'auto' ? 'imagenet' : el('preprocSel').value;
  const postproc = el('postprocSel').value;      // auto 时在拿到输出后再定
  return { layout, preproc, postproc };
}

/** 缩放 + 预处理 -> 张量；同时返回 letterbox 的内容区（用于裁掉黑边） */
function buildInput(item, W, H, layout, preproc) {
  const mode = el('resizeSel').value;
  const src = item.img;
  const rect = core.resolveRect(src.naturalWidth, src.naturalHeight, W, H, mode);
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, rect.dx, rect.dy, rect.dw, rect.dh);
  const rgba = ctx.getImageData(0, 0, W, H);
  const { data, dims } = core.preprocessRGBA(
    { data: rgba.data, width: W, height: H }, { layout, preproc });
  return { data, dims, rect, mode };
}

async function convertAll() {
  if (!S.session || !S.images.length) return;
  setBusy(true);
  S.results = [];
  el('strip').innerHTML = '';
  el('stripPanel').style.display = 'block';

  const cfg = resolveCfg();
  const { W, H } = targetSize();
  log(`开始转换：${S.images.length} 张，${W}×${H}，布局 ${cfg.layout}，预处理 ${cfg.preproc}`);

  for (let i = 0; i < S.images.length; i++) {
    const item = S.images[i];
    try {
      const t0 = performance.now();
      const inp = buildInput(item, W, H, cfg.layout, cfg.preproc);
      const inStats = core.tensorStats(inp.data);

      const tensor = new ort.Tensor('float32', inp.data, inp.dims);
      const t1 = performance.now();
      let res;
      try {
        res = await S.session.run({ [S.model.inName]: tensor });
      } catch (e) {
        // WebGPU 在个别图上会失败（或后端不支持某些算子）→ 用 WASM 重建一次
        if (String(S.model.ep).includes('webgpu')) {
          log(`后端失败（${e.message || e}），改用 WASM 重建会话…`, 'warn');
          S.session = await createSession(S.bytes, ['wasm']);
          S.model.ep = (S.session.executionProviders || ['wasm']).join(',');
          el('statEp').textContent = S.model.ep;
          res = await S.session.run({ [S.model.inName]: tensor });
        } else { throw e; }
      }
      const modelMs = performance.now() - t1;
      const y = res[S.model.outName];
      const outStats = core.tensorStats(y.data);

      const post = cfg.postproc === 'auto' ? core.guessPostproc(outStats) : cfg.postproc;
      const rgbaOut = core.toRGBA(y.data, y.dims, { postproc: post });

      // 画到结果 canvas：letterbox 时裁掉黑边；可选缩回原图尺寸
      const tmp = document.createElement('canvas');
      tmp.width = rgbaOut.width; tmp.height = rgbaOut.height;
      tmp.getContext('2d').putImageData(
        new ImageData(rgbaOut.data, rgbaOut.width, rgbaOut.height), 0, 0);

      const crop = inp.mode === 'letterbox'
        ? core.contentRect(inp.rect, W, H)
        : { x: 0, y: 0, w: rgbaOut.width, h: rgbaOut.height };
      const fit = el('fitOrig').checked;
      const outW = fit ? item.img.naturalWidth : crop.w;
      const outH = fit ? item.img.naturalHeight : crop.h;

      const cv = document.createElement('canvas');
      cv.width = outW; cv.height = outH;
      cv.getContext('2d').drawImage(tmp, crop.x, crop.y, crop.w, crop.h, 0, 0, outW, outH);

      const totalMs = performance.now() - t0;
      S.results.push({ name: item.name, canvas: cv, modelMs, totalMs,
        inRange: [inStats.min, inStats.max], outRange: [outStats.min, outStats.max],
        post, shape: y.dims });

      el('statModel').textContent = `${modelMs.toFixed(0)} ms`;
      el('statTotal').textContent = `${totalMs.toFixed(0)} ms`;
      el('statEp').textContent = S.model.ep;
      el('statShape').textContent = (inp.dims || []).join('×');
      el('rangeInfo').innerHTML =
        `输入值域 <b>[${inStats.min.toFixed(2)}, ${inStats.max.toFixed(2)}]</b><br>` +
        `输出值域 <b>[${outStats.min.toFixed(2)}, ${outStats.max.toFixed(2)}]</b>` +
        ` → 后处理 <b>${post}</b>`;
      log(`${item.name}：模型 ${modelMs.toFixed(0)} ms / 总 ${totalMs.toFixed(0)} ms，` +
          `输出 ${y.dims.join('×')}，后处理 ${post}`, 'ok');
      S.lastResolved = { cfg, post, W, H, crop };
    } catch (e) {
      log(`${item.name} 失败：${e.message || e}`, 'err');
    }
  }

  renderStrip();
  if (S.results.length) {
    el('emptyPanel').style.display = 'none';
    el('resultPanel').style.display = 'block';
    showResult(S.results.length - 1);
  }
  setBusy(false);
}

function showResult(i) {
  const r = S.results[i];
  if (!r) return;
  const host = el('outCanvas');
  host.width = r.canvas.width;
  host.height = r.canvas.height;
  host.getContext('2d').drawImage(r.canvas, 0, 0);
  el('capOut').textContent = `${r.name} · ${r.canvas.width}×${r.canvas.height} · ${r.modelMs.toFixed(0)} ms`;
  showInput(Math.min(S.cur, S.images.length - 1));
  [...el('strip').children].forEach((c, k) => c.classList.toggle('sel', k === i));
  el('btnSave').disabled = false;
}

function renderStrip() {
  const strip = el('strip');
  strip.innerHTML = '';
  S.results.forEach((r, i) => {
    const box = document.createElement('div');
    box.className = 'th';
    const th = document.createElement('canvas');
    const w = 78, h = Math.max(1, Math.round(r.canvas.height / r.canvas.width * w));
    th.width = w; th.height = h;
    th.getContext('2d').drawImage(r.canvas, 0, 0, w, h);
    const cap = document.createElement('span');
    cap.textContent = `${r.modelMs.toFixed(0)}ms`;
    box.appendChild(th);
    box.appendChild(cap);
    box.onclick = () => showResult(i);
    strip.appendChild(box);
  });
  el('btnSave').disabled = !S.results.length;
}

/* ------------------------------------------------------------------ */
/* 下载                                                                */
/* ------------------------------------------------------------------ */
function download() {
  const i = [...el('strip').children].findIndex((c) => c.classList.contains('sel'));
  const r = S.results[i >= 0 ? i : S.results.length - 1];
  if (!r) return;
  r.canvas.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = r.name.replace(/\.[^.]+$/, '') + '_converted.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, 'image/png');
  log(`已导出 ${r.name.replace(/\.[^.]+$/, '')}_converted.png`);
}

/* ------------------------------------------------------------------ */
/* 事件绑定                                                            */
/* ------------------------------------------------------------------ */
function wireDnD(boxId, onFiles) {
  const box = el(boxId);
  const pick = () => (boxId === 'modelDrop' ? el('modelInput') : el('imgInput')).click();
  box.onclick = pick;
  box.ondragover = (e) => { e.preventDefault(); box.classList.add('over'); };
  box.ondragleave = () => box.classList.remove('over');
  box.ondrop = (e) => {
    e.preventDefault();
    box.classList.remove('over');
    onFiles([...e.dataTransfer.files]);
  };
}

function main() {
  fillSelect(el('preprocSel'), core.PREPROC_OPTIONS);
  fillSelect(el('postprocSel'), core.POSTPROC_OPTIONS);
  el('preprocSel').value = 'imagenet';
  el('postprocSel').value = 'auto';

  wireDnD('modelDrop', (files) => {
    const f = files.find((x) => /\.onnx$/i.test(x.name)) || files[0];
    if (!f) return;
    el('modelName').textContent = f.name;
    f.arrayBuffer().then((buf) => loadModel(new Uint8Array(buf), f.name));
  });
  wireDnD('imgDrop', (files) => loadImageFiles(files));

  el('modelInput').onchange = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    el('modelName').textContent = f.name;
    await loadModel(new Uint8Array(await f.arrayBuffer()), f.name);
  };
  el('imgInput').onchange = (e) => loadImageFiles([...e.target.files]);

  el('presetSelect').onchange = async (e) => {
    const url = e.target.value;
    if (!url) return;
    el('modelName').textContent = url.split('/').pop() + '（内置）';
    initOrtEnv();
    setBusy(true);
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      await loadModel(new Uint8Array(await r.arrayBuffer()), url.split('/').pop());
    } catch (err) {
      log(`内置模型加载失败：${err.message}`, 'err');
      setBusy(false);
    }
  };

  el('btnConvert').onclick = convertAll;
  el('btnSave').onclick = download;
  el('btnReprobe').onclick = async () => {
    if (!S.session) return;
    setBusy(true);
    try {
      S.det = await detectInput(S.session);
      applyDefaults();
      renderModelInfo();
      log(`重新探测：${S.det.note}`, 'ok');
    } finally { setBusy(false); }
  };

  el('epSel').onchange = () => {
    if (!S.bytes) return;
    loadModel(S.bytes, S.model ? S.model.name : 'model.onnx');
  };

  initOrtEnv();
  log('就绪：请选择/拖入 .onnx 模型，再拖入图片。');
  log('内置模型可直接在下拉框里选（已按各自约定预设好参数）。', 'warn');
}

main();
