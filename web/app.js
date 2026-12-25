/**
 * AnimeGANv3 · Face to Ghibli-c1 —— 浏览器端图片风格转换
 *
 * 模型：AnimeGANv3_large_Ghibli_c1_e299.onnx（6.65 MB，DTGAN 架构）
 *   · 输入/输出均为 **NHWC** float32 [1,H,W,3]，取值 [-1,1]
 *   · H/W **动态**，可选任意尺寸（实测 256/384/512/768 均可用）
 *   · 归一化配置由 Python 侧 12 组合穷举实验确定：
 *       预处理 x = (pixel - 127.5) / 127.5
 *       后处理 pixel = (y + 1.0) * 127.5
 *
 * 执行后端：WebGPU > WASM(SIMD)。模型只有 opset 9 的常规算子
 * （Conv/Add/Mul/Div/Sqrt/LeakyRelu/Tanh/Reshape/Transpose/Upsample 等），
 * 两条后端都能跑。
 */

import * as ort from './vendor/ort/ort.webgpu.bundle.min.mjs';

const MODEL_URL = 'models/animeganv3_ghibli_c1.onnx';
const MEAN = 127.5;
const STD = 127.5;
const MAX_SIDE_HINT = 2048;   // 超大图给出提示（避免浏览器内存爆掉）

const state = {
  session: null,
  backend: '-',
  layout: 'NHWC',        // 由模型声明自动判定
  dynamic: true,
  inputName: null,
  outputName: null,
  srcImage: null,        // 原始 Image 对象
  outCanvas: document.createElement('canvas'),
  busy: false,
  lastMs: 0,
  fallbackTried: false,  // WebGPU 失败后是否已尝试回退到 WASM
  lastResult: null,      // 最近一次结果（用于对比条切换等重绘）
};

const el = (id) => document.getElementById(id);

/* ------------------------------------------------------------------ */
/* 日志 / 状态                                                         */
/* ------------------------------------------------------------------ */
function log(msg, kind = 'info') {
  const box = el('log');
  const line = document.createElement('div');
  line.className = `line ${kind}`;
  line.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
  box.appendChild(line);
  box.scrollTop = box.scrollHeight;
  while (box.childElementCount > 300) box.removeChild(box.firstChild);
}

function setState(t) { el('statState').textContent = t; }
function setBusy(b) {
  state.busy = b;
  el('prog').classList.toggle('on', b);
  el('btnConvert').disabled = b || !state.srcImage;
  el('fileInput').disabled = b;
}

/* ------------------------------------------------------------------ */
/* 模型加载                                                            */
/* ------------------------------------------------------------------ */
/** WebGPU 失败时回退到 WASM 后端重建会话。
 *
 *  实测某些动态尺寸下 WebGPU 的 Add 算子会失败
 *  （"Can't perform binary op on the given tensors"），
 *  WASM 后端没有这个限制，可以兜住。
 */
async function fallbackToWasm() {
  if (state.fallbackTried) return false;
  state.fallbackTried = true;
  log('WebGPU 执行失败，改用 WASM(CPU) 后端重试…', 'warn');
  setState('回退 WASM…');
  try {
    const s = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    state.session = s;
    state.inputName = s.inputNames[0];
    state.outputName = s.outputNames[0];
    state.backend = (s.executionProviders || ['wasm']).join(',');
    el('statBackend').textContent = state.backend;
    await s.run({ [state.inputName]: new ort.Tensor('float32', new Float32Array(64 * 64 * 3), [1, 64, 64, 3]) });
    log(`已切换到 ${state.backend}`, 'ok');
    setState('就绪(WASM)');
    return true;
  } catch (e) {
    log(`WASM 回退也失败：${e.message}`, 'err');
    return false;
  }
}

async function loadModel() {
  ort.env.wasm.wasmPaths = 'vendor/ort/';
  ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
  ort.env.wasm.simd = true;
  ort.env.logLevel = 'warning';

  const providers = [];
  if ('gpu' in navigator) providers.push('webgpu');
  providers.push('wasm');

  const t0 = performance.now();
  setState('加载中…');
  log(`加载模型 ${MODEL_URL} …`);
  try {
    state.session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: providers,
      graphOptimizationLevel: 'all',
    });
  } catch (e) {
    setState('加载失败');
    log(`模型加载失败：${e.message}`, 'err');
    throw e;
  }

  const inp = state.session.inputNames[0];
  const out = state.session.outputNames[0];
  state.inputName = inp;
  state.outputName = out;
  state.backend = (state.session.executionProviders || providers).join(',');
  const dt = performance.now() - t0;

  log(`模型就绪（${dt.toFixed(0)} ms）`, 'ok');
  log(`输入名 ${inp} / 输出名 ${out}`);
  log(`执行后端 ${state.backend}`);
  el('statBackend').textContent = state.backend;
  setState('就绪');

  // 预热：让 wasm 编译与图优化不计入首次转换
  await runOnce(new Float32Array(256 * 256 * 3), 256, 256);
  log('预热完成', 'ok');
}

/* ------------------------------------------------------------------ */
/* 推理核心                                                            */
/* ------------------------------------------------------------------ */
async function runOnce(floatData, w, h) {
  // ⚠️ 必须显式传 w/h：图片缩放后 **不一定是正方形**
  //   （例：1279×1705 按最大边 384 缩放 → 384×512）
  //   早期版本用 size=round(sqrt(len/3)) 假设正方形，对非方形输入会直接抛错。
  if (!w || !h) throw new Error(`缺少输入尺寸 w=${w} h=${h}`);
  if (floatData.length !== w * h * 3) {
    throw new Error(`张量长度 ${floatData.length} 与 ${w}×${h}×3 = ${w * h * 3} 不符`);
  }
  const shape = state.layout === 'NHWC' ? [1, h, w, 3] : [1, 3, h, w];
  const tensor = new ort.Tensor('float32', floatData, shape);
  const feeds = {};
  feeds[state.inputName] = tensor;

  const t0 = performance.now();
  const wall0 = Date.now();
  const res = await state.session.run(feeds);
  let dt = performance.now() - t0;
  // 无头浏览器的虚拟时钟下 performance.now() 可能不前进（返回 0），
  // 用挂钟时间兜底，避免统计显示成 "0 ms"（本项目实测踩过）
  if (!(dt > 0)) dt = Date.now() - wall0;

  const y = res[state.outputName];
  return { data: y.data, dims: y.dims, ms: dt, w, h };
}

/** 把数值向下取整到 32 的倍数（且不小于 64） */
function snap32(v) {
  return Math.max(64, Math.floor(v / 32) * 32);
}

/** 选定本次送进模型的尺寸（最大边），并对齐到 32 的倍数。
 *
 *  ⚠️ 为什么必须对齐 32：
 *  该模型内部有 GlobalAveragePool + Resize/Upsample 的"压缩再放大"结构（LADE 归一化），
 *  当 H 或 W 不是 32 的倍数时，下采样与上采样的空间尺寸会对不上，
 *  残差相加会直接失败：
 *      [WebGPU] Kernel "[Add] generator/main/add" failed.
 *      Error: Can't perform binary op on the given tensors
 *  实测 1279×1705 触发该错误，而 512/384/256/768 都是 32 的倍数所以正常。
 *  同时给一个上限，避免超大图把显存/内存打爆。
 */
const MAX_INFER_SIDE = 1024;
function pickInferSize() {
  const v = el('sizeSelect').value;
  const sw = state.srcImage.naturalWidth;
  const sh = state.srcImage.naturalHeight;
  const longest = Math.max(sw, sh);

  let target;
  if (v === 'orig') {
    // 原始尺寸：上限裁剪，避免超长边导致显存不足
    target = Math.min(longest, MAX_INFER_SIDE);
    if (longest > MAX_INFER_SIDE) {
      log(`原始尺寸 ${longest}px 超过上限 ${MAX_INFER_SIDE}px，已按上限处理`, 'warn');
    }
  } else {
    target = parseInt(v, 10);
  }
  return snap32(target);
}

/** 把原图按最大边缩放到 target，保持长宽比；返回 {canvas,w,h}
 *  w/h 会对齐到 32 的倍数，避免模型内部上/下采样尺寸不匹配（见 pickInferSize 注释）
 */
function makeInputCanvas(target) {
  const sw = state.srcImage.naturalWidth;
  const sh = state.srcImage.naturalHeight;
  const scale = target / Math.max(sw, sh);
  let w = Math.max(64, Math.round(sw * scale));
  let h = Math.max(64, Math.round(sh * scale));
  // 两个方向都对齐（否则某一边不是 32 的倍数同样会崩）
  w = snap32(w);
  h = snap32(h);

  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(state.srcImage, 0, 0, w, h);
  return { canvas: c, w, h };
}

/** 像素图 -> NHWC float32 [-1,1] */
function toTensor(canvas) {
  const { width: w, height: h } = canvas;
  const { data } = canvas.getContext('2d', { willReadFrequently: true })
    .getImageData(0, 0, w, h);
  const out = new Float32Array(w * h * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    out[j] = (data[i] - MEAN) / STD;
    out[j + 1] = (data[i + 1] - MEAN) / STD;
    out[j + 2] = (data[i + 2] - MEAN) / STD;
  }
  return out;
}

/** 网络输出 -> ImageData（固定仿射还原，与 Python 侧一致）
 *
 *  ⚠️ 不能依赖 res.dims 取 H/W：
 *  WebGPU 执行后端返回的 dims 是 [1, null, null, 3]（动态维度未回填），
 *  直接用会抛 "dims[1] must be an integer, got: null"（本项目实测踩过）。
 *  该模型输出空间尺寸与输入一致，所以由调用方把已知的 w/h 传进来。
 */
function toImageData(res, w, h) {
  const src = res.data;
  if (src.length !== w * h * 3) {
    throw new Error(`输出长度 ${src.length} 与 ${w}×${h}×3 不符`);
  }
  const img = new ImageData(w, h);
  const d = img.data;
  for (let i = 0, j = 0; i < src.length; i += 3, j += 4) {
    d[j] = Math.max(0, Math.min(255, (src[i] + 1) * MEAN));
    d[j + 1] = Math.max(0, Math.min(255, (src[i + 1] + 1) * MEAN));
    d[j + 2] = Math.max(0, Math.min(255, (src[i + 2] + 1) * MEAN));
    d[j + 3] = 255;
  }
  return img;
}

/* ------------------------------------------------------------------ */
/* 主流程：上传 -> 转换                                                */
/* ------------------------------------------------------------------ */
async function convert() {
  if (!state.session || !state.srcImage || state.busy) return;
  setBusy(true);
  el('statMs').textContent = '-';

  try {
    const target = pickInferSize();
    const { canvas, w, h } = makeInputCanvas(target);
    log(`输入预处理：原图 ${state.srcImage.naturalWidth}×${state.srcImage.naturalHeight} → ${w}×${h}`);
    el('statIn').textContent = `${w}×${h}`;

    const tensor = toTensor(canvas);
    let res;
    try {
      res = await runOnce(tensor, w, h);        // 显式传 w/h，支持非方形
    } catch (e) {
      // WebGPU 在部分动态尺寸下会挂（Add 算子），回退 WASM 重试一次
      if (state.backend.includes('webgpu') && !state.fallbackTried) {
        log(`首次推理失败：${e.message}`, 'warn');
        const ok = await fallbackToWasm();
        if (!ok) throw e;
        res = await runOnce(tensor, w, h);
      } else {
        throw e;
      }
    }
    state.lastMs = res.ms;

    const imgData = toImageData(res, res.w, res.h);   // 输出尺寸 = 输入尺寸
    // 输出画布 = 模型输出尺寸
    state.outCanvas.width = imgData.width;
    state.outCanvas.height = imgData.height;
    state.outCanvas.getContext('2d').putImageData(imgData, 0, 0);

    // 结果以原始尺寸展示（放大回用户上传的尺寸，保持"同尺寸返回"的直觉）
    const sw = state.srcImage.naturalWidth;
    const sh = state.srcImage.naturalHeight;
    const out = document.createElement('canvas');
    out.width = sw; out.height = sh;
    const octx = out.getContext('2d');
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(state.outCanvas, 0, 0, sw, sh);

    el('outImg').src = out.toDataURL('image/png');
    el('capOut').textContent = `${sw}×${sh}`;
    el('headInfo').textContent =
      `模型输入 ${w}×${h} · 输出 ${sw}×${sh} · ${res.ms.toFixed(0)} ms · ${state.backend}`;
    el('resultPanel').style.display = 'flex';
    el('empty').style.display = 'none';

    el('statMs').textContent = `${res.ms.toFixed(0)} ms`;
    log(`转换完成：模型输出 ${imgData.width}×${imgData.height}，耗时 ${res.ms.toFixed(0)} ms`, 'ok');
    el('btnSave').disabled = false;
    el('btnReset').disabled = false;
  } catch (e) {
    const st = (e && e.stack) ? e.stack.split('\n').slice(0, 6).join(' | ') : '(no stack)';
    log(`转换失败：${e.message}`, 'err');
    log(`堆栈：${st}`, 'err');
    console.error(e);
  } finally {
    setBusy(false);
  }
}

/* ------------------------------------------------------------------ */
/* 输入源                                                              */
/* ------------------------------------------------------------------ */
/** 显示左侧原图。
 *  用 <img src=dataURL> 而不是 canvas：实测在无头/软件渲染环境下
 *  canvas 的 drawImage 有时不刷新屏幕，而 <img> 一定可见（本项目踩过两次）。
 */
function showOriginal(img, name, w, h) {
  const maxShow = 900;
  const s = Math.min(1, maxShow / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.round(w * s);
  c.height = Math.round(h * s);
  const ctx = c.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, c.width, c.height);
  el('inImg').src = c.toDataURL('image/png');
  el('capIn').textContent = `${w}×${h}`;
  el('resultPanel').style.display = 'flex';
  el('empty').style.display = 'none';
  if (name) el('dropHint').textContent = `${name}（${w}×${h}）`;
}

function loadFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    log(`不是图片文件：${file.type || file.name}`, 'err');
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    state.srcImage = img;
    const w = img.naturalWidth, h = img.naturalHeight;
    showOriginal(img, file.name, w, h);
    log(`已载入 ${file.name}  ${w}×${h}  ${(file.size / 1024).toFixed(0)} KB`, 'ok');
    if (Math.max(w, h) > MAX_SIDE_HINT) {
      log(`提示：图片较大（${Math.max(w, h)}px），建议把推理尺寸设为 512 以控制耗时`, 'warn');
    }
    el('btnConvert').disabled = false;
    el('btnReset').disabled = false;
  };
  img.onerror = () => { URL.revokeObjectURL(url); log('图片解码失败', 'err'); };
  img.src = url;
}

/* ------------------------------------------------------------------ */
/* 自检模式：?selftest=1                                               */
/*   用程序生成的合成人脸跑完整链路，并把日志回传后端（?report=1），
 *   便于在无头浏览器里做文本化验证（截图渲染在无头环境不可靠）。
 * ------------------------------------------------------------------ */
function makeSyntheticFace(size) {
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const g = c.getContext('2d');
  const s = size / 512;
  const grad = g.createLinearGradient(0, 0, size, size);
  grad.addColorStop(0, '#dfe6ef'); grad.addColorStop(1, '#b9c4d2');
  g.fillStyle = grad; g.fillRect(0, 0, size, size);
  g.fillStyle = '#e8c39e';
  g.beginPath(); g.ellipse(size / 2, 280 * s, 130 * s, 165 * s, 0, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#fff';
  for (const sx of [200 * s, 312 * s]) {
    g.beginPath(); g.ellipse(sx, 245 * s, 30 * s, 18 * s, 0, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#3a2c1e';
    g.beginPath(); g.arc(sx, 245 * s, 12 * s, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fff';
  }
  g.strokeStyle = '#7a5340'; g.lineWidth = 8 * s;
  g.beginPath(); g.moveTo(172 * s, 208 * s); g.lineTo(232 * s, 216 * s); g.stroke();
  g.beginPath(); g.moveTo(340 * s, 208 * s); g.lineTo(280 * s, 216 * s); g.stroke();
  g.strokeStyle = '#b0616c'; g.lineWidth = 6 * s;
  g.beginPath(); g.arc(size / 2, 345 * s, 50 * s, 0.12 * Math.PI, 0.88 * Math.PI); g.stroke();
  g.fillStyle = '#4a3a28';
  g.beginPath(); g.ellipse(size / 2, 168 * s, 136 * s, 84 * s, 0, Math.PI, 2 * Math.PI); g.fill();
  return c;
}

async function selfTest(report) {
  log('=== 自检模式 ===', 'warn');
  try {
    const c = makeSyntheticFace(512);
    const img = new Image();
    await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = c.toDataURL('image/png'); });
    state.srcImage = img;
    el('sizeSelect').value = '512';

    // 与 loadFile 一致地展示左侧输入面板（自检路径不走 loadFile，需手动补）
    showOriginal(img, '自检合成图', img.naturalWidth, img.naturalHeight);

    await convert();

    const im = el('outImg');
    if (!im.src) throw new Error('未产生输出图');
    if (!im.complete) await new Promise((r) => { im.onload = r; im.onerror = r; });

    const probe = document.createElement('canvas');
    probe.width = im.naturalWidth; probe.height = im.naturalHeight;
    probe.getContext('2d').drawImage(im, 0, 0);
    const px = probe.getContext('2d').getImageData(0, 0, probe.width, probe.height).data;
    let mean = 0, n = px.length / 4, vs = 0;
    for (let i = 0; i < px.length; i += 4) mean += px[i];
    mean /= n;
    for (let i = 0; i < px.length; i += 4) vs += (px[i] - mean) ** 2;
    const std = Math.sqrt(vs / n);

    // 彩色像素占比：若输出是纯灰/纯黑，这里会接近 0
    let colorful = 0;
    for (let i = 0; i < px.length; i += 4) {
      const mx = Math.max(px[i], px[i + 1], px[i + 2]);
      const mn = Math.min(px[i], px[i + 1], px[i + 2]);
      if (mx - mn > 12) colorful++;
    }
    const colorRatio = colorful / n;

    if (!(std > 1)) throw new Error(`输出近似常量（std=${std.toFixed(3)}）`);
    if (!(colorRatio > 0.02)) throw new Error(`输出几乎无彩色（ratio=${colorRatio.toFixed(4)}）`);

    document.documentElement.dataset.selftest = 'pass';
    setState('自检通过');
    log(`SELFTEST-PASS backend=${state.backend} ms=${state.lastMs.toFixed(0)} `
      + `outMean=${mean.toFixed(1)} outStd=${std.toFixed(2)} colorRatio=${colorRatio.toFixed(3)} `
      + `size=${probe.width}x${probe.height}`, 'ok');
  } catch (e) {
    document.documentElement.dataset.selftest = 'fail';
    setState('自检失败');
    log(`SELFTEST-FAIL ${e.message}`, 'err');
  }

  if (report) {
    try {
      const text = el('log').innerText || el('log').textContent || '';
      const r = await fetch('api/debug/log', { method: 'POST', body: text });
      console.log('log reported', r.status);
    } catch (e) { console.warn('log report failed', e); }
  }
}

/* ------------------------------------------------------------------ */
/* 绑定                                                                */
/* ------------------------------------------------------------------ */
window.addEventListener('error', (e) => log(`未捕获错误：${e.message}`, 'err'));
window.addEventListener('unhandledrejection', (e) =>
  log(`未处理的 Promise 拒绝：${e.reason?.message || e.reason}`, 'err'));

async function boot() {
  const params = new URLSearchParams(location.search);

  el('fileInput').addEventListener('change', (e) => loadFile(e.target.files[0]));

  const drop = el('drop');
  drop.addEventListener('click', () => el('fileInput').click());
  ['dragenter', 'dragover'].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) loadFile(f);
  });

  el('btnConvert').addEventListener('click', convert);
  el('btnSave').addEventListener('click', () => {
    const src = el('outImg').src;
    if (!src) return;
    const a = document.createElement('a');
    a.download = `ghibli_${Date.now()}.png`;
    a.href = src;
    a.click();
    log('已下载结果图');
  });
  el('btnReset').addEventListener('click', () => {
    state.srcImage = null;
    el('outImg').src = '';
    el('inImg').src = '';
    el('resultPanel').style.display = 'none';
    el('empty').style.display = 'block';
    el('dropHint').textContent = '支持 JPG / PNG / WebP';
    el('btnConvert').disabled = true;
    el('btnSave').disabled = true;
    el('btnReset').disabled = true;
    el('statMs').textContent = '-';
    el('statIn').textContent = '-';
    el('capIn').textContent = '-';
    el('capOut').textContent = '-';
    el('headInfo').textContent = '-';
    log('已清除');
  });

  try {
    await loadModel();
  } catch (_) {
    el('btnConvert').disabled = true;
    return;
  }

  // ?size=512|384|256|768|orig 可覆盖推理尺寸（用于验证/演示）
  const qs = params.get('size');
  if (qs && [...el('sizeSelect').options].some((o) => o.value === qs)) {
    el('sizeSelect').value = qs;
    log(`按参数设置推理尺寸：${qs}`);
  }

  if (params.get('selftest') === '1') {
    await selfTest(params.get('report') === '1');
  } else if (params.get('image')) {
    // ?image=<同源路径> —— 便于无头验证/演示直接指定图片
    try {
      const url = params.get('image');
      log(`按参数载入图片：${url}`);
      const img = new Image();
      await new Promise((res, rej) => { img.onload = res; img.onerror = () => rej(new Error('加载失败')); img.src = url; });
      state.srcImage = img;
      showOriginal(img, url.split('/').pop(), img.naturalWidth, img.naturalHeight);
      el('btnConvert').disabled = false;
      el('btnReset').disabled = false;
      log(`已载入 ${img.naturalWidth}×${img.naturalHeight}`, 'ok');
      if (params.get('auto') === '1') await convert();
    } catch (e) {
      log(`按参数载入失败：${e.message}`, 'err');
    }
  }
}

document.addEventListener('DOMContentLoaded', boot);
