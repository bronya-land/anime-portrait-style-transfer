/**
 * 37 前端核心自检（Node 跑 JS，与 Python 真值逐像素对账）
 *
 * 验证的是 web/playground_core.js —— 也就是浏览器里真正用的那段数学：
 *   ① RGBA -> 张量的布局与预处理是否与 Python 完全一致
 *   ② 用 ORT(wasm) 跑出的输出是否与 Python(onnxruntime) 一致
 *   ③ 后处理（值域映射 + 四通道字节化）是否一致
 *   ④ 缩放几何 / 报错形状解析这些纯函数的行为
 *
 * 用法（先跑 36_prep_selftest.py）：
 *   node Anime_v3/scripts/37_selftest_playground.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, '..');                       // Anime_v3/
const DIR = join(ROOT, 'outputs', 'exp_v3', 'selftest');

const core = await import(new URL('../web/playground_core.js', import.meta.url));
const ort = await import(new URL('../web/vendor/ort/ort.wasm.min.mjs', import.meta.url));

let pass = 0, fail = 0;
function check(name, ok, detail = '') {
  if (ok) { pass++; console.log(`  PASS  ${name}${detail ? '  ' + detail : ''}`); }
  else { fail++; console.log(`  FAIL  ${name}  ${detail}`); }
}

function readF32(name) {
  const b = readFileSync(join(DIR, name));
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
function readU8(name) {
  return new Uint8Array(readFileSync(join(DIR, name)));
}
const maxAbsDiff = (a, b) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (d > m) m = d; }
  return m;
};

/* ------------------------------------------------------------------ */
/* A. 纯函数                                                           */
/* ------------------------------------------------------------------ */
console.log('\n[A] 纯函数');
{
  const r = core.resolveRect(1000, 500, 512, 512, 'letterbox');
  check('letterbox 等比：dw/dh', r.dw === 512 && r.dh === 256, `dw=${r.dw} dh=${r.dh}`);
  check('letterbox 居中：dx/dy', r.dx === 0 && r.dy === 128, `dx=${r.dx} dy=${r.dy}`);
  const s = core.resolveRect(1000, 500, 512, 512, 'stretch');
  check('stretch 填满', s.dw === 512 && s.dh === 512 && s.dx === 0);

  const shape = core.parseExpectedShape(
    'Error: invalid dimension for input "input" got: [1,3,32,32] expected: [1,3,512,512]');
  check('报错形状解析', Array.isArray(shape) && shape.join(',') === '1,3,512,512',
    JSON.stringify(shape));
  const cfg = core.configFromShape([1, 3, 512, 512]);
  check('NCHW 形状->布局/尺寸', cfg.layout === 'NCHW' && cfg.H === 512 && cfg.W === 512);
  const cfg2 = core.configFromShape([1, 512, 512, 3]);
  check('NHWC 形状->布局/尺寸', cfg2.layout === 'NHWC' && cfg2.H === 512 && cfg2.W === 512);
  check('auto 推断：NHWC -> pm1', core.autoConfig({ layout: 'NHWC', isStatic: false }).preproc === 'pm1');
  check('auto 推断：NCHW 固定 -> imagenet',
    core.autoConfig({ layout: 'NCHW', isStatic: true }).preproc === 'imagenet');
  check('后处理推断 [-1,1]', core.guessPostproc({ min: -0.9, max: 0.95 }) === 'pm1');
  check('后处理推断 [0,255]', core.guessPostproc({ min: 0.2, max: 250 }) === '255');
  check('后处理推断 [0,1]', core.guessPostproc({ min: 0.01, max: 0.9 }) === 'pm1'
    || core.guessPostproc({ min: 0.01, max: 0.9 }) === '01');
}

/* ------------------------------------------------------------------ */
/* B. 预处理：JS 张量 vs Python 张量                                    */
/* ------------------------------------------------------------------ */
console.log('\n[B] 预处理一致性（RGBA -> 张量）');
const rgba = readU8('rgba512.bin');
const img = { data: rgba, width: 512, height: 512 };

const tNCHW = core.preprocessRGBA(img, { layout: 'NCHW', preproc: 'imagenet' });
const refNCHW = readF32('nchw_in.bin');
check('NCHW 维度', tNCHW.dims.join(',') === '1,3,512,512', JSON.stringify(tNCHW.dims));
check('NCHW 数值一致', tNCHW.data.length === refNCHW.length && maxAbsDiff(tNCHW.data, refNCHW) < 1e-6,
  `maxdiff=${maxAbsDiff(tNCHW.data, refNCHW).toExponential(2)}`);

const tNHWC = core.preprocessRGBA(img, { layout: 'NHWC', preproc: 'pm1' });
const refNHWC = readF32('nhwc_in.bin');
check('NHWC 维度', tNHWC.dims.join(',') === '1,512,512,3', JSON.stringify(tNHWC.dims));
check('NHWC 数值一致', maxAbsDiff(tNHWC.data, refNHWC) < 1e-6,
  `maxdiff=${maxAbsDiff(tNHWC.data, refNHWC).toExponential(2)}`);

/* ------------------------------------------------------------------ */
/* C. 端到端：JS + ORT(wasm) vs Python(onnxruntime)                     */
/* ------------------------------------------------------------------ */
console.log('\n[C] 端到端推理 + 后处理');
const BASE = process.env.PLAYGROUND_BASE || 'http://127.0.0.1:8099/';
// Node 里动态 import() 只接受 file:，所以 loader(mjs) 走 file URL、wasm 二进制直接给字节；
// 模型本体仍走 http（与浏览器行为一致：fetch 字节再交给 ORT）。
const ORT_DIR = new URL('../web/vendor/ort/', import.meta.url);
ort.env.wasm.wasmPaths = { mjs: new URL('ort-wasm-simd-threaded.mjs', ORT_DIR).href };
ort.env.wasm.wasmBinary = new Uint8Array(readFileSync(new URL('ort-wasm-simd-threaded.wasm', ORT_DIR)));
ort.env.wasm.numThreads = 1;
ort.env.logLevel = 'error';
console.log('  服务地址:', BASE);

for (const [tag, modelRel, tensor, refOut, outLayout, postproc] of [
  ['NCHW 部署版', 'models/deploy_nchw_512.onnx', tNCHW, 'nchw_out.bin', 'NCHW', '255'],
  ['NHWC 原始版', 'models/animeganv3_ghibli_c1.onnx', tNHWC, 'nhwc_out.bin', 'NHWC', 'pm1'],
]) {
  // 与浏览器一致：用 fetch 取模型字节再交给 ORT（用户上传文件走的也是这条路径）
  try {
  const bytes = new Uint8Array(await (await fetch(BASE + modelRel)).arrayBuffer());
  const sess = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  const feeds = { [sess.inputNames[0]]: new ort.Tensor('float32', tensor.data, tensor.dims) };
  const t0 = performance.now();
  const res = await sess.run(feeds);
  const ms = performance.now() - t0;
  const y = res[sess.outputNames[0]];
  const ref = readF32(refOut);
  // wasm 后端与 CPU EP 的浮点累加顺序不同：[-1,1] 输出差约 1e-5，[0,255] 输出按比例约 1e-3；
  // 容差按输出尺度给 5e-3（相当于 255 量级的 1/50000，且最终字节差 ≤1）。
  const dOut = maxAbsDiff(y.data, ref);
  check(`${tag} 输出数值一致 (${ms.toFixed(0)} ms)`, dOut < 5e-3,
    `maxdiff=${dOut.toExponential(2)}（容差 5e-3）`);

  const stats = core.tensorStats(y.data);
  const auto = core.guessPostproc(stats);
  check(`${tag} 自动后处理推断`, auto === (postproc === '255' ? '255' : 'pm1'),
    `推断=${auto} 期望=${postproc} range=[${stats.min.toFixed(2)},${stats.max.toFixed(2)}]`);

  const rgbaOut = core.toRGBA(y.data, y.dims, { postproc });
  if (outLayout === 'NCHW') {
    const refU8 = readU8('nchw_out_u8.bin');
    const d = maxAbsDiff(rgbaOut.data, refU8);
    check(`${tag} 后处理字节一致`, d <= 1, `maxdiff=${d}`);
  }
  check(`${tag} 输出尺寸`, rgbaOut.width === 512 && rgbaOut.height === 512,
    `${rgbaOut.width}x${rgbaOut.height}`);
  await sess.release();
  } catch (e) {
    check(`${tag} 端到端`, false, String(e.message || e).slice(0, 160));
  }
}

console.log(`\n结果：${pass} 通过 / ${fail} 失败`);
process.exit(fail ? 1 : 0);
