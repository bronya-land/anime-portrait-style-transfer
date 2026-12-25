/**
 * playground_core.js —— 纯函数核心（无 DOM、无 ORT 依赖）
 *
 * 为什么单独拆一个文件：浏览器页面和 Node 自检脚本可以共用同一套
 * 「布局 / 预处理 / 后处理 / 缩放几何」的数学，这样 Node 侧就能拿
 * Python(onnxruntime) 的结果做逐像素对账，不必靠肉眼看浏览器截图。
 *
 * 约定：
 *   - 输入图统一用 RGBA 字节（canvas getImageData 的原始格式）
 *   - 模型张量统一 float32
 *   - 只在"值域"和"布局"这两件事上做映射，不做任何插值（缩放由 canvas 负责）
 */

/* ------------------------------------------------------------------ */
/* 常量：与 Python 侧 scripts/exp_common.py 完全一致                    */
/* ------------------------------------------------------------------ */
export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

/** 预处理模式 */
export const PREPROC_OPTIONS = [
  { id: 'auto', label: '自动（按模型布局推断）' },
  { id: 'imagenet', label: 'ImageNet 标准化 (p/255-μ)/σ  ← 平台约定' },
  { id: 'pm1', label: '[-1,1]  p/127.5 - 1' },
  { id: '01', label: '[0,1]  p/255' },
  { id: '255', label: '[0,255]  p' },
];

/** 后处理模式 */
export const POSTPROC_OPTIONS = [
  { id: 'auto', label: '自动（按输出值域推断）' },
  { id: '255', label: '[0,255] 直出' },
  { id: 'pm1', label: '[-1,1] → (y+1)*127.5' },
  { id: '01', label: '[0,1] → y*255' },
];

/* ------------------------------------------------------------------ */
/* 1. 缩放几何                                                          */
/* ------------------------------------------------------------------ */
/**
 * 计算"源图 -> 目标画布"的绘制矩形。
 * mode='stretch'   ：直接拉伸，填满目标，比例可变
 * mode='letterbox' ：等比缩放 + 居中（不足处留黑），与平台预处理一致
 */
export function resolveRect(srcW, srcH, dstW, dstH, mode = 'letterbox') {
  if (mode !== 'letterbox') {
    return { sx: 0, sy: 0, sw: srcW, sh: srcH, dx: 0, dy: 0, dw: dstW, dh: dstH, barX: 0, barY: 0 };
  }
  const scale = Math.min(dstW / srcW, dstH / srcH);
  const dw = Math.max(1, Math.round(srcW * scale));
  const dh = Math.max(1, Math.round(srcH * scale));
  const dx = Math.floor((dstW - dw) / 2);
  const dy = Math.floor((dstH - dh) / 2);
  return { sx: 0, sy: 0, sw: srcW, sh: srcH, dx, dy, dw, dh, barX: dx, barY: dy };
}

/** letterbox 模式下，把输出图里对应的内容区裁回来（去掉黑边） */
export function contentRect(rect, dstW, dstH) {
  return {
    x: rect.dx, y: rect.dy, w: rect.dw, h: rect.dh,
  };
}

/* ------------------------------------------------------------------ */
/* 2. 预处理：RGBA -> 张量                                              */
/* ------------------------------------------------------------------ */
/**
 * @param {{data:Uint8ClampedArray|Uint8Array, width:number, height:number}} img 已缩放好的图
 * @param {{layout:'NCHW'|'NHWC', preproc:'imagenet'|'pm1'|'01'|'255'}} cfg
 * @returns {{data:Float32Array, dims:number[]}}
 */
export function preprocessRGBA(img, cfg) {
  const { data, width: W, height: H } = img;
  const { layout, preproc } = cfg;
  if (layout !== 'NCHW' && layout !== 'NHWC') throw new Error(`未知布局 ${layout}`);
  const out = new Float32Array(3 * W * H);
  const plane = W * H;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      let vr, vg, vb;
      if (preproc === 'imagenet') {
        vr = (r / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        vg = (g / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        vb = (b / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
      } else if (preproc === 'pm1') {
        vr = r / 127.5 - 1; vg = g / 127.5 - 1; vb = b / 127.5 - 1;
      } else if (preproc === '01') {
        vr = r / 255; vg = g / 255; vb = b / 255;
      } else if (preproc === '255') {
        vr = r; vg = g; vb = b;
      } else {
        throw new Error(`未知预处理 ${preproc}`);
      }
      if (layout === 'NCHW') {
        out[0 * plane + y * W + x] = vr;
        out[1 * plane + y * W + x] = vg;
        out[2 * plane + y * W + x] = vb;
      } else {
        const j = (y * W + x) * 3;
        out[j] = vr; out[j + 1] = vg; out[j + 2] = vb;
      }
    }
  }
  const dims = layout === 'NCHW' ? [1, 3, H, W] : [1, H, W, 3];
  return { data: out, dims };
}

/* ------------------------------------------------------------------ */
/* 3. 后处理：张量 -> RGBA                                              */
/* ------------------------------------------------------------------ */
export function tensorStats(arr) {
  let min = Infinity, max = -Infinity, sum = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    const v = arr[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { min, max, mean: n ? sum / n : 0, count: n };
}

/** 由输出值域推断后处理方式（只在用户选择 auto 时用） */
export function guessPostproc(stats) {
  if (stats.min >= -1.3 && stats.max <= 1.3) return 'pm1';
  if (stats.min >= -0.1 && stats.max <= 1.3) return '01';
  return '255';
}

/**
 * @param {Float32Array} out 模型输出
 * @param {number[]} dims 输出维度（自动判 NCHW/NHWC）
 * @param {{postproc:'255'|'pm1'|'01'}} cfg
 * @returns {{data:Uint8ClampedArray, width:number, height:number}}
 */
export function toRGBA(out, dims, cfg) {
  const layout = dims[1] === 3 ? 'NCHW' : (dims[3] === 3 ? 'NHWC' : null);
  if (!layout) throw new Error(`无法从输出维度 ${JSON.stringify(dims)} 判断布局`);
  const H = layout === 'NCHW' ? dims[2] : dims[1];
  const W = layout === 'NCHW' ? dims[3] : dims[2];
  const plane = H * W;
  const px = new Uint8ClampedArray(plane * 4);
  const mode = cfg.postproc;

  const map = (v) => {
    let s;
    if (mode === '255') s = v;
    else if (mode === 'pm1') s = (v + 1) * 127.5;
    else if (mode === '01') s = v * 255;
    else s = v;
    return s;
  };

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let r, g, b;
      if (layout === 'NCHW') {
        r = out[0 * plane + y * W + x];
        g = out[1 * plane + y * W + x];
        b = out[2 * plane + y * W + x];
      } else {
        const j = (y * W + x) * 3;
        r = out[j]; g = out[j + 1]; b = out[j + 2];
      }
      const o = (y * W + x) * 4;
      px[o] = map(r); px[o + 1] = map(g); px[o + 2] = map(b); px[o + 3] = 255;
    }
  }
  return { data: px, width: W, height: H };
}

/* ------------------------------------------------------------------ */
/* 4. 模型探测辅助                                                      */
/* ------------------------------------------------------------------ */
/** 从 ORT 的报错文本里抠出"期望的输入形状"（static 模型会带这个信息） */
export function parseExpectedShape(message) {
  if (!message) return null;
  const msg = String(message);
  // 匹配 4 个整数的形状，例如 [1,3,512,512] 或 (1, 3, 512, 512) 或 1,3,512,512
  const re = /\[?\s*(\d+)\s*[,x\s]\s*(\d+)\s*[,x\s]\s*(\d+)\s*[,x\s]\s*(\d+)\s*\]?/g;
  const cands = [];
  let m;
  while ((m = re.exec(msg)) !== null) {
    const d = m.slice(1, 5).map(Number);
    if (d[0] === 1 && Math.min(...d) > 0) cands.push(d);
    if (d[0] === 1 && d.includes(32)) cands.push(d);
  }
  // 优先取"最后一组"（ORT 通常把 expected 放在 got 之后），并且要含 3 或 4 的小通道
  for (let i = cands.length - 1; i >= 0; i--) {
    const d = cands[i];
    if (d[1] === 3 || d[3] === 3) return d;
  }
  return cands.length ? cands[cands.length - 1] : null;
}

/** 探测候选：先 NCHW 小图，再 NHWC 小图 */
export function probeCandidates() {
  return [
    { layout: 'NCHW', dims: [1, 3, 32, 32], fill: () => new Float32Array(3 * 32 * 32) },
    { layout: 'NHWC', dims: [1, 32, 32, 3], fill: () => new Float32Array(32 * 32 * 3) },
  ];
}

/** 由（可能已知的）静态输入形状推出布局与尺寸 */
export function configFromShape(shape) {
  if (!shape || shape.length !== 4) return null;
  const layout = shape[1] === 3 ? 'NCHW' : (shape[3] === 3 ? 'NHWC' : null);
  if (!layout) return null;
  const H = layout === 'NCHW' ? shape[2] : shape[1];
  const W = layout === 'NCHW' ? shape[3] : shape[2];
  return { layout, H, W };
}

/** 自动配置：布局 + 预处理默认值（后处理由实际输出统计决定） */
export function autoConfig({ layout, isStatic }) {
  if (layout === 'NHWC') {
    return { preproc: 'pm1', reason: 'NHWC + 动态尺寸 → 原始导出版约定 [-1,1]' };
  }
  return {
    preproc: 'imagenet',
    reason: isStatic
      ? 'NCHW + 固定尺寸 → 平台部署版约定 (p/255-μ)/σ'
      : 'NCHW → 默认按平台 ImageNet 标准化（偏色时改选 [-1,1]）',
  };
}
