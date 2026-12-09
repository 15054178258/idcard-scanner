// ============================================================================
// 身份证 → A4 复印件 核心算法 (OpenCV.js 版, 运行于 WebView / 浏览器)
// 移植自 Python 版: extract_v2.py + refine_corners.py (已逐图验证)
// 依赖全局 cv (opencv.js 加载完成后可用)
// ============================================================================
(function (global) {
  'use strict';

  const DPI = 300;
  const MM = DPI / 25.4;
  const CARD_W = Math.round(85.6 * MM);   // 1011 px
  const CARD_H = Math.round(54.0 * MM);   // 638 px
  const CORNER_R = Math.round(3.18 * MM); // 身份证圆角半径

  // ---------- 工具 ----------
  function l2(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }

  // 纯 JS 四点包围盒 —— 替代 cv.boundingRect(cv.matFromArray(...))
  // 目的:避免为每个候选轮廓分配 Mat(低端机上 wasm 堆只增不减,会 OOM)
  function bboxJS(pts) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of pts) {
      if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
    }
    return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
  }

  // 纯 JS 多边形面积(鞋带公式)—— 替代 cv.convexHull + cv.contourArea
  // approxPolyDP 输出的已是凸四边形,凸包面积 == 多边形面积,无需 OpenCV
  function polyAreaJS(pts) {
    let a = 0;
    for (let i = 0; i < pts.length; i++) {
      const j = (i + 1) % pts.length;
      a += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
    }
    return Math.abs(a) / 2;
  }

  function orderCorners(pts) {
    // pts: [[x,y]*4] -> [tl, tr, br, bl]
    const s = pts.map(p => p[0] + p[1]);
    const d = pts.map(p => p[0] - p[1]);
    let tl = 0, br = 0, tr = 0, bl = 0;
    for (let i = 0; i < 4; i++) {
      if (s[i] < s[tl]) tl = i;
      if (s[i] > s[br]) br = i;
      if (d[i] > d[tr]) tr = i;   // tr = max(x-y)
      if (d[i] < d[bl]) bl = i;   // bl = min(x-y)
    }
    return [pts[tl], pts[tr], pts[br], pts[bl]];
  }

  function fitLine(pts2) {
    // pts2: [[x,y]...] -> {o:[x0,y0], v:[vx,vy] 单位向量}
    const n = pts2.length;
    const arr = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) { arr[2 * i] = pts2[i][0]; arr[2 * i + 1] = pts2[i][1]; }
    const m = cv.matFromArray(n, 1, cv.CV_32FC2, arr);
    const line = new cv.Mat();
    cv.fitLine(m, line, cv.DIST_L2, 0, 1e-6, 1e-6);
    m.delete();
    const d = line.data32F; // [vx,vy,x0,y0]
    const vx = d[0], vy = d[1], x0 = d[2], y0 = d[3];
    const norm = Math.hypot(vx, vy) || 1;
    line.delete();
    return { o: [x0, y0], v: [vx / norm, vy / norm] };
  }

  function intersect(l1, l2) {
    const [p1, d1] = [l1.o, l1.v];
    const [p2, d2] = [l2.o, l2.v];
    // 两线 p1+t·d1 与 p2+u·d2 求交,正确公式 t = cross(p2-p1, d2) / cross(d1, d2)
    const det = d1[0] * d2[1] - d1[1] * d2[0];   // cross(d1, d2)
    if (Math.abs(det) < 1e-9) return null;
    const b = [p2[0] - p1[0], p2[1] - p1[1]];
    const t = (b[0] * d2[1] - b[1] * d2[0]) / det; // cross(b, d2) / det
    return [p1[0] + t * d1[0], p1[1] + t * d1[1]];
  }

  function sampleU8(data, w, h, xs, ys) {
    const out = new Float32Array(xs.length);
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i], y = ys[i];
      const x0 = Math.floor(x), y0 = Math.floor(y);
      const x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
      const fx = x - x0, fy = y - y0;
      const v00 = data[y0 * w + x0], v01 = data[y0 * w + x1], v10 = data[y1 * w + x0], v11 = data[y1 * w + x1];
      out[i] = v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) + v10 * (1 - fx) * fy + v11 * fx * fy;
    }
    return out;
  }

  // ---------- 自动检测 ----------
  function autoDetect(srcCanvas) {
    const r = selectBest(srcCanvas);
    return r ? r.quad : null;
  }

  // ---------- 卡片四边形检测(v1.3.31 重写选择策略) ----------
  // 返回 { quad: [tl,tr,br,bl](原图像素), confident: boolean }
  // confident=false 表示"没把握", 调用方应引导用户手动微调, 不要直接用来合成。
  function selectBest(srcCanvas) {
    const mat = cv.imread(srcCanvas);
    const gray = new cv.Mat();
    cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
    const small = new cv.Mat();
    const scale = mat.cols > 1000 ? 1000 / mat.cols : 1;
    if (scale < 1) cv.resize(gray, small, new cv.Size(Math.round(gray.cols * scale), Math.round(gray.rows * scale)), 0, 0, cv.INTER_AREA);
    else gray.copyTo(small);
    const smallW = small.cols, smallH = small.rows;
    const areaImg = smallW * smallH;

    // 画面纹理密度: 若"没有岛状候选、只能整图兜底"时, 用纹理密度判断
    // 是真·卡片占满画面(纹理低 → 可信任), 还是根本没找到卡片(花布/复杂背景纹理高 → 不可信)。
    const edgeF = new cv.Mat();
    cv.Canny(small, edgeF, 40, 120);
    const edgeFrac = cv.countNonZero(edgeF) / Math.max(1, areaImg);
    edgeF.delete();

    const cands = [];
    const edge = new cv.Mat();
    // kernel / hierarchy 复用(循环外创建一次),避免每次循环泄漏匿名 Mat
    const kernel = new cv.Mat();
    const hierarchy = new cv.Mat();
    for (const [lo, hi] of [[40, 120], [60, 180], [30, 90]]) {
      cv.Canny(small, edge, lo, hi);
      cv.dilate(edge, edge, kernel, new cv.Point(-1, -1), 2);
      const cnts = new cv.MatVector();
      cv.findContours(edge, cnts, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
      for (let i = 0; i < cnts.size(); i++) cands.push(cnts.get(i).clone());
      cnts.delete();
    }
    kernel.delete(); hierarchy.delete(); edge.delete();
    // 亮度掩码(卡片偏亮)
    const bin = new cv.Mat();
    cv.threshold(small, bin, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
    const k15 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(15, 15));
    cv.morphologyEx(bin, bin, cv.MORPH_CLOSE, k15);
    k15.delete();
    const k7 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(7, 7));
    cv.morphologyEx(bin, bin, cv.MORPH_OPEN, k7);
    k7.delete();
    const cnts2 = new cv.MatVector();
    const hier2 = new cv.Mat();
    cv.findContours(bin, cnts2, hier2, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    for (let i = 0; i < cnts2.size(); i++) cands.push(cnts2.get(i).clone());
    cnts2.delete(); hier2.delete(); bin.delete(); small.delete();   // small 已缓存尺寸, 可提前释放降内存峰值

    const minDim = Math.min(smallW, smallH);
    const marginMin = Math.max(10, 0.05 * minDim);
    const list = [];
    for (const c of cands) {
      const area = cv.contourArea(c);
      if (area < areaImg * 0.02) continue;
      let peri = cv.arcLength(c, true);
      let approx = new cv.Mat();
      cv.approxPolyDP(c, approx, 0.02 * peri, true);
      if (approx.rows !== 4) { cv.approxPolyDP(c, approx, 0.03 * peri, true); }
      if (approx.rows !== 4) { approx.delete(); continue; }
      const quad = [];
      for (let i = 0; i < 4; i++) quad.push([approx.data32S[i * 2], approx.data32S[i * 2 + 1]]);
      approx.delete();
      // 退化四边形防护(短边/塌缩多边形大多是噪声,不是卡片):
      // 检查任意两角点间距(含对角), 重复/塌缩点直接淘汰
      let minPair = Infinity;
      for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) {
        const d = l2(quad[a], quad[b]); if (d < minPair) minPair = d;
      }
      if (minPair < Math.max(6, 0.05 * minDim)) continue;
      // 纯 JS 替代 cv.boundingRect(matFromArray(...)) —— 零 Mat 分配
      const r = bboxJS(quad);
      const ar = Math.max(r.width, r.height) / Math.max(1, Math.min(r.width, r.height));
      if (!(ar > 1.05 && ar < 2.4)) continue;
      // 纯 JS 替代 cv.convexHull(matFromArray(...)) + contourArea —— 零 Mat 分配
      const hullArea = polyAreaJS(quad);
      const fill = area / Math.max(1, hullArea);
      if (fill < 0.80) continue;
      // 四边形四边距图片边缘的最小留白: 区分"真正的卡片"(有明显留白)与"把整张照片当卡片"(留白≈0)
      const margin = Math.min(r.x, r.y, smallW - 1 - (r.x + r.width), smallH - 1 - (r.y + r.height));
      list.push({ quad, area, ar, fill, margin, areaPct: area / areaImg });
    }

    // 选择策略(v1.3.31):
    //   1) 优先候选里"与图片边缘有明显留白"的四边形(避免整张照片当卡片);
    //   2) 若没有(卡片几乎占满画面), 退回所有候选里面积最大的;
    //   3) 用"卡片宽高比亲和度(≈1.585)"加权: 面积接近时更偏好卡片比例的形状。
    let chosen = null;
    let useInset = false;
    if (list.length) {
      const inset = list.filter(q => q.margin >= marginMin && q.area <= areaImg * 0.92);
      const pool = inset.length ? inset : list;
      useInset = inset.length > 0;
      const CARD_AR = 85.6 / 54;
      let bestScore = -1;
      for (const q of pool) {
        const logRatio = Math.abs(Math.log(q.ar / CARD_AR));
        const arAff = Math.exp(-0.5 * Math.pow(logRatio / Math.log(1.25), 2));
        const score = q.area * q.fill * (0.30 + 0.70 * arAff);
        if (score > bestScore) { bestScore = score; chosen = q; }
      }
    }
    mat.delete(); gray.delete();
    cands.forEach(c => c.delete());
    if (!chosen) return null;

    // 置信度: 见上面的注释。小到可疑(占画面<5.5%)或整图兜底但画面纹理很高 → 需要用户微调。
    let confident = true;
    if (useInset) {
      confident = chosen.areaPct >= 0.055;
    } else {
      confident = edgeFrac <= 0.05;
    }
    return { quad: orderCorners(chosen.quad.map(p => [p[0] / scale, p[1] / scale])), confident };
  }

  // ---------- 亚像素精化(梯度剖面法) ----------
  function refineCorners(srcCanvas, quadIn) {
    const mat = cv.imread(srcCanvas);
    const rgba = new cv.Mat();
    cv.cvtColor(mat, rgba, cv.COLOR_RGBA2GRAY);
    mat.delete();   // 尽早释放原图(最大内存块),后续只需灰度
    const gray = new cv.Mat();
    cv.GaussianBlur(rgba, gray, new cv.Size(5, 5), 0);
    rgba.delete();  // 尽早释放中间结果
    cv.GaussianBlur(gray, gray, new cv.Size(0, 0), 1.5);
    const gx = new cv.Mat(), gy = new cv.Mat();
    cv.Sobel(gray, gx, cv.CV_32F, 1, 0, 3);
    cv.Sobel(gray, gy, cv.CV_32F, 0, 1, 3);
    const W = gray.cols, H = gray.rows;
    const gxData = gx.data32F, gyData = gy.data32F;
    const quad = quadIn.map(p => p.slice());
    const center = [0, 0];
    quad.forEach(p => { center[0] += p[0]; center[1] += p[1]; });
    center[0] /= 4; center[1] /= 4;
    const sides = [];
    for (let i = 0; i < 4; i++) sides.push(l2(quad[i], quad[(i + 1) % 4]));
    const shortSide = Math.min(...sides);
    const S = Math.max(8, 0.045 * shortSide);
    const maxShift = 0.04 * shortSide;

    const lines = [];
    for (let i = 0; i < 4; i++) {
      const a = quad[i], b = quad[(i + 1) % 4];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const L = Math.hypot(dx, dy);
      const tx = dx / L, ty = dy / L;
      let nx = -ty, ny = tx;
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      if (nx * (mid[0] - center[0]) + ny * (mid[1] - center[1]) < 0) { nx = -nx; ny = -ny; }
      const N = 80;
      const base = [], offs = [];
      for (let s = 0; s < N; s++) {
        const t = 0.08 + (0.92 - 0.08) * s / (N - 1);
        const bx = a[0] + t * dx, by = a[1] + t * dy;
        for (let o = -S; o <= S; o += 1) { base.push([bx, by]); offs.push(o); }
      }
      const xs = base.map(p => p[0]), ys = base.map(p => p[1]);
      const gxv = sampleU8(gxData, W, H, xs, ys);
      const gyv = sampleU8(gyData, W, H, xs, ys);
      const M = offs.length;
      const D = new Float32Array(N * M);
      for (let s = 0; s < N; s++)
        for (let k = 0; k < M; k++)
          D[s * M + k] = gxv[s * M + k] * nx + gyv[s * M + k] * ny;
      // 高斯先验(偏向粗边缘的峰)
      const prior = offs.map(o => Math.exp(-((o / (0.30 * S)) ** 2)));
      let argmin = new Int32Array(N);
      let peak = new Float32Array(N);
      for (let s = 0; s < N; s++) {
        let bi = 0, bv = Infinity;
        for (let k = 0; k < offs.length; k++) { const sc = D[s * offs.length + k] * prior[k]; if (sc < bv) { bv = sc; bi = k; } }
        argmin[s] = bi; peak[s] = D[s * offs.length + bi];
      }
      const offSel = argmin.map((k, s) => offs[k]);
      // 弱边缘剔除: 保留最强 50%
      const pk = Array.from(peak).slice().sort((a, b) => a - b);
      const thr = pk[Math.floor(N * 0.5)];
      const keep = peak.map((p, s) => Math.abs(offSel[s]) <= 0.85 * S && p <= thr);
      if (keep.filter(Boolean).length < 0.35 * N) { lines.push(fitLine([a, b])); continue; }
      // 抛物线插值亚像素
      const epts = [];
      for (let s = 0; s < N; s++) {
        if (!keep[s]) continue;
        const k = argmin[s];
        const kk = Math.max(1, Math.min(offs.length - 2, k));
        const y1 = D[s * offs.length + kk - 1], y2 = peak[s], y3 = D[s * offs.length + kk + 1];
        const den = y1 - 2 * y2 + y3;
        const sub = Math.abs(den) > 1e-9 ? 0.5 * (y1 - y3) / den : 0;
        const off = offs[k] + sub;
        epts.push([base[s][0] + off * nx, base[s][1] + off * ny]);
      }
      const cand = fitLine(epts);
      // 单边修正幅度限制
      const shift = (Math.abs((a[0] - cand.o[0]) * (-cand.v[1]) + (a[1] - cand.o[1]) * cand.v[0]) +
                     Math.abs((b[0] - cand.o[0]) * (-cand.v[1]) + (b[1] - cand.o[1]) * cand.v[0])) / 2;
      lines.push(shift > maxShift ? fitLine([a, b]) : cand);
    }
    const newPts = [];
    for (let i = 0; i < 4; i++) {
      const p = intersect(lines[i], lines[(i + 1) % 4]);
      newPts.push(p || quad[(i + 1) % 4]);
    }
    // 还原为 [tl,tr,br,bl]
    const out = [newPts[3], newPts[0], newPts[1], newPts[2]];
    // 注意: mat 已在 167 行、rgba 已在 170 行提前释放(降内存峰值),此处**不可再次 delete**,
    // 否则会抛 "Mat instance already deleted",导致 process() 100% 失败(v1.3.12 回归引入)
    gray.delete(); gx.delete(); gy.delete();
    // 兜底: 偏离过大不采纳
    let maxDelta = 0;
    for (let i = 0; i < 4; i++) maxDelta = Math.max(maxDelta, l2(out[i], quad[i]));
    if (maxDelta > 0.06 * Math.max(...sides)) return { quad: quad, delta: 0 };
    return { quad: out, delta: maxDelta };
  }

  // ---------- 透视变换 + 方向 ----------
  function perspectiveCut(srcCanvas, quad) {
    const q = orderCorners(quad).map(p => [p[0], p[1]]);
    const bwTop = l2(q[1], q[0]), bwBot = l2(q[2], q[3]);
    const bhL = l2(q[3], q[0]), bhR = l2(q[2], q[1]);
    const horizontal = (bwTop + bwBot) >= (bhL + bhR);
    const srcMat = cv.imread(srcCanvas);
    const bgr = new cv.Mat();
    cv.cvtColor(srcMat, bgr, cv.COLOR_RGBA2BGR);
    srcMat.delete();   // 尽早释放原图(最大的一块内存),后续只需 bgr
    const srcPts = cv.matFromArray(4, 1, cv.CV_32FC2, new Float32Array([].concat(...q)));
    let card, rot;
    if (horizontal) {
      const dst = cv.matFromArray(4, 1, cv.CV_32FC2, new Float32Array([0, 0, CARD_W - 1, 0, CARD_W - 1, CARD_H - 1, 0, CARD_H - 1]));
      const M = cv.getPerspectiveTransform(srcPts, dst);
      card = new cv.Mat();
      cv.warpPerspective(bgr, card, M, new cv.Size(CARD_W, CARD_H), cv.INTER_CUBIC, cv.BORDER_REPLICATE);
      dst.delete(); M.delete();
      rot = 0;
    } else {
      const dst = cv.matFromArray(4, 1, cv.CV_32FC2, new Float32Array([0, 0, CARD_H - 1, 0, CARD_H - 1, CARD_W - 1, 0, CARD_W - 1]));
      const M = cv.getPerspectiveTransform(srcPts, dst);
      const tmp = new cv.Mat();
      cv.warpPerspective(bgr, tmp, M, new cv.Size(CARD_H, CARD_W), cv.INTER_CUBIC, cv.BORDER_REPLICATE);
      card = new cv.Mat();
      cv.rotate(tmp, card, cv.ROTATE_90_COUNTERCLOCKWISE);
      tmp.delete(); dst.delete(); M.delete();
      rot = 90;
    }
    bgr.delete(); srcPts.delete();
    return { card, rot };
  }

  // ---------- 圆角外填白 ----------
  function roundCorners(card) {
    const data = card.data; // Uint8ClampedArray BGR
    const w = card.cols, h = card.rows, r = CORNER_R;
    const mask = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) mask[y * w + x] = 1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (x < r && y < r) { if ((r - x) ** 2 + (r - y) ** 2 > r * r) mask[y * w + x] = 0; }
      else if (x >= w - r && y < r) { if ((x - (w - r)) ** 2 + (r - y) ** 2 > r * r) mask[y * w + x] = 0; }
      else if (x < r && y >= h - r) { if ((r - x) ** 2 + (y - (h - r)) ** 2 > r * r) mask[y * w + x] = 0; }
      else if (x >= w - r && y >= h - r) { if ((x - (w - r)) ** 2 + (y - (h - r)) ** 2 > r * r) mask[y * w + x] = 0; }
    }
    for (let i = 0; i < w * h; i++) {
      if (!mask[i]) { const o = i * 3; data[o] = 255; data[o + 1] = 255; data[o + 2] = 255; }
    }
  }

  // ---------- 增强: 轻度去噪 + 亮度域(Lab-L)USM锐化 ----------
  // v1.3.32: 改为"只在 Lab 的 L(明度)通道上锐化"。旧版在 BGR 三通道上同时 USM,
  // 红/蓝色块的噪点会被放大(反面国徽发干、防伪纹路发脏、出现彩色描边), 观感像"锐化
  // 没到位"。只锐化明度通道可让文字/轮廓变清晰, 同时颜色保持干净不脏。
  // 注: 本 opencv.js 运行时已确认含 COLOR_BGR2Lab/COLOR_Lab2BGR(cvtColor) 与 split/merge;
  // 仍保留 try/fallback: 万一个别设备缺 LAB, 自动退回旧版 BGR-USM, 不影响出图。
  function enhance(card, sharp) {
    const den = new cv.Mat();
    cv.GaussianBlur(card, den, new cv.Size(3, 3), 0.8);
    const hasLab = (typeof cv.COLOR_BGR2Lab !== 'undefined') && (typeof cv.COLOR_Lab2BGR !== 'undefined') && (typeof cv.MatVector !== 'undefined');
    if (hasLab) {
      try {
        return enhanceLabL(den, sharp);
      } catch (e) {
        // 个别设备 LAB 转换不可用 → 退回下方 BGR USM
      }
    }
    const blur = new cv.Mat();
    cv.GaussianBlur(den, blur, new cv.Size(0, 0), 1.1);
    const out = new cv.Mat();
    cv.addWeighted(den, 1.0 + sharp, blur, -sharp, 0, out);
    den.delete(); blur.delete();
    return out;
  }

  function enhanceLabL(den, sharp) {
    const lab = new cv.Mat();
    cv.cvtColor(den, lab, cv.COLOR_BGR2Lab);
    const planes = new cv.MatVector();
    cv.split(lab, planes);
    const L = planes.get(0);
    const blur = new cv.Mat();
    cv.GaussianBlur(L, blur, new cv.Size(0, 0), 1.1);
    const L2 = new cv.Mat();
    cv.addWeighted(L, 1.0 + sharp, blur, -sharp, 0, L2);
    planes.set(0, L2);
    const lab2 = new cv.Mat();
    cv.merge(planes, lab2);
    const out = new cv.Mat();
    cv.cvtColor(lab2, out, cv.COLOR_Lab2BGR);
    const a = planes.get(1);
    const b = planes.get(2);
    den.delete(); lab.delete(); planes.delete();
    L.delete(); a.delete(); b.delete();
    blur.delete(); L2.delete(); lab2.delete();
    return out;
  }

  function matToCanvas(mat) {
    const c = document.createElement('canvas');
    c.width = mat.cols; c.height = mat.rows;
    // mat 为 BGR 三通道; imshow 对 CV_8UC3 按 RGB 转换会把红蓝对调, 需先显式转 RGBA
    const rgba = new cv.Mat();
    cv.cvtColor(mat, rgba, cv.COLOR_BGR2RGBA);
    cv.imshow(c, rgba);
    rgba.delete();
    return c;
  }

  // ---------- 对外主流程 ----------
  // srcCanvas: 已绘入原图的 canvas; quadOverride: 可选手动角点 [[tl,tr,br,bl]]
  function process(srcCanvas, quadOverride, sharp) {
    sharp = sharp == null ? 1.5 : sharp;
    let autoFailed = false;
    let quad = quadOverride;
    if (!quad) {
      // v1.3.31: selectBest 区分"可靠识别"(confident)与"没把握"(confident=false)。
      // 没把握时仍返回一个最好猜测/整图兜底供预览, 但 autoFailed=true, App 侧会引导用户微调。
      const sel = selectBest(srcCanvas);
      if (sel) {
        quad = sel.quad;
        autoFailed = !sel.confident;
      } else {
        autoFailed = true;
        quad = [[0, 0], [srcCanvas.width - 1, 0], [srcCanvas.width - 1, srcCanvas.height - 1], [0, srcCanvas.height - 1]];
      }
    }
    const ref = refineCorners(srcCanvas, quad);
    quad = ref.quad;
    const { card, rot } = perspectiveCut(srcCanvas, quad);
    const enh = enhance(card, sharp);
    roundCorners(enh);
    const cardCanvas = matToCanvas(enh);
    card.delete(); enh.delete();
    return { cardCanvas, quad, rot, delta: ref.delta, autoFailed };
  }

  // ---------- A4 合成 ----------
  function buildA4(frontCanvas, backCanvas, gapMM) {
    gapMM = gapMM == null ? 12 : gapMM;
    const W = Math.round(210 * MM), H = Math.round(297 * MM);
    const cw = CARD_W, ch = CARD_H, gap = Math.round(gapMM * MM);
    const page = document.createElement('canvas');
    page.width = W; page.height = H;
    const ctx = page.getContext('2d');
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    const x = Math.round((W - cw) / 2);
    const groupH = ch * 2 + gap;
    const y0 = Math.round((H - groupH) / 2);
    ctx.drawImage(frontCanvas, x, y0, cw, ch);
    ctx.drawImage(backCanvas, x, y0 + ch + gap, cw, ch);
    return page;
  }

  function makePdf(a4Canvas) {
    // jsPDF: A4 毫米, 整页贴图
    const pdf = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
    pdf.addImage(a4Canvas.toDataURL('image/jpeg', 0.95), 'JPEG', 0, 0, 210, 297);
    return pdf.output('datauristring'); // data:application/pdf;base64,...
  }

  // ---------- 多页 A4 与多页 PDF(批量) ----------
  // pairCanvases: [[frontCanvas, backCanvas], ...] -> [pageCanvas, ...] 每一对一组页面
  function buildA4Multi(pairCanvases, gapMM) {
    return pairCanvases.map(([f, b]) => buildA4(f, b, gapMM));
  }

  // a4Canvases: [pageCanvas, ...] -> 多页 PDF dataurl
  function makePdfPages(a4Canvases) {
    const pdf = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
    a4Canvases.forEach((c, i) => {
      if (i > 0) pdf.addPage();
      pdf.addImage(c.toDataURL('image/jpeg', 0.95), 'JPEG', 0, 0, 210, 297);
    });
    return pdf.output('datauristring');
  }

  global.IdCardProcessor = { process, buildA4, makePdf, buildA4Multi, makePdfPages, autoDetect, selectBest };
})(typeof window !== 'undefined' ? window : this);
