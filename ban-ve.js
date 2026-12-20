/* Ghép bản vẽ khổ lớn từ ảnh chụp có hướng dẫn (bước A, bản thử 20/12/2026).
   Luồng: ảnh tổng thể -> tìm khung in (timKhung) -> tỷ lệ thật theo mô hình máy ảnh (tyLeThat) -> chia ô (chiaO)
   -> mỗi ảnh gần: dò ORB, khớp với ảnh tổng thể, phép chiếu ảnh -> ảnh tổng thể (datAnh), kiểm phủ ô, độ nét, độ phân giải (kiemO)
   -> ghép (ghep): khớp thêm các cặp ảnh gần chồng nhau, chỉnh toàn cục (Gauss-Newton, mỗi ảnh 8 tham số, neo vào ảnh tổng thể),
      mỗi điểm lấy ảnh có (khoảng cách tới mép ảnh, chặn 1/4 cạnh ngắn) x căn(độ nét) lớn nhất, cân sáng theo ảnh tổng thể,
      chỗ không ảnh gần nào phủ lấp bằng ảnh tổng thể, làm phẳng nền, cân trắng.
   Chưa có (bản Python bv/ghep_noi.py có): nắn cục bộ theo lưới, cắt đồ thị đường nối, giữ trọn cụm chữ, khoanh vùng nghi lệch.
   Toạ độ: mọi phép chiếu tính theo điểm ảnh gốc (độ phân giải đầy đủ) của từng ảnh. Dùng được trong trình duyệt và Node. */
(function (goc) {
'use strict';

/* ---------- đại số nhỏ ---------- */
const nhan3 = (A, B) => { const C = new Array(9).fill(0); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { let s = 0; for (let k = 0; k < 3; k++) s += A[i * 3 + k] * B[k * 3 + j]; C[i * 3 + j] = s; } return C; };
const nghich3 = (m) => {
  const [a, b, c, d, e, f, g, h, i] = m; const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, D = -(b * i - c * h), E = a * i - c * g, F = -(a * h - b * g), G = b * f - c * e, H = -(a * f - c * d), I = a * e - b * d;
  const det = a * A + b * B + c * C; return [A / det, D / det, G / det, B / det, E / det, H / det, C / det, F / det, I / det];
};
const chuan = (H) => H.map(v => v / H[8]);
const chieu = (H, x, y) => { const d = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / d, (H[3] * x + H[4] * y + H[5]) / d]; };
const coGian = (s) => [s, 0, 0, 0, s, 0, 0, 0, 1];
const dichChuyen = (x, y) => [1, 0, x, 0, 1, y, 0, 0, 1];
function giai(A, b, n) {   // Gauss khử, chọn trụ
  const M = A.map((r, i) => r.concat([b[i]]));
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]]; const v = M[c][c]; if (Math.abs(v) < 1e-15) continue;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / v; if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => Math.abs(r[i]) < 1e-15 ? 0 : r[n] / r[i]);
}
function ptPerspective(cv, H) { return cv.matFromArray(3, 3, cv.CV_64F, H); }

/* ---------- 1. khung in trên ảnh tổng thể ---------- */
// rgba: ảnh tổng thể (Mat RGBA, mọi cỡ). Trả { quad: [[x,y]x4] TL,TR,BR,BL theo toạ độ ảnh đưa vào, phu } hoặc null.
function timKhung(cv, rgba, dai = 2400) {
  const s = Math.min(1, dai / Math.max(rgba.cols, rgba.rows)); const a = new cv.Mat(); cv.resize(rgba, a, new cv.Size(Math.round(rgba.cols * s), Math.round(rgba.rows * s)), 0, 0, cv.INTER_AREA);
  const W = a.cols, H = a.rows; const g = new cv.Mat(); cv.cvtColor(a, g, cv.COLOR_RGBA2GRAY);
  const nen = new cv.Mat(); cv.dilate(g, nen, cv.Mat.ones(9, 9, cv.CV_8U)); cv.blur(nen, nen, new cv.Size(9, 9));
  const rgb = new cv.Mat(); cv.cvtColor(a, rgb, cv.COLOR_RGBA2RGB); const hsv = new cv.Mat(); cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
  const den = new cv.Mat(H, W, cv.CV_8U); const gd = g.data, nd = nen.data, hd = hsv.data, dd = den.data;
  for (let i = 0; i < W * H; i++) dd[i] = (nd[i] - gd[i] > 30 && hd[i * 3 + 1] < 100) ? 255 : 0;
  cv.dilate(den, den, cv.Mat.ones(3, 3, cv.CV_8U));
  const lab = new cv.Mat(), st = new cv.Mat(), tam = new cv.Mat(); const n = cv.connectedComponentsWithStats(den, lab, st, tam, 8, cv.CV_32S);
  let k = -1, best = 0; for (let i = 1; i < n; i++) { const ar = st.intAt(i, 2) * st.intAt(i, 3); if (ar > best) { best = ar; k = i; } }
  const xoa = () => [a, g, nen, rgb, hsv, den, lab, st, tam].forEach(m => m.delete());
  if (k < 0 || best < 0.15 * W * H) { xoa(); return null; }
  const m = new cv.Mat(H, W, cv.CV_8U); const ld = lab.data32S, md = m.data; for (let i = 0; i < W * H; i++) md[i] = ld[i] === k ? 255 : 0;
  const cs = new cv.MatVector(), hi = new cv.Mat(); cv.findContours(m, cs, hi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
  let c = null, ca = -1; for (let i = 0; i < cs.size(); i++) { const t = cs.get(i), ar = cv.contourArea(t); if (ar > ca) { if (c) c.delete(); c = t; ca = ar; } else t.delete(); }
  const hull = new cv.Mat(); cv.convexHull(c, hull, false, true); let quad = null; const apx = new cv.Mat(); const chu = cv.arcLength(hull, true);
  for (let e = 0.005; e <= 0.1; e += 0.0016) { cv.approxPolyDP(hull, apx, e * chu, true); if (apx.rows === 4) { quad = []; for (let i = 0; i < 4; i++) quad.push([apx.data32S[2 * i], apx.data32S[2 * i + 1]]); break; } }
  if (!quad) { const r = cv.minAreaRect(hull); const p = cv.RotatedRect.points(r); quad = p.map(q => [q.x, q.y]); }
  // sắp TL, TR, BR, BL
  const tong = quad.map(p => p[0] + p[1]), hieu = quad.map(p => p[1] - p[0]); const iMin = (a_) => a_.indexOf(Math.min(...a_)), iMax = (a_) => a_.indexOf(Math.max(...a_));
  let q = [quad[iMin(tong)], quad[iMin(hieu)], quad[iMax(tong)], quad[iMax(hieu)]];
  // khớp lại từng cạnh bằng điểm viền gần cạnh (Huber) để chịu khung cong nhẹ
  const P = c.data32S, nP = c.rows, d0 = 0.02 * Math.min(W, H); const canh = [];
  for (let i = 0; i < 4; i++) {
    const p0 = q[i], p1 = q[(i + 1) % 4]; const vx = p1[0] - p0[0], vy = p1[1] - p0[1], L = Math.hypot(vx, vy), ux = vx / L, uy = vy / L;
    const sel = []; for (let j = 0; j < nP; j++) { const x = P[2 * j] - p0[0], y = P[2 * j + 1] - p0[1], t = x * ux + y * uy, dist = Math.abs(-x * uy + y * ux); if (t > 0.08 * L && t < 0.92 * L && dist < d0) sel.push(P[2 * j], P[2 * j + 1]); }
    if (sel.length < 60) { canh.push([p0[0], p0[1], ux, uy]); continue; }
    const pm = cv.matFromArray(sel.length / 2, 1, cv.CV_32FC2, sel); const ln = new cv.Mat(); cv.fitLine(pm, ln, cv.DIST_HUBER, 0, 0.01, 0.01);
    canh.push([ln.data32F[2], ln.data32F[3], ln.data32F[0], ln.data32F[1]]); pm.delete(); ln.delete();
  }
  const cat = (l1, l2) => { const [x1, y1, a1, b1] = l1, [x2, y2, a2, b2] = l2; const det = a1 * (-b2) - (-a2) * b1; const t = ((x2 - x1) * (-b2) - (-a2) * (y2 - y1)) / det; return [x1 + t * a1, y1 + t * b1]; };
  q = [cat(canh[3], canh[0]), cat(canh[0], canh[1]), cat(canh[1], canh[2]), cat(canh[2], canh[3])].map(p => [p[0] / s, p[1] / s]);
  const ok = q.every(p => p[0] > 0.004 * rgba.cols && p[0] < 0.996 * rgba.cols && p[1] > 0.004 * rgba.rows && p[1] < 0.996 * rgba.rows);
  const goc_ = (A, B, C) => { const ux = A[0] - B[0], uy = A[1] - B[1], vx = C[0] - B[0], vy = C[1] - B[1]; return Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy) / Math.hypot(ux, uy) / Math.hypot(vx, vy)))) * 180 / Math.PI; };
  const vuong = [0, 1, 2, 3].every(i => { const gg = goc_(q[(i + 3) % 4], q[i], q[(i + 1) % 4]); return gg > 70 && gg < 110; });
  xoa(); m.delete(); cs.delete(); hi.delete(); c.delete(); hull.delete(); apx.delete();
  return { quad: q, phu: best / (W * H), trongAnh: ok, vuong };
}

// tỷ lệ rộng/cao thật (TL->TR chia TL->BL) của hình chữ nhật có ảnh là quad (Zhang & He); f: tiêu cự điểm ảnh, (u0, v0): tâm ảnh
function tyLeThat(q, f, u0, v0) {
  const m = q.map(p => [p[0], p[1], 1]); const [m1, m2, m4, m3] = m;
  const cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const k2 = dot(cr(m1, m4), m3) / dot(cr(m2, m4), m3), k3 = dot(cr(m1, m4), m2) / dot(cr(m3, m4), m2);
  const n2 = m2.map((v, i) => k2 * v - m1[i]), n3 = m3.map((v, i) => k3 * v - m1[i]);
  const Ai = (n) => [(n[0] - u0 * n[2]) / f, (n[1] - v0 * n[2]) / f, n[2]];
  const a2 = Ai(n2), a3 = Ai(n3); return Math.sqrt(dot(a2, a2) / dot(a3, a3));
}

// phép chiếu ô vuông đơn vị (0..1 x 0..1, theo chiều tờ đã nắn) -> ảnh tổng thể
function phepToTong(cv, quad) {
  const src = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, 1, 0, 1, 1, 0, 1]); const dst = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flat());
  const M = cv.getPerspectiveTransform(src, dst); const H = Array.from(M.data64F); src.delete(); dst.delete(); M.delete(); return H;
}

/* ---------- 2. chia ô ---------- */
// khổ: cạnh dài mm; tyLe: rộng/cao thật của khung (TL->TR / TL->BL); dpi mục tiêu. Gợi ý số hàng, cột theo ảnh gần chụp phủ khoảng 30x40 cm.
function goiYLuoi(kho, tyLe) {
  const dai = kho, ngan = kho / Math.SQRT2; const rongMm = tyLe >= 1 ? dai : ngan, caoMm = tyLe >= 1 ? ngan : dai;
  // ảnh gần (máy cầm cách giấy khoảng 35-40 cm) phủ khoảng 40 x 30 cm; trừ chồng 1/4 mỗi phía
  const cot = Math.max(1, Math.ceil((rongMm - 100) / 260)), hang = Math.max(1, Math.ceil((caoMm - 100) / 260));
  return { hang, cot };
}
function chiaO(hang, cot, chong = 0.12) {   // đánh số theo cột: từ trên xuống, hết cột thì sang cột bên phải
  const o = [];
  for (let c = 0; c < cot; c++) for (let r = 0; r < hang; r++) {
    const x0 = c / cot, x1 = (c + 1) / cot, y0 = r / hang, y1 = (r + 1) / hang, ex = chong / cot, ey = chong / hang;
    o.push({ so: o.length + 1, r, c, o: [x0, y0, x1, y1], can: [Math.max(0, x0 - ex), Math.max(0, y0 - ey), Math.min(1, x1 + ex), Math.min(1, y1 + ey)] });
  }
  return o;
}
// lưới theo mức ảnh thật: mỗi ô (cộng phần chồng 2 x 12% và 12% dư để ngắm) phải nằm trong ảnh gần ở dpi yêu cầu.
// anhW, anhH: cỡ ảnh gần (điểm ảnh) theo cùng chiều với ảnh cả tờ (rộng = theo cạnh TL->TR của khung)
function luoiTheoAnh(kho, tyLe, dpi, anhW, anhH, chong = 0.12, du = 1.12) {
  const dai = kho, ngan = kho / Math.SQRT2; const rongMm = tyLe >= 1 ? dai : ngan, caoMm = tyLe >= 1 ? ngan : dai;
  const oW = anhW / dpi * 25.4 / ((1 + 2 * chong) * du), oH = anhH / dpi * 25.4 / ((1 + 2 * chong) * du);
  return { hang: Math.max(1, Math.ceil(caoMm * 0.97 / oH)), cot: Math.max(1, Math.ceil(rongMm * 0.97 / oW)) };
}

/* ---------- 3. dò điểm, khớp ảnh gần với ảnh tổng thể ---------- */
function doORB(cv, gray, n, mask) {
  const orb = new cv.ORB(n, 1.25, 10, 31, 0, 2, cv.ORB_HARRIS_SCORE, 31, 20); const kp = new cv.KeyPointVector(), des = new cv.Mat();
  orb.detectAndCompute(gray, mask || new cv.Mat(), kp, des); orb.delete();
  const pts = new Float32Array(kp.size() * 2); for (let i = 0; i < kp.size(); i++) { const p = kp.get(i).pt; pts[2 * i] = p.x; pts[2 * i + 1] = p.y; } kp.delete();
  return { pts, des };
}
function khop(cv, A, B, tl = 0.8) {   // trả cặp chỉ số (i trong A, j trong B) qua phép thử tỷ lệ
  if (A.des.rows < 10 || B.des.rows < 10) return [];
  const bf = new cv.BFMatcher(cv.NORM_HAMMING, false); const mm = new cv.DMatchVectorVector(); bf.knnMatch(A.des, B.des, mm, 2); const out = [];
  for (let i = 0; i < mm.size(); i++) { const v = mm.get(i); if (v.size() === 2) { const a = v.get(0), b = v.get(1); if (a.distance < tl * b.distance) out.push([a.queryIdx, a.trainIdx]); } v.delete(); }
  mm.delete(); bf.delete(); return out;
}
function phepChieuRansac(cv, PA, PB, nguong) {   // PA, PB: mảng [x,y,...] cùng số điểm
  const n = PA.length / 2; if (n < 8) return null;
  const a = cv.matFromArray(n, 1, cv.CV_32FC2, Array.from(PA)), b = cv.matFromArray(n, 1, cv.CV_32FC2, Array.from(PB)), msk = new cv.Mat();
  const H = cv.findHomography(a, b, cv.RANSAC, nguong, msk, 3000, 0.999); a.delete(); b.delete();
  if (H.empty()) { H.delete(); msk.delete(); return null; }
  const h = chuan(Array.from(H.data64F)); const inl = []; for (let i = 0; i < n; i++) if (msk.data[i]) inl.push(i); H.delete(); msk.delete();
  return { H: h, inl };
}

// chuẩn bị ảnh tổng thể: xám ở cạnh dài DAI_TONG, điểm ORB
function chuanBiTong(cv, rgba, opt = {}) {
  const dai = opt.daiTong || 2400; const s = Math.min(1, dai / Math.max(rgba.cols, rgba.rows)); const g = new cv.Mat(), t = new cv.Mat();
  cv.resize(rgba, t, new cv.Size(Math.round(rgba.cols * s), Math.round(rgba.rows * s)), 0, 0, cv.INTER_AREA); cv.cvtColor(t, g, cv.COLOR_RGBA2GRAY); t.delete();
  const orb = doORB(cv, g, opt.diemTong || 12000); return { s, gray: g, orb, W: rgba.cols, H: rgba.rows };
}

// đặt một ảnh gần lên ảnh tổng thể. rgba: ảnh gần ở cỡ bất kỳ (thường cạnh dài 1600-2400), sGan: tỷ lệ so với ảnh gốc của nó.
// Trả { H: ảnh gần (gốc) -> ảnh tổng thể (gốc), nInl, cap: [[xg,yg,xt,yt]] điểm khớp (toạ độ gốc), net } hoặc { loi }.
function datAnh(cv, tong, rgba, sGan, opt = {}) {
  const g = new cv.Mat(); cv.cvtColor(rgba, g, cv.COLOR_RGBA2GRAY);
  const lap = new cv.Mat(); cv.Laplacian(g, lap, cv.CV_32F); const mu = new cv.Mat(), sd = new cv.Mat(); cv.meanStdDev(lap, mu, sd); const net = sd.data64F[0] ** 2; lap.delete(); mu.delete(); sd.delete();
  const A = doORB(cv, g, opt.diemGan || 3000); g.delete();
  // chỉ so với điểm ảnh tổng thể trong vùng quanh ô cần chụp (nếu có): nhanh hơn, ít khớp nhầm
  let B = tong.orb, xoaB = false;
  if (opt.vung) {
    const [x0, y0, x1, y1] = opt.vung.map(v => v * tong.s); const id = []; for (let i = 0; i < tong.orb.pts.length / 2; i++) { const x = tong.orb.pts[2 * i], y = tong.orb.pts[2 * i + 1]; if (x >= x0 && x <= x1 && y >= y0 && y <= y1) id.push(i); }
    if (id.length > 300) { const des = new cv.Mat(id.length, 32, cv.CV_8U), pts = new Float32Array(id.length * 2); id.forEach((i, j) => { des.data.set(tong.orb.des.data.subarray(i * 32, i * 32 + 32), j * 32); pts[2 * j] = tong.orb.pts[2 * i]; pts[2 * j + 1] = tong.orb.pts[2 * i + 1]; }); B = { pts, des }; xoaB = true; }
  }
  const m = khop(cv, A, B, 0.8); const xoa = () => { A.des.delete(); if (xoaB) B.des.delete(); };
  if (m.length < 15) { xoa(); return { loi: 'ít điểm giống ảnh tổng thể (' + m.length + ')', net }; }
  const PA = [], PB = []; for (const [i, j] of m) { PA.push(A.pts[2 * i], A.pts[2 * i + 1]); PB.push(B.pts[2 * j], B.pts[2 * j + 1]); }
  const r = phepChieuRansac(cv, PA, PB, 4); xoa();
  if (!r || r.inl.length < 25) return { loi: 'không khớp được với ảnh tổng thể (' + (r ? r.inl.length : 0) + ' điểm)', net };
  // đổi về toạ độ gốc: H_gốc = S_tong^-1 * H * S_gan
  const H = chuan(nhan3(nhan3(coGian(1 / tong.s), r.H), coGian(sGan)));
  const cap = r.inl.map(i => [PA[2 * i] / sGan, PA[2 * i + 1] / sGan, PB[2 * i] / tong.s, PB[2 * i + 1] / tong.s]);
  // kiểm hình: ảnh gần chiếu lên phải là tứ giác lồi, cỡ hợp lý
  return { H, nInl: r.inl.length, cap, net };
}

// kiểm một ảnh đã đặt: phủ vùng cần (ô + chồng) của ô nào tốt nhất; độ phân giải (dpi) theo khổ giấy
function kiemO(Hgan, wGan, hGan, Hs, oList, khoMm, tyLe) {
  const HsI = nghich3(Hs); const toSheet = chuan(nhan3(HsI, Hgan));   // ảnh gần (gốc) -> toạ độ tờ 0..1
  const bien = 0.03; const fp = [[bien, bien], [1 - bien, bien], [1 - bien, 1 - bien], [bien, 1 - bien]].map(([u, v]) => chieu(toSheet, u * wGan, v * hGan));
  const trong = (x, y) => { let s = 0; for (let i = 0; i < 4; i++) { const a = fp[i], b = fp[(i + 1) % 4]; const cr = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]); if (cr === 0) continue; const sg = cr > 0 ? 1 : -1; if (s === 0) s = sg; else if (s !== sg) return false; } return true; };
  let tot = null;
  for (const o of oList) {
    const [x0, y0, x1, y1] = o.can; let n = 0, k = 0; const thieu = { trai: 0, phai: 0, tren: 0, duoi: 0 };
    for (let i = 0; i <= 10; i++) for (let j = 0; j <= 10; j++) { const x = x0 + (x1 - x0) * i / 10, y = y0 + (y1 - y0) * j / 10; n++; if (trong(x, y)) k++; else { if (i <= 2) thieu.trai++; if (i >= 8) thieu.phai++; if (j <= 2) thieu.tren++; if (j >= 8) thieu.duoi++; } }
    const phu = k / n; if (!tot || phu > tot.phu) tot = { o, phu, thieu };
  }
  // độ phân giải: điểm ảnh gần trên 1 mm giấy (đo theo cạnh trên của ảnh)
  const rongMm = tyLe >= 1 ? khoMm : khoMm / Math.SQRT2, caoMm = tyLe >= 1 ? khoMm / Math.SQRT2 : khoMm;
  const a = chieu(toSheet, 0, hGan / 2), b = chieu(toSheet, wGan, hGan / 2); const mm = Math.hypot((b[0] - a[0]) * rongMm, (b[1] - a[1]) * caoMm);
  const dpi = wGan / (mm / 25.4);
  return { ...tot, fp, dpi };
}

/* ---------- 4. ghép ---------- */
// anh: [{ H (gốc -> tổng gốc), w, h, cap, net }]; layAnh(k, s) -> Promise<Mat RGBA> ảnh gần k thu theo tỷ lệ s; layTong(s) tương tự cho ảnh tổng thể.
// quad: khung trên ảnh tổng thể (gốc); tyLe: rộng/cao thật; dpi, khoMm: cỡ ra. bao(tiến độ, chữ).
async function ghep(cv, anh, tong, quad, tyLe, khoMm, dpi, layAnh, layTong, bao = () => {}, opt = {}) {
  const t0 = Date.now(); const log = []; const ghi = (s) => { log.push(((Date.now() - t0) / 1000).toFixed(1) + ' s ' + s); bao(null, s); };
  const N = anh.length;
  // 4.1 khớp thêm cặp ảnh gần chồng nhau (cạnh dài 2000), toạ độ gốc
  const DAI = 2000; const orbs = [];
  for (let k = 0; k < N; k++) {
    const s = DAI / Math.max(anh[k].w, anh[k].h); const m = await layAnh(k, s); const g = new cv.Mat(); cv.cvtColor(m, g, cv.COLOR_RGBA2GRAY); m.delete();
    const o = doORB(cv, g, 3500); g.delete(); for (let i = 0; i < o.pts.length; i++) o.pts[i] /= s; orbs.push(o); bao((k + 1) / N * 0.25, 'dò điểm ảnh ' + (k + 1) + '/' + N);
  }
  const tamTong = anh.map(a => chieu(a.H, a.w / 2, a.h / 2)); const caps = [];
  for (let a = 0; a < N; a++) for (let b = a + 1; b < N; b++) {
    // chồng nhau thật? (lưới 9x9 điểm của ảnh b chiếu vào ảnh a: ít nhất 6 điểm nằm trong)
    const Hab = chuan(nhan3(nghich3(anh[a].H), anh[b].H)); let trong = 0;
    for (let i = 0; i <= 8; i++) for (let j = 0; j <= 8; j++) { const [x, y] = chieu(Hab, anh[b].w * i / 8, anh[b].h * j / 8); if (x > 0 && x < anh[a].w && y > 0 && y < anh[a].h) trong++; }
    if (trong < 6) continue;
    const m = khop(cv, orbs[a], orbs[b], 0.8); if (m.length < 20) continue;
    const PA = [], PB = []; for (const [i, j] of m) { PA.push(orbs[a].pts[2 * i], orbs[a].pts[2 * i + 1]); PB.push(orbs[b].pts[2 * j], orbs[b].pts[2 * j + 1]); }
    // lọc theo vị trí dự đoán (phép chiếu từ ảnh tổng thể), rồi RANSAC
    const PA2 = [], PB2 = []; const lech = 0.06 * Math.max(anh[a].w, anh[a].h);
    for (let i = 0; i < PA.length / 2; i++) { const [px, py] = chieu(Hab, PB[2 * i], PB[2 * i + 1]); if (Math.hypot(px - PA[2 * i], py - PA[2 * i + 1]) < lech) { PA2.push(PA[2 * i], PA[2 * i + 1]); PB2.push(PB[2 * i], PB[2 * i + 1]); } }
    const r = phepChieuRansac(cv, PA2, PB2, 6); if (!r || r.inl.length < 25) continue;
    caps.push({ a, b, P: r.inl.map(i => [PA2[2 * i], PA2[2 * i + 1], PB2[2 * i], PB2[2 * i + 1]]) });
  }
  orbs.forEach(o => o.des.delete()); ghi('cặp ảnh gần chồng nhau khớp được: ' + caps.length);
  // 4.2 chỉnh toàn cục: tham số mỗi ảnh là phép chiếu (8 số) ảnh gần (đơn vị 1/1000 điểm ảnh) -> tổng (1/1000)
  const K = 1e-3; const Hn = anh.map(a => chuan(nhan3(nhan3(coGian(K), a.H), coGian(1 / K))));
  const mau = (arr, n) => arr.length <= n ? arr : Array.from({ length: n }, (_, i) => arr[Math.floor(i * arr.length / n)]);
  const neo = anh.map(a => mau(a.cap, 60)); const cp = caps.map(c => ({ ...c, P: mau(c.P, 60) })); const WN = 0.3;
  const p = Hn.map(H => H.slice(0, 8)); const nP = 8 * N;
  const duDoan = (h, x, y) => { const d = h[6] * x + h[7] * y + 1; const u = (h[0] * x + h[1] * y + h[2]) / d, v = (h[3] * x + h[4] * y + h[5]) / d; return [u, v, d]; };
  const jac = (h, x, y) => { const [u, v, d] = duDoan(h, x, y); return [u, v, [x / d, y / d, 1 / d, 0, 0, 0, -u * x / d, -u * y / d], [0, 0, 0, x / d, y / d, 1 / d, -v * x / d, -v * y / d]]; };
  let saiDau = 0, saiCuoi = 0;
  for (let vong = 0; vong < 12; vong++) {
    const A = Array.from({ length: nP }, () => new Float64Array(nP)), g = new Float64Array(nP); let sse = 0, nn = 0;
    const them = (iA, JA, iB, JB, r, w) => {   // r: phần dư; JA: đạo hàm theo tham số ảnh iA; JB theo iB (dấu trừ đã gồm)
      for (let s = 0; s < 8; s++) { g[iA * 8 + s] += w * JA[s] * r; if (iB >= 0) g[iB * 8 + s] += w * JB[s] * r; }
      for (let s = 0; s < 8; s++) for (let t = 0; t < 8; t++) { A[iA * 8 + s][iA * 8 + t] += w * JA[s] * JA[t]; if (iB >= 0) { A[iB * 8 + s][iB * 8 + t] += w * JB[s] * JB[t]; A[iA * 8 + s][iB * 8 + t] += w * JA[s] * JB[t]; A[iB * 8 + s][iA * 8 + t] += w * JB[s] * JA[t]; } }
      sse += w * r * r; nn++;
    };
    for (const c of cp) for (const [xa, ya, xb, yb] of c.P) {
      const [ua, va, JUa, JVa] = jac(p[c.a], xa * K, ya * K), [ub, vb, JUb, JVb] = jac(p[c.b], xb * K, yb * K);
      them(c.a, JUa, c.b, JUb.map(v => -v), ua - ub, 1); them(c.a, JVa, c.b, JVb.map(v => -v), va - vb, 1);
    }
    for (let k = 0; k < N; k++) for (const [x, y, X, Y] of neo[k]) { const [u, v, JU, JV] = jac(p[k], x * K, y * K); them(k, JU, -1, null, u - X * K, WN * WN); them(k, JV, -1, null, v - Y * K, WN * WN); }
    const rms = Math.sqrt(sse / Math.max(1, nn)) / K; if (vong === 0) saiDau = rms; saiCuoi = rms;
    for (let i = 0; i < nP; i++) A[i][i] *= 1.001;
    const dp = giai(A.map(r => Array.from(r)), Array.from(g, v => -v), nP); for (let k = 0; k < N; k++) for (let s = 0; s < 8; s++) p[k][s] += dp[k * 8 + s];
  }
  const Hk = p.map(h => chuan(nhan3(nhan3(coGian(1 / K), [...h, 1]), coGian(K))));
  ghi(`chỉnh toàn cục: sai lệch TB ${saiDau.toFixed(1)} -> ${saiCuoi.toFixed(1)} điểm ảnh (ảnh tổng thể)`);
  // 4.3 mặt phẳng ra: khung nắn thành hình chữ nhật rộng/cao = tyLe, cạnh dài theo khổ và dpi, chừa lề 1,2%
  const daiPx = Math.round(khoMm / 25.4 * dpi); let OWk, OHk; if (tyLe >= 1) { OWk = daiPx; OHk = Math.round(daiPx / tyLe); } else { OHk = daiPx; OWk = Math.round(daiPx * tyLe); }
  const le = Math.round(0.012 * daiPx); const OW = OWk + 2 * le, OH = OHk + 2 * le;
  const src = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flat()), dst = cv.matFromArray(4, 1, cv.CV_32FC2, [le, le, le + OWk, le, le + OWk, le + OHk, le, le + OHk]);
  const Rm = cv.getPerspectiveTransform(src, dst); const R = Array.from(Rm.data64F); src.delete(); dst.delete(); Rm.delete();
  const G = Hk.map(H => chuan(nhan3(R, H))); const Gi = G.map(nghich3);
  // 4.4 nhãn trên lưới thô (1/L): ảnh có (khoảng cách tới mép, chặn 1/4 cạnh ngắn) x căn(độ nét) lớn nhất
  const L = 8, lw = Math.ceil(OW / L), lh = Math.ceil(OH / L); const nhan = new Int8Array(lw * lh).fill(-1), diem = new Float32Array(lw * lh);
  for (let k = 0; k < N; k++) {
    const { w, h } = anh[k], cap = 0.25 * Math.min(w, h), b = 0.01 * Math.min(w, h), sn = Math.sqrt(anh[k].net); const Hi = Gi[k];
    for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) {
      const X = x * L + L / 2, Y = y * L + L / 2; const d = Hi[6] * X + Hi[7] * Y + Hi[8]; const u = (Hi[0] * X + Hi[1] * Y + Hi[2]) / d, v = (Hi[3] * X + Hi[4] * Y + Hi[5]) / d;
      const kc = Math.min(u - b, v - b, w - b - u, h - b - v); if (kc <= 0) continue; const sc = Math.min(kc, cap) * sn; const i = y * lw + x; if (sc > diem[i]) { diem[i] = sc; nhan[i] = k; }
    }
  }
  let dem = 0; for (let i = 0; i < nhan.length; i++) if (nhan[i] < 0) dem++; ghi(`nhãn xong; chỗ không ảnh gần nào phủ ${(100 * dem / nhan.length).toFixed(1)}% (lấp bằng ảnh tổng thể)`);
  // 4.5 ảnh ra (RGBA), ảnh tổng thể làm nền ở chỗ chưa phủ; ảnh tổng thể thu nhỏ để cân sáng
  const out = new Uint8ClampedArray(OW * OH * 4);
  const sT = Math.min(1, 1.2 * Math.max(OW, OH) / Math.max(tong.W, tong.H)) * 0.5; const tm = await layTong(sT);
  const Rt = chuan(nhan3(R, coGian(1 / sT)));
  const thuNho = (mat, Hm) => { const r = new cv.Mat(); const Hd = chuan(nhan3(coGian(1 / L), Hm)); const M = ptPerspective(cv, Hd); cv.warpPerspective(mat, r, M, new cv.Size(lw, lh), cv.INTER_AREA, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0)); M.delete(); return r; };
  const tongNho = thuNho(tm, Rt);
  { // nền: ảnh tổng thể ở chỗ nhãn -1 (theo dải để đỡ bộ nhớ)
    const D = 512; for (let y0 = 0; y0 < OH; y0 += D) {
      const hh = Math.min(D, OH - y0); let can = false; for (let y = Math.floor(y0 / L); y < Math.min(lh, Math.ceil((y0 + hh) / L)); y++) for (let x = 0; x < lw; x++) if (nhan[y * lw + x] < 0) { can = true; break; }
      if (!can) continue; const r = new cv.Mat(); const M = ptPerspective(cv, chuan(nhan3(dichChuyen(0, -y0), Rt))); cv.warpPerspective(tm, r, M, new cv.Size(OW, hh), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(255, 255, 255, 255)); M.delete();
      const rd = r.data; for (let y = 0; y < hh; y++) { const ly = Math.floor((y0 + y) / L) * lw; for (let x = 0; x < OW; x++) if (nhan[ly + Math.floor(x / L)] < 0) { const i = (y * OW + x) * 4, o = ((y0 + y) * OW + x) * 4; out[o] = rd[i]; out[o + 1] = rd[i + 1]; out[o + 2] = rd[i + 2]; out[o + 3] = 255; } } r.delete();
    }
  }
  tm.delete();
  // 4.6 từng ảnh gần: thu theo độ phân giải cần, nắn vào khung bao phần nhãn của nó, cân sáng theo ảnh tổng thể, chép phần nhãn
  for (let k = 0; k < N; k++) {
    let x0 = lw, y0 = lh, x1 = -1, y1 = -1; for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) if (nhan[y * lw + x] === k) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) continue; const bx = x0 * L, by = y0 * L, bw = Math.min(OW, (x1 + 1) * L) - bx, bh = Math.min(OH, (y1 + 1) * L) - by;
    // tỷ lệ thu: đủ cho dpi ra (thêm 20%)
    const c1 = chieu(G[k], 0, anh[k].h / 2), c2 = chieu(G[k], anh[k].w, anh[k].h / 2); const sk = Math.min(1, 1.2 * Math.hypot(c2[0] - c1[0], c2[1] - c1[1]) / anh[k].w);
    const m = await layAnh(k, sk); const Gk = chuan(nhan3(G[k], coGian(1 / sk)));
    // cân sáng: so với ảnh tổng thể ở lưới thô, điểm giấy (sáng)
    const nho = thuNho(m, Gk); const gan = [[], [], []]; const nd = nho.data, td = tongNho.data;
    for (let i = 0; i < lw * lh; i++) { if (nhan[i] !== k || nd[4 * i + 3] === 0 || td[4 * i + 3] === 0) continue; const ln = nd[4 * i] + nd[4 * i + 1] + nd[4 * i + 2], lt = td[4 * i] + td[4 * i + 1] + td[4 * i + 2]; if (ln > 450 && lt > 450) for (let c = 0; c < 3; c++) gan[c].push(td[4 * i + c] / Math.max(1, nd[4 * i + c])); }
    const tv = (a) => { if (a.length < 20) return 1; a.sort((p_, q_) => p_ - q_); return Math.max(0.6, Math.min(1.6, a[a.length >> 1])); }; const gain = gan.map(tv); nho.delete();
    const D = 512;
    for (let yy = 0; yy < bh; yy += D) {
      const hh = Math.min(D, bh - yy); const r = new cv.Mat(); const M = ptPerspective(cv, chuan(nhan3(dichChuyen(-bx, -(by + yy)), Gk)));
      cv.warpPerspective(m, r, M, new cv.Size(bw, hh), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0)); M.delete(); const rd = r.data;
      for (let y = 0; y < hh; y++) { const Y = by + yy + y, ly = Math.floor(Y / L) * lw; for (let x = 0; x < bw; x++) { const X = bx + x; if (nhan[ly + Math.floor(X / L)] !== k) continue; const i = (y * bw + x) * 4; if (rd[i + 3] === 0) continue; const o = (Y * OW + X) * 4; out[o] = rd[i] * gain[0]; out[o + 1] = rd[i + 1] * gain[1]; out[o + 2] = rd[i + 2] * gain[2]; out[o + 3] = 255; } }
      r.delete();
    }
    m.delete(); bao(0.3 + 0.55 * (k + 1) / N, 'ghép ảnh ' + (k + 1) + '/' + N);
  }
  tongNho.delete();
  // 4.7 làm đẹp: nền giấy về trắng (chống vệt nếp gấp, giữ màu tô), đẩy mức đen trắng, xoá vệt xám nhạt, làm nét
  if (opt.lamDep !== false) { const tt = lamDep(cv, out, OW, OH, opt); ghi('làm đẹp xong (nền trắng, chống nếp gấp, làm nét): ' + JSON.stringify(tt)); }
  else { lamPhangCu(cv, out, OW, OH, L, lw, lh); ghi('làm phẳng nền (kiểu cũ)'); }
  ghi(`xong: ${OW}x${OH} (${dpi} dpi, khổ ${khoMm} mm)`); bao(1, 'xong');
  return { out, OW, OH, log, saiDau, saiCuoi, nCap: caps.length };
}

/* ---------- làm đẹp bản ra ---------- */
// Nền giấy: trên ảnh thu 1/4, điểm "giấy" (ít màu, sáng, gần sáng nhất lân cận) -> làm mờ có trọng số (chỉ lấy điểm giấy) ra nền từng kênh;
// chia cho nền (vệt tối nếp gấp, bóng đổ, ánh đèn lệch mất; mảng màu tô không phải giấy nên giữ màu), kéo mức: đen 18, trắng 245 -> 0..255;
// làm nét (unsharp, sigma 1,1, mức 0,6); điểm gần trắng ít màu (vệt nếp gấp nhạt, vân giấy) về trắng hẳn.
function lamDep(cv, out, OW, OH, opt = {}) {
  const F = 4, sw = Math.ceil(OW / F), sh = Math.ceil(OH / F), D = 512;   // D chia hết cho F
  // 1. ảnh thu 1/4 (trung bình khối, theo dải)
  const nho = new cv.Mat(sh, sw, cv.CV_8UC4);
  for (let y0 = 0; y0 < OH; y0 += D) {
    const hh = Math.min(D, OH - y0); const st = new cv.Mat(hh, OW, cv.CV_8UC4); st.data.set(out.subarray(y0 * OW * 4, (y0 + hh) * OW * 4));
    const r = new cv.Mat(); const rh = Math.min(sh - y0 / F, Math.ceil(hh / F)); cv.resize(st, r, new cv.Size(sw, rh), 0, 0, cv.INTER_AREA); nho.data.set(r.data, (y0 / F) * sw * 4); st.delete(); r.delete();
  }
  const n = sw * sh, nd = nho.data;
  // 2. cân trắng tạm theo phần sáng nhất ít màu, rồi đánh dấu điểm giấy: gần như không màu, sáng, gần sáng nhất lân cận
  const lum = new cv.Mat(sh, sw, cv.CV_8U); for (let j = 0; j < n; j++) lum.data[j] = (0.299 * nd[4 * j] + 0.587 * nd[4 * j + 1] + 0.114 * nd[4 * j + 2]) | 0;
  const hist = new Uint32Array(256); for (let j = 0; j < n; j++) hist[lum.data[j]]++; let acc = 0, p80 = 255, p90 = 255; for (let v = 0; v < 256; v++) { acc += hist[v]; if (p80 === 255 && acc >= 0.8 * n) p80 = v; if (acc >= 0.9 * n) { p90 = v; break; } }
  const sm = [0, 0, 0]; let ns = 0; for (let j = 0; j < n; j++) { if (lum.data[j] < p90) continue; const r = nd[4 * j], g = nd[4 * j + 1], b = nd[4 * j + 2]; const mx = Math.max(r, g, b), mn = Math.min(r, g, b); if (mx - mn < 0.04 * mx + 3) { sm[0] += r; sm[1] += g; sm[2] += b; ns++; } }   // mẫu giấy để cân trắng: 10% sáng nhất, gần như không màu
  const can = ns ? sm.map(v => v / ns) : [230, 230, 230]; const mxc = Math.max(...can); const gc = can.map(v => mxc / Math.max(1, v));
  // 3. nền: cân trắng một lần cho cả tờ (gc), rồi chỉ chỉnh độ sáng theo đường bao sáng (lớn nhất lân cận 28 điểm ảnh ra, làm mờ):
  //    chỗ tối hơn bao (vệt nếp gấp, bóng, ánh đèn lệch) sáng lên, mỗi chỗ tối đa GMAX (15%), không tối đi quá 3%; giữ nguyên sắc màu nên màu tô còn
  const L2 = new cv.Mat(sh, sw, cv.CV_8U);
  for (let j = 0; j < n; j++) L2.data[j] = Math.min(255, 0.299 * nd[4 * j] * gc[0] + 0.587 * nd[4 * j + 1] * gc[1] + 0.114 * nd[4 * j + 2] * gc[2]);
  const env = new cv.Mat(); cv.dilate(L2, env, cv.Mat.ones(7, 7, cv.CV_8U)); env.convertTo(env, cv.CV_32F); cv.GaussianBlur(env, env, new cv.Size(0, 0), opt.sigGap || 8);
  let s250 = 0, k250 = 0; for (let j = 0; j < n; j++) if (L2.data[j] >= p80) { s250 += env.data32F[j]; k250++; } const DICH = Math.min(252, Math.max(100, k250 ? s250 / k250 : 240));   // độ sáng giấy chuẩn
  const GMAX = opt.gapMax ?? 1.15;
  const nen = new cv.Mat(sh, sw, cv.CV_8UC4); const ed = nen.data;
  for (let j = 0; j < n; j++) { const gL = Math.max(0.97, Math.min(GMAX, DICH / Math.max(1, env.data32F[j]))) * 250 / DICH; for (let c = 0; c < 3; c++) ed[4 * j + c] = Math.max(40, Math.min(255, 250 / (gc[c] * gL))); ed[4 * j + 3] = 250; }
  nho.delete(); lum.delete(); L2.delete(); env.delete(); const thongTin = { gc: gc.map(v => +v.toFixed(3)), giay: can.map(v => +v.toFixed(0)), DICH: +DICH.toFixed(0), mau: ns };
  // 4. theo dải: chia nền (x250), kéo mức đen/trắng, làm nét (unsharp), điểm gần trắng không màu về trắng hẳn
  const DEN = opt.den ?? 18, TRANG = opt.trang ?? 255, kk = 255 / (TRANG - DEN), AM = opt.lamNet ?? 0.6, SIG = opt.sigNet ?? 1.1, P = 6;
  let truoc = null;
  for (let y0 = 0; y0 < OH; y0 += D) {
    const y1 = Math.min(OH, y0 + D), a0 = Math.max(0, y0 - P), a1 = Math.min(OH, y1 + P), hh = a1 - a0;
    const src = new cv.Mat(hh, OW, cv.CV_8UC4); src.data.set(out.subarray(a0 * OW * 4, a1 * OW * 4)); if (truoc && a0 < y0) src.data.set(truoc, 0);
    truoc = out.slice((y1 - Math.min(P, y1 - y0)) * OW * 4, y1 * OW * 4);
    const bg = new cv.Mat(); const M = cv.matFromArray(2, 3, cv.CV_64F, [1 / F, 0, 0.5 / F - 0.5, 0, 1 / F, (a0 + 0.5) / F - 0.5]);
    cv.warpAffine(nen, bg, M, new cv.Size(OW, hh), cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, cv.BORDER_REPLICATE); M.delete();
    const q = new cv.Mat(); cv.divide(src, bg, q, 250); q.convertTo(q, -1, kk, -DEN * kk);
    const bl = new cv.Mat(); cv.GaussianBlur(q, bl, new cv.Size(0, 0), SIG); const sh2 = new cv.Mat(); cv.addWeighted(q, 1 + AM, bl, -AM, 0, sh2);
    const d = sh2.data; const yb = y0 - a0, ye = y1 - a0;
    for (let y = yb; y < ye; y++) { const ro = y * OW * 4, oo = (a0 + y) * OW * 4; for (let x = 0; x < OW; x++) { const i = ro + 4 * x, o = oo + 4 * x; let r = d[i], g = d[i + 1], b = d[i + 2];
      const mn = r < g ? (r < b ? r : b) : (g < b ? g : b), mx = r > g ? (r > b ? r : b) : (g > b ? g : b); const cc = mx - mn; if (mn > 205 && cc < 14) { let w = (mn - 205) / 35; if (w > 1) w = 1; w = w * w * (3 - 2 * w) * (1 - cc / 14); r += (255 - r) * w; g += (255 - g) * w; b += (255 - b) * w; }   // gần trắng, ít màu: đẩy mượt về trắng (không cắt cứng, khỏi vân loang)
      out[o] = r; out[o + 1] = g; out[o + 2] = b; out[o + 3] = 255; } }
    src.delete(); bg.delete(); q.delete(); bl.delete(); sh2.delete();
  }
  nen.delete(); return thongTin;
}
function lamPhangCu(cv, out, OW, OH, L, lw, lh) {   // cách cũ: nền theo lưới thô (lớn nhất lân cận, trung vị), cân trắng theo giấy
  const g = new cv.Mat(lh, lw, cv.CV_8U); const gd = g.data;
  for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) { const Y = Math.min(OH - 1, y * L + (L >> 1)); const o2 = (Y * OW + Math.min(OW - 1, x * L + (L >> 1))) * 4; gd[y * lw + x] = (out[o2] * 0.299 + out[o2 + 1] * 0.587 + out[o2 + 2] * 0.114) | 0; }
  const nen = new cv.Mat(); cv.dilate(g, nen, cv.Mat.ones(5, 5, cv.CV_8U)); cv.medianBlur(nen, nen, 31);
  const ndd = nen.data; const trang = [[], [], []];
  for (let Y = 0; Y < OH; Y++) { const fy = Math.min(lh - 1, Math.max(0, (Y - L / 2) / L)), y0_ = Math.floor(fy), y1_ = Math.min(lh - 1, y0_ + 1), ay = fy - y0_;
    for (let X = 0; X < OW; X++) { const fx = Math.min(lw - 1, Math.max(0, (X - L / 2) / L)), x0_ = Math.floor(fx), x1_ = Math.min(lw - 1, x0_ + 1), ax = fx - x0_;
      const b_ = (ndd[y0_ * lw + x0_] * (1 - ax) + ndd[y0_ * lw + x1_] * ax) * (1 - ay) + (ndd[y1_ * lw + x0_] * (1 - ax) + ndd[y1_ * lw + x1_] * ax) * ay; const f = 245 / Math.max(1, b_); const o = (Y * OW + X) * 4;
      out[o] *= f; out[o + 1] *= f; out[o + 2] *= f; if ((X & 7) === 0 && (Y & 7) === 0 && out[o] + out[o + 1] + out[o + 2] > 600) for (let c = 0; c < 3; c++) trang[c].push(out[o + c]); } }
  const tv = (a) => { if (a.length < 100) return 245; a.sort((p_, q_) => p_ - q_); return a[a.length >> 1]; }; const cb = trang.map(a => 245 / Math.max(1, tv(a)));
  for (let i = 0; i < OW * OH; i++) { out[4 * i] *= cb[0]; out[4 * i + 1] *= cb[1]; out[4 * i + 2] *= cb[2]; }
  g.delete(); nen.delete();
}

/* ---------- 5. PDF một trang, nhúng nguyên JPEG ---------- */
function taoPdf(jpg, wpx, hpx, wmm, hmm) {
  const W = wmm / 25.4 * 72, H = hmm / 25.4 * 72; const enc = (s) => new TextEncoder().encode(s); const noi = enc(`q ${W.toFixed(2)} 0 0 ${H.toFixed(2)} 0 0 cm /Im0 Do Q`);
  const ob = [enc('<< /Type /Catalog /Pages 2 0 R >>'), enc('<< /Type /Pages /Kids [3 0 R] /Count 1 >>'),
    enc(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${W.toFixed(2)} ${H.toFixed(2)}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`),
    [enc(`<< /Type /XObject /Subtype /Image /Width ${wpx} /Height ${hpx} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpg.length} >>\nstream\n`), jpg, enc('\nendstream')],
    [enc(`<< /Length ${noi.length} >>\nstream\n`), noi, enc('\nendstream')]];
  const parts = [enc('%PDF-1.4\n')]; let len = parts[0].length; const xref = [];
  ob.forEach((o, i) => { xref.push(len); const ps = [enc(`${i + 1} 0 obj\n`), ...(Array.isArray(o) ? o : [o]), enc('\nendobj\n')]; ps.forEach(p_ => { parts.push(p_); len += p_.length; }); });
  const xs = len; parts.push(enc(`xref\n0 ${ob.length + 1}\n0000000000 65535 f \n` + xref.map(x => String(x).padStart(10, '0') + ' 00000 n \n').join('') + `trailer\n<< /Size ${ob.length + 1} /Root 1 0 R >>\nstartxref\n${xs}\n%%EOF\n`));
  return parts;
}

const BanVe = { timKhung, tyLeThat, phepToTong, goiYLuoi, luoiTheoAnh, chiaO, lamDep, chuanBiTong, datAnh, kiemO, ghep, taoPdf, _: { nhan3, nghich3, chieu, chuan, coGian } };
if (typeof module !== 'undefined' && module.exports) module.exports = BanVe; else goc.BanVe = BanVe;
})(typeof globalThis !== 'undefined' ? globalThis : this);
