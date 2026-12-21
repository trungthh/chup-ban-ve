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
function chiaO(hang, cot, chong = 0.12, xoay = false) {   // đánh số theo bản ra nằm ngang: từ trên xuống, hết cột thì sang cột bên phải
  // xoay: tờ nằm dọc trên ảnh cả tờ (bản ra sẽ xoay 90 độ ngược chiều kim đồng hồ): trên ảnh là từ phải sang trái, hết hàng xuống hàng dưới (anh Trung chốt 20/12)
  const o = [], thuTu = []; if (xoay) { for (let r = 0; r < hang; r++) for (let c = cot - 1; c >= 0; c--) thuTu.push([r, c]); } else { for (let c = 0; c < cot; c++) for (let r = 0; r < hang; r++) thuTu.push([r, c]); }
  for (const [r, c] of thuTu) {
    const x0 = c / cot, x1 = (c + 1) / cot, y0 = r / hang, y1 = (r + 1) / hang, ex = chong / cot, ey = chong / hang;
    o.push({ so: o.length + 1, r, c, o: [x0, y0, x1, y1], can: [Math.max(0, x0 - ex), Math.max(0, y0 - ey), Math.min(1, x1 + ex), Math.min(1, y1 + ey)] });
  }
  return o;
}
// lưới theo mức ảnh thật: mỗi ô (cộng phần chồng 2 x 12% và 35% dư để ngắm) phải nằm trong ảnh gần ở dpi yêu cầu.
// anhW, anhH: cỡ ảnh gần (điểm ảnh) theo cùng chiều với ảnh cả tờ (rộng = theo cạnh TL->TR của khung)
function luoiTheoAnh(kho, tyLe, dpi, anhW, anhH, chong = 0.12, du = 1.35) {   // du: chừa cho việc căn khung khi cầm tay (thử A55 20/12: 1,12 quá sát, khó đạt dpi)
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
function trongVung(cv, o, H, w, h, noi = 0.06) {   // điểm ORB của o mà phép chiếu H đưa vào trong ảnh w x h (nới noi mỗi phía); trả bản sao (des mới)
  const id = []; const mx = noi * w, my = noi * h;
  for (let i = 0; i < o.pts.length / 2; i++) { const [x, y] = chieu(H, o.pts[2 * i], o.pts[2 * i + 1]); if (x > -mx && x < w + mx && y > -my && y < h + my) id.push(i); }
  const des = new cv.Mat(id.length, 32, cv.CV_8U), pts = new Float32Array(id.length * 2); const dd = des.data, sd = o.des.data;
  id.forEach((i, j) => { dd.set(sd.subarray(i * 32, i * 32 + 32), j * 32); pts[2 * j] = o.pts[2 * i]; pts[2 * j + 1] = o.pts[2 * i + 1]; }); return { pts, des };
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
    if (id.length > 300) { const des = new cv.Mat(id.length, 32, cv.CV_8U), pts = new Float32Array(id.length * 2); const dd = des.data, sd = tong.orb.des.data; id.forEach((i, j) => { dd.set(sd.subarray(i * 32, i * 32 + 32), j * 32); pts[2 * j] = tong.orb.pts[2 * i]; pts[2 * j + 1] = tong.orb.pts[2 * i + 1]; }); B = { pts, des }; xoaB = true; }
  }
  const m = khop(cv, A, B, 0.8); const giu = !!opt.giuOrb; const xoa = () => { if (!giu) A.des.delete(); if (xoaB) B.des.delete(); };   // giuOrb: trả điểm ORB (toạ độ gốc) để bước ghép dùng lại
  const orbGoc = () => giu ? { pts: A.pts.map(v => v / sGan), des: A.des } : undefined;
  if (m.length < 15) { xoa(); if (giu) A.des.delete(); return { loi: 'ít điểm giống ảnh tổng thể (' + m.length + ')', net }; }
  const PA = [], PB = []; for (const [i, j] of m) { PA.push(A.pts[2 * i], A.pts[2 * i + 1]); PB.push(B.pts[2 * j], B.pts[2 * j + 1]); }
  const r = phepChieuRansac(cv, PA, PB, 4); xoa();
  if (!r || r.inl.length < 25) { if (giu) A.des.delete(); return { loi: 'không khớp được với ảnh tổng thể (' + (r ? r.inl.length : 0) + ' điểm)', net, Htho: r && r.inl.length >= 8 ? chuan(nhan3(nhan3(coGian(1 / tong.s), r.H), coGian(sGan))) : null }; }   // Htho: chỗ đoán thô, để đặt qua ảnh bên cạnh thử ảnh gần đó trước
  // đổi về toạ độ gốc: H_gốc = S_tong^-1 * H * S_gan
  const H = chuan(nhan3(nhan3(coGian(1 / tong.s), r.H), coGian(sGan)));
  const cap = r.inl.map(i => [PA[2 * i] / sGan, PA[2 * i + 1] / sGan, PB[2 * i] / tong.s, PB[2 * i + 1] / tong.s]);
  // kiểm hình: ảnh gần chiếu lên phải là tứ giác lồi, cỡ hợp lý
  return { H, nInl: r.inl.length, cap, net, orb: orbGoc() };
}

// CHƯA DÙNG (thử 21/12: ghép cả tờ có thêm ảnh đặt kiểu này ra nhiều chỗ cần soát hơn bỏ hẳn ảnh đó, 16 so với 10). Đặt ảnh gần qua ảnh gần đã đặt bên cạnh: ảnh gần ít điểm giống ảnh cả tờ (ảnh cả tờ nhỏ, khác tỷ lệ nhiều, ô ít nét) thì khớp với
// các ảnh gần đã đặt (cùng tỷ lệ, chồng 20-30%), lấy ảnh khớp nhiều điểm nhất: H = H(ảnh bên cạnh) x H(cặp).
// lang: [{ H, orb: { pts (toạ độ gốc), des }, w, h }] xếp ảnh dễ kề trước; khớp chắc (từ opt.du, mặc định 40 điểm) thì dừng. Trả như datAnh, thêm qua: chỉ số trong lang.
function datAnhQuaLang(cv, tong, rgba, sGan, lang, opt = {}) {
  const g = new cv.Mat(); cv.cvtColor(rgba, g, cv.COLOR_RGBA2GRAY);
  // kiểm bằng ảnh cả tờ: bản vẽ hay có ô chữ, ký hiệu lặp (21/12: hai ô "NGUỒN ĐIỆN" giống hệt, ảnh ô 4 khớp nhầm ảnh ô 10 tới 284 điểm);
  // chiếu ảnh cả tờ vào khung ảnh gần (400 điểm ảnh) theo H, so với ảnh gần thu nhỏ; chọn chỗ giống nhất (không theo số điểm khớp: chỗ nhầm
  // 284 điểm giống 0,45, chỗ đúng 78 điểm giống 0,67); giống từ opt.giongDu (0,6) và từ 40 điểm thì dừng; dưới opt.giongMin (0,2) thì bỏ
  const KW = 400, kk = KW / g.cols, KH = Math.round(g.rows * kk); const nho = new cv.Mat(); cv.resize(g, nho, new cv.Size(KW, KH), 0, 0, cv.INTER_AREA); cv.GaussianBlur(nho, nho, new cv.Size(0, 0), 1.5);
  const giong = (H) => {   // H: ảnh gần (gốc) -> ảnh cả tờ (gốc)
    const M = ptPerspective(cv, chuan(nhan3(nhan3(coGian(tong.s), H), coGian(1 / (sGan * kk))))); const w = new cv.Mat(), mk = new cv.Mat(), mot = new cv.Mat(tong.gray.rows, tong.gray.cols, cv.CV_8U, new cv.Scalar(255));
    cv.warpPerspective(tong.gray, w, M, new cv.Size(KW, KH), cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, cv.BORDER_CONSTANT, new cv.Scalar(0)); cv.warpPerspective(mot, mk, M, new cv.Size(KW, KH), cv.INTER_NEAREST | cv.WARP_INVERSE_MAP, cv.BORDER_CONSTANT, new cv.Scalar(0));
    cv.GaussianBlur(w, w, new cv.Size(0, 0), 1.5); M.delete(); mot.delete();
    const a = nho.data, b = w.data, m = mk.data; let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (let i = 0; i < a.length; i++) if (m[i]) { const x = a[i], y = b[i]; n++; sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y; }
    w.delete(); mk.delete(); if (n < 0.3 * a.length) return 0; const ca = saa - sa * sa / n, cb = sbb - sb * sb / n; return ca > 1 && cb > 1 ? (sab - sa * sb / n) / Math.sqrt(ca * cb) : 0; };
  const lap = new cv.Mat(); cv.Laplacian(g, lap, cv.CV_32F); const mu = new cv.Mat(), sd = new cv.Mat(); cv.meanStdDev(lap, mu, sd); const net = sd.data64F[0] ** 2; lap.delete(); mu.delete(); sd.delete();
  const A = doORB(cv, g, opt.diemGan || 3000); g.delete(); const Ag = A.pts.map(v => v / sGan), W = rgba.cols / sGan, Hh = rgba.rows / sGan;
  const dienTich = (q) => { let a = 0; for (let i = 0; i < 4; i++) { const p = q[i], r = q[(i + 1) % 4]; a += p[0] * r[1] - r[0] * p[1]; } return a / 2; };
  const loi = (q) => { let sg = 0; for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4]; const cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]); if (!sg) sg = Math.sign(cr); else if (Math.sign(cr) !== sg) return false; } return true; };
  let tot = null; const DU = opt.du ?? 40, GDU = opt.giongDu ?? 0.6, TOI = opt.toiDa ?? 8;   // thử tối đa TOI ảnh đầu danh sách (ảnh dễ kề)
  lang.forEach((b, k) => {
    if (k >= TOI || !b || !b.H || !b.orb || (tot && tot.n >= DU && tot.gi >= GDU)) return; const m = khop(cv, A, b.orb, 0.8); if (m.length < 20) return;
    const PA = [], PB = []; for (const [i, j] of m) { PA.push(Ag[2 * i], Ag[2 * i + 1]); PB.push(b.orb.pts[2 * j], b.orb.pts[2 * j + 1]); }
    const r = phepChieuRansac(cv, PA, PB, 8); if (!r || r.inl.length < 30) return;
    const H = chuan(nhan3(b.H, r.H)); const q = [[0, 0], [W, 0], [W, Hh], [0, Hh]].map(([x, y]) => chieu(H, x, y)), qb = [[0, 0], [b.w, 0], [b.w, b.h], [0, b.h]].map(([x, y]) => chieu(b.H, x, y));
    const tl = Math.abs(dienTich(q)) / Math.max(1, Math.abs(dienTich(qb))); if (!loi(q) || tl < 0.4 || tl > 2.5) return;   // tứ giác lồi, cỡ gần bằng ảnh bên cạnh
    const gi = giong(H); if (opt.ghi) opt.ghi(`  thử ảnh ${k}: ${r.inl.length} điểm, giống ảnh cả tờ ${gi.toFixed(2)}`); if (gi < (opt.giongMin ?? 0.2)) return;
    if (!tot || gi > tot.gi) tot = { k, n: r.inl.length, H, PA, inl: r.inl, gi };
  });
  const giu = !!opt.giuOrb; nho.delete();
  if (!tot) { A.des.delete(); return { loi: 'không khớp được với ảnh cả tờ, cũng không khớp với ảnh gần nào đã đặt', net }; }
  // phép chiếu tính từ dải chồng hẹp sai dần về phía xa (thử bỏ từng ảnh ra đặt lại: lệch 1-28% bề rộng ảnh ở góc xa): chỉ dùng làm chỗ đoán,
  // rồi khớp lại với ảnh cả tờ trong vùng quanh chỗ đoán (như khi chụp theo ô); khớp được thì dùng kết quả đó
  A.des.delete(); const q = [[0, 0], [W, 0], [W, Hh], [0, Hh]].map(([x, y]) => chieu(tot.H, x, y)); const xs = q.map(p => p[0]), ys = q.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), dx = 0.3 * (x1 - x0), dy = 0.3 * (y1 - y0);
  const r = datAnh(cv, tong, rgba, sGan, { vung: [x0 - dx, y0 - dy, x1 + dx, y1 + dy], giuOrb: giu, diemGan: opt.diemGan });
  if (!r.loi) return { ...r, qua: tot.k, giong: tot.gi, quaTong: true };
  return { loi: 'đoán được chỗ qua ảnh bên cạnh nhưng không khớp lại được với ảnh cả tờ (' + r.loi + ')', net };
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
  const DAI = 2000; const orbs = [], anh2k = [];
  for (let k = 0; k < N; k++) {
    const s = DAI / Math.max(anh[k].w, anh[k].h); const m = await layAnh(k, s); const g = new cv.Mat(); cv.cvtColor(m, g, cv.COLOR_RGBA2GRAY); anh2k.push({ m, s });
    if (anh[k].orb) { g.delete(); orbs.push({ pts: anh[k].orb.pts, des: anh[k].orb.des, muon: true }); } else { const o = doORB(cv, g, 3500); g.delete(); for (let i = 0; i < o.pts.length; i++) o.pts[i] /= s; orbs.push(o); } bao((k + 1) / N * 0.25, 'dò điểm ảnh ' + (k + 1) + '/' + N);
  }
  const tamTong = anh.map(a => chieu(a.H, a.w / 2, a.h / 2)); const caps = [];
  for (let a = 0; a < N; a++) for (let b = a + 1; b < N; b++) {
    // chồng nhau thật? (lưới 9x9 điểm của ảnh b chiếu vào ảnh a: ít nhất 6 điểm nằm trong)
    const Hab = chuan(nhan3(nghich3(anh[a].H), anh[b].H)); let trong = 0;
    for (let i = 0; i <= 8; i++) for (let j = 0; j <= 8; j++) { const [x, y] = chieu(Hab, anh[b].w * i / 8, anh[b].h * j / 8); if (x > 0 && x < anh[a].w && y > 0 && y < anh[a].h) trong++; }
    if (trong < 6) continue;
    // chỉ so điểm nằm trong vùng chồng (nới 6%) theo phép chiếu đã có: nhanh gấp nhiều lần so với so cả ảnh (21/12)
    const Hba = nghich3(Hab), oA = trongVung(cv, orbs[a], Hba, anh[b].w, anh[b].h), oB = trongVung(cv, orbs[b], Hab, anh[a].w, anh[a].h);
    const m = oA.pts.length >= 60 && oB.pts.length >= 60 ? khop(cv, oA, oB, 0.8) : []; const PA = [], PB = []; for (const [i, j] of m) { PA.push(oA.pts[2 * i], oA.pts[2 * i + 1]); PB.push(oB.pts[2 * j], oB.pts[2 * j + 1]); } oA.des.delete(); oB.des.delete();
    const tt = opt.ghiThu ? [a, b, trong, oA.pts.length / 2, oB.pts.length / 2, m.length] : null; if (tt) opt.ghiThu.push(tt);   // chạy thử: cặp nào khớp được, rớt ở bước nào
    if (m.length < 20) continue;
    // lọc theo vị trí dự đoán (phép chiếu từ ảnh tổng thể), rồi RANSAC
    const PA2 = [], PB2 = []; const lech = 0.06 * Math.max(anh[a].w, anh[a].h);
    for (let i = 0; i < PA.length / 2; i++) { const [px, py] = chieu(Hab, PB[2 * i], PB[2 * i + 1]); if (Math.hypot(px - PA[2 * i], py - PA[2 * i + 1]) < lech) { PA2.push(PA[2 * i], PA[2 * i + 1]); PB2.push(PB[2 * i], PB[2 * i + 1]); } }
    const r = phepChieuRansac(cv, PA2, PB2, 6); if (tt) tt.push(PA2.length / 2, r ? r.inl.length : 0); if (!r || r.inl.length < 25) continue;
    caps.push({ a, b, P: r.inl.map(i => [PA2[2 * i], PA2[2 * i + 1], PB2[2 * i], PB2[2 * i + 1]]) });
  }
  orbs.forEach(o => { if (!o.muon) o.des.delete(); }); ghi('cặp ảnh gần chồng nhau khớp được: ' + caps.length);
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
  // 4.4 ảnh thu nhỏ trên lưới thô (1/L) của tờ ra: ảnh tổng thể và từng ảnh gần (từ bản 2000 px) để cân sáng, nhãn
  const L = 8, lw = Math.ceil(OW / L), lh = Math.ceil(OH / L), nL = lw * lh;
  const sT = Math.min(1, 1.2 * Math.max(OW, OH) / Math.max(tong.W, tong.H)) * 0.5; const tm = await layTong(sT); const Rt = chuan(nhan3(R, coGian(1 / sT)));
  const thuNho = (mat, Hm) => { const r = new cv.Mat(); const Hd = chuan(nhan3(coGian(1 / L), Hm)); const M = ptPerspective(cv, Hd); cv.warpPerspective(mat, r, M, new cv.Size(lw, lh), cv.INTER_AREA, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0)); M.delete(); return r; };
  const tongNho = thuNho(tm, Rt);
  // độ nét tại chỗ của từng ảnh (|Laplace| trên bản 2000 px, làm mờ), đưa về lưới thô của tờ ra
  let tC = performance.now(); const netCho = anh2k.map((t, k) => { const g = new cv.Mat(); cv.cvtColor(t.m, g, cv.COLOR_RGBA2GRAY); const l = new cv.Mat(); cv.Laplacian(g, l, cv.CV_32F); g.delete(); { const ld = l.data32F; for (let i = 0; i < ld.length; i++) ld[i] = Math.abs(ld[i]); }
    cv.GaussianBlur(l, l, new cv.Size(0, 0), 3); const r = new cv.Mat(); const M = ptPerspective(cv, chuan(nhan3(coGian(1 / L), chuan(nhan3(G[k], coGian(1 / t.s)))))); cv.warpPerspective(l, r, M, new cv.Size(lw, lh), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0)); M.delete(); l.delete();
    cv.GaussianBlur(r, r, new cv.Size(0, 0), 3); const o = new Float32Array(r.data32F); r.delete(); return o; });
  if (opt.doGio) ghi('  độ nét tại chỗ ' + ((performance.now() - tC) / 1000).toFixed(2) + ' s'); tC = performance.now();
  const nho = anh2k.map((t, k) => thuNho(t.m, chuan(nhan3(G[k], coGian(1 / t.s)))));
  if (opt.doGio) ghi('  thu nhỏ ' + ((performance.now() - tC) / 1000).toFixed(2) + ' s'); tC = performance.now();
  // 4.5 cân sáng: hệ số mỗi ảnh mỗi kênh, giải chung theo phần chồng nhau giữa các ảnh (trung bình điểm sáng vừa), neo nhẹ vào ảnh tổng thể
  const gain = [0, 1, 2].map(() => new Float64Array(N).fill(1));
  { const sang = (d, i) => d[4 * i + 3] > 0 && d[4 * i] + d[4 * i + 1] + d[4 * i + 2] > 300;
    // 21/12: mặt nạ điểm sáng vừa và khung bao từng ảnh; mỗi cặp chỉ duyệt phần giao hai khung bao, cả 3 kênh một lượt (cũ: cả tờ, 190 cặp x 3 kênh, chậm gấp 10);
    // duyệt theo đúng thứ tự cũ nên tổng, hệ số như cũ
    const mat = (d) => { const u = new Uint8Array(nL); let x0 = lw, y0 = lh, x1 = -1, y1 = -1; for (let i = 0; i < nL; i++) if (sang(d, i)) { u[i] = 1; const x = i % lw, y = (i / lw) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } return { u, x0, y0, x1, y1, d }; };
    const mk = nho.map(m_ => mat(m_.data)), mt = mat(tongNho.data);
    const tongCap = (P, Q) => { const x0 = Math.max(P.x0, Q.x0), x1 = Math.min(P.x1, Q.x1), y0 = Math.max(P.y0, Q.y0), y1 = Math.min(P.y1, Q.y1); const s_ = [0, 0, 0, 0, 0, 0]; let nn = 0;
      if (x1 >= x0 && y1 >= y0) { const pu = P.u, qu = Q.u, pd = P.d, qd = Q.d; for (let y = y0; y <= y1; y++) for (let i = y * lw + x0, e = y * lw + x1; i <= e; i++) if (pu[i] && qu[i]) { const p4 = 4 * i; s_[0] += pd[p4]; s_[1] += pd[p4 + 1]; s_[2] += pd[p4 + 2]; s_[3] += qd[p4]; s_[4] += qd[p4 + 1]; s_[5] += qd[p4 + 2]; nn++; } }
      return { s_, nn }; };
    const cap = []; for (let a = 0; a < N; a++) for (let b2 = a + 1; b2 < N; b2++) cap.push([a, b2, tongCap(mk[a], mk[b2])]); const voiTong = mk.map(P => tongCap(P, mt));
    for (let c = 0; c < 3; c++) {
      const A = Array.from({ length: N }, () => new Float64Array(N)), bv = new Float64Array(N), WT = 0.05;
      for (const [a, b2, { s_, nn }] of cap) { if (nn < 50) continue; const sa = s_[c] / nn, sb = s_[3 + c] / nn; const w = Math.min(1, nn / 2000); A[a][a] += w * sa * sa; A[b2][b2] += w * sb * sb; A[a][b2] -= w * sa * sb; A[b2][a] -= w * sa * sb; }
      for (let k = 0; k < N; k++) { const { s_, nn } = voiTong[k]; if (nn < 50) { A[k][k] += 1; bv[k] += 1; continue; } const sk = s_[c] / nn, st = s_[3 + c] / nn; A[k][k] += WT * sk * sk; bv[k] += WT * sk * st; }
      const g = giai(A.map(r => Array.from(r)), Array.from(bv), N); for (let k = 0; k < N; k++) gain[c][k] = Math.max(0.6, Math.min(1.6, g[k] || 1));
    } }
  if (opt.doGio) ghi('  giải hệ số ' + ((performance.now() - tC) / 1000).toFixed(2) + ' s');
  ghi('cân sáng: ' + Array.from({ length: N }, (_, k) => [0, 1, 2].map(c => gain[c][k].toFixed(2)).join('/')).join(' '));
  // 4.5b cân sáng tại chỗ (20/12): bóng máy, bóng tay chỉ làm tối. Mỗi ảnh gần (đã nhân hệ số chung) được làm sáng lên tới mức ảnh tổng thể ở chỗ đó
  //      (ảnh tổng thể nhân một hệ số chung = trung vị tỷ lệ ảnh gần/ảnh tổng thể), không bao giờ làm tối đi: ảnh tổng thể có bóng người chụp thì ảnh gần giữ nguyên.
  //      Hệ số tại chỗ tính trên lưới thô, bỏ ô lệch hẳn bản làm trơn (nét lệch vị trí), làm trơn cỡ vài mm, chặn 1..1,8.
  //      Dữ liệu Mat chép ra mảng JS trước: bộ nhớ OpenCV.js nới ra khi tạo Mat mới thì các mảng đọc từ .data trước đó mất (trên trình duyệt trường hệ số ra hằng số).
  const truongSang = opt.sangCho === false ? null : (() => {
    const dt = new Uint8Array(tongNho.data), DK = nho.map(m_ => new Uint8Array(m_.data));
    const gT = [0, 1, 2].map(c => { const v = []; for (let k = 0; k < N; k++) { const dk = DK[k]; for (let i = 0; i < nL; i += 13) if (dk[4 * i + 3] > 0 && dt[4 * i + 3] > 0 && dk[4 * i + c] > 30 && dt[4 * i + c] > 30) v.push(Math.log(dk[4 * i + c] * gain[c][k] / dt[4 * i + c])); } v.sort((p_, q_) => p_ - q_); return v.length ? v[v.length >> 1] : 0; });
    const tron = (Lj, Wj, sig, w_, h_) => { const n = w_ * h_, LW = new Float32Array(n); for (let i = 0; i < n; i++) LW[i] = Lj[i] * Wj[i];
      const t = cv.matFromArray(h_, w_, cv.CV_32F, LW), wm = cv.matFromArray(h_, w_, cv.CV_32F, Wj), a = new cv.Mat(), b = new cv.Mat(), n2 = new cv.Size(Math.ceil(w_ / 2), Math.ceil(h_ / 2)), n1 = new cv.Size(w_, h_);   // làm trơn ở nửa lưới (nhanh gấp khoảng 8 lần)
      cv.resize(t, t, n2, 0, 0, cv.INTER_AREA); cv.resize(wm, wm, n2, 0, 0, cv.INTER_AREA); cv.GaussianBlur(t, a, new cv.Size(0, 0), sig / 2); cv.GaussianBlur(wm, b, new cv.Size(0, 0), sig / 2); cv.resize(a, a, n1, 0, 0, cv.INTER_LINEAR); cv.resize(b, b, n1, 0, 0, cv.INTER_LINEAR);
      const A = a.data32F, B = b.data32F, o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = B[i] > 1e-3 ? A[i] / B[i] : 0; [t, wm, a, b].forEach(m_ => m_.delete()); return o; };
    return DK.map((dk, k) => {   // chỉ tính trong hộp bao vùng ảnh k (cộng lề 12 ô), ngoài hộp lấy hệ số chung
      let X0 = lw, Y0 = lh, X1 = -1, Y1 = -1; for (let i = 0; i < nL; i++) if (dk[4 * i + 3] > 0) { const x = i % lw, y = (i / lw) | 0; if (x < X0) X0 = x; if (x > X1) X1 = x; if (y < Y0) Y0 = y; if (y > Y1) Y1 = y; }
      const ra = [0, 1, 2].map(c => new Float32Array(nL).fill(gain[c][k])); if (X1 < 0) return ra;
      X0 = Math.max(0, X0 - 12); Y0 = Math.max(0, Y0 - 12); X1 = Math.min(lw - 1, X1 + 12); Y1 = Math.min(lh - 1, Y1 + 12); const sw = X1 - X0 + 1, sh = Y1 - Y0 + 1, n = sw * sh;
      for (let c = 0; c < 3; c++) {
        const Lj = new Float32Array(n), Wj = new Float32Array(n), g = gain[c][k], eT = Math.exp(gT[c]);
        for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) { const i = (Y0 + y) * lw + X0 + x, j = y * sw + x; const a = dk[4 * i + 3] > 0 && dt[4 * i + 3] > 0; const vk = dk[4 * i + c] * g, vt = dt[4 * i + c] * eT; const w = a ? Math.min(vk, vt) / 255 : 0; Wj[j] = w > 0.12 ? w : 0; Lj[j] = w > 0.12 ? Math.log((vt + 2) / (vk + 2)) : 0; }
        const tho = tron(Lj, Wj, 6, sw, sh); for (let j = 0; j < n; j++) if (Math.abs(Lj[j] - tho[j]) > 0.15) Wj[j] = 0;
        const max = Math.log(1.8), tinh = tron(Lj, Wj, 3, sw, sh), o = ra[c]; for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) o[(Y0 + y) * lw + X0 + x] = g * Math.exp(Math.max(0, Math.min(max, tinh[y * sw + x])));
      }
      return ra; });
  })();
  if (truongSang) ghi('cân sáng tại chỗ: hệ số (đã gồm hệ số chung) trong vùng mỗi ảnh (5%..95%): ' + truongSang.map((t, k) => { const v = []; const dk = new Uint8Array(nho[k].data); for (let i = 0; i < nL; i += 17) if (dk[4 * i + 3] > 0) v.push(t[1][i]); v.sort((p_, q_) => p_ - q_); return v.length ? v[Math.floor(0.05 * v.length)].toFixed(2) + '..' + v[Math.floor(0.95 * v.length)].toFixed(2) : '-'; }).join(' '));
  // 4.6 nắn cục bộ theo lưới (mỗi ảnh một lưới dịch chuyển trên tờ ra, giải chung bằng điểm khớp giữa các ảnh)
  const capLuoi = opt.lk === false ? caps : chinhCapLK(cv, caps, anh, anh2k, G, OW, OH, ghi, { diem: opt.lkDiem, cua: opt.lkCua, dMax: opt.lkMax, ghiCap: opt.ghiCap });   // luồng quang học + lưới nắn 64 (21/12): bớt chỗ ghép lệch ở cả 3 bộ ảnh
  let luoi = opt.luoi === false ? null : giaiLuoi(capLuoi, G, OW, OH, N, opt, ghi);
  // 4.7 nhãn: ảnh có (khoảng cách tới mép, chặn 1/4 cạnh ngắn) x căn(độ nét) lớn nhất; trọng số hoà = nhãn làm mờ (sigma 1 ô thô = 8 điểm ảnh) x chỗ hợp lệ
  const maxNet = new Float32Array(nL); for (let k = 0; k < N; k++) for (let i = 0; i < nL; i++) if (netCho[k][i] > maxNet[i]) maxNet[i] = netCho[k][i];
  let maxNetSan = 1; { const v = Array.from(maxNet).filter(x => x > 0).sort((p_, q_) => p_ - q_); const san = (v[Math.floor(0.3 * v.length)] || 1) * 0.5; maxNetSan = san; for (let i = 0; i < nL; i++) maxNet[i] = Math.max(maxNet[i], san); for (let k = 0; k < N; k++) for (let i = 0; i < nL; i++) netCho[k][i] = Math.max(netCho[k][i], san * (netCho[k][i] > 0 ? 1 : 0)); }
  // ảnh kém chi tiết hơn bản ra (điểm ảnh ảnh / điểm ảnh tờ ra < 1 ở giữa ảnh, vd ảnh 12 MP chụp xa lẫn với ảnh 50 MP) bị hạ điểm theo bình phương tỷ lệ:
  // chỉ lấp chỗ ảnh chi tiết không phủ (bộ ảnh cùng mức, đủ dpi: hệ số 1, kết quả như cũ)
  const heSoDpi = anh.map((a, k) => { const cx = a.w / 2, cy = a.h / 2, p = chieu(G[k], cx, cy), px = chieu(G[k], cx + 10, cy), py = chieu(G[k], cx, cy + 10);
    const det = Math.abs((px[0] - p[0]) * (py[1] - p[1]) - (px[1] - p[1]) * (py[0] - p[0])) / 100; const r = det > 0 ? 1 / Math.sqrt(det) : 1; return Math.min(1, r) ** 2; });
  if (heSoDpi.some(v => v < 1)) ghi('ảnh kém chi tiết hơn bản ra (hệ số chọn): ' + heSoDpi.map((v, k) => v < 1 ? `ảnh ${k + 1} ${v.toFixed(2)}` : '').filter(Boolean).join(', '));
  const nhan = new Int8Array(nL).fill(-1), diem = new Float32Array(nL);
  for (let k = 0; k < N; k++) {
    const { w, h } = anh[k], cap = 0.25 * Math.min(w, h), b = 0.01 * Math.min(w, h), sn = Math.sqrt(anh[k].net) * heSoDpi[k]; const Hi = Gi[k];
    for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) {
      const X = x * L + L / 2, Y = y * L + L / 2; const d = Hi[6] * X + Hi[7] * Y + Hi[8]; const u = (Hi[0] * X + Hi[1] * Y + Hi[2]) / d, v = (Hi[3] * X + Hi[4] * Y + Hi[5]) / d;
      const kc = Math.min(u - b, v - b, w - b - u, h - b - v); if (kc <= 0) continue; const i = y * lw + x; const sc = Math.min(kc, cap) * sn * (opt.netCho === false ? 1 : 0.35 + 0.65 * netCho[k][i] / maxNet[i]); if (sc > diem[i]) { diem[i] = sc; nhan[i] = k; }
    }
  }
  if (opt.duongNoi !== false && N > 1) chonDuongNoi(cv, nhan, { N, L, lw, lh, anh, anh2k, Gi, luoi, netCho, maxNet, ghi, F: opt.noiF, SC: opt.noiSC, LSH: opt.noiNet });
  if (opt.goLoi) Object.assign(opt.goLoi, { lw, lh, L, nhan: Array.from(nhan), truongSang: truongSang && truongSang.map(t => t.map(c => Array.from(c, v => +v.toFixed(3)))), nho: nho.map(m_ => Array.from(m_.data.filter((_, i) => i % 4 === 1))), tong: Array.from(tongNho.data.filter((_, i) => i % 4 === 1)) });
  let dem = 0; for (let i = 0; i < nL; i++) if (nhan[i] < 0) dem++; ghi(`nhãn xong; chỗ không ảnh gần nào phủ ${(100 * dem / nL).toFixed(1)}% (lấp bằng ảnh tổng thể)`);
  // 4.7b vùng cần soát: (1) chỗ nối lệch / không khớp: so hai ảnh hai bên chỗ nối (bản 2000 px, qua lưới nắn) ở ô 64 điểm ảnh, thử dời +-24, không khớp thì dò xa +-64 điểm ảnh;
  //       (2) chỉ có ảnh cả tờ trong khung bản vẽ; (3) chỗ có nét mà ảnh được chọn mờ hơn hẳn mặt bằng chung
  const tinhSoat = (luoi, phanHoi, SH = opt.soatSH ?? 12, GAN = opt.soatGan ?? 0.01, SW = opt.soatXa ?? 16) => {   // 21/12 (nét gãy): dò gần +-24, dò xa +-64 điểm ảnh tờ ra (trước +-8)
    const B = 64, SC = 0.5, c0 = Math.max(8, SH + 2), cw = Math.round(B * SC), n = cw + 2 * c0;   // miếng ở nửa độ phân giải tờ ra, vùng giữa 32x32, dời +-SH (mặc định 12 = +-24 điểm ảnh tờ ra)
    const mieng = (k, X0, Y0, c0 = Math.max(8, SH + 2), n = cw + 2 * c0) => {   // ảnh k lấy mẫu vào miếng quanh ô (X0, Y0) của tờ ra, xám; null nếu có điểm ngoài ảnh
      const t = anh2k[k], Hi = nghich3(G[k]); const mx = new cv.Mat(n, n, cv.CV_32F), my = new cv.Mat(n, n, cv.CV_32F); const fx = mx.data32F, fy = my.data32F;
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const X = X0 + (i - c0) / SC, Y = Y0 + (j - c0) / SC; let Xs = X, Ys = Y; if (luoi) { const dv = luoi.dich(k, X, Y); Xs -= dv[0]; Ys -= dv[1]; }
        const d = Hi[6] * Xs + Hi[7] * Ys + Hi[8]; fx[j * n + i] = (Hi[0] * Xs + Hi[1] * Ys + Hi[2]) / d * t.s; fy[j * n + i] = (Hi[3] * Xs + Hi[4] * Ys + Hi[5]) / d * t.s; }
      const r = new cv.Mat(); cv.remap(t.m, r, mx, my, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0)); mx.delete(); my.delete();
      const rd = r.data, g = new Float32Array(n * n); let ok = true; for (let q = 0; q < n * n; q++) { if (rd[4 * q + 3] === 0) { ok = false; break; } g[q] = 0.299 * rd[4 * q] + 0.587 * rd[4 * q + 1] + 0.114 * rd[4 * q + 2]; } r.delete(); return ok ? g : null; };
    // tương quan chuẩn hoá (NCC) của vùng giữa w_ x w_ (lề c_) của a với vùng dời (dx, dy) của b. 21/12: tính sẵn a trừ trung bình và chuẩn của a,
    // tổng b, b bình phương theo ảnh tích phân của b (mỗi miếng một lần), mỗi chỗ dời chỉ còn tổng tích a x b (cũ: 5 tổng mỗi chỗ dời, chậm gấp 3)
    const bangA = new WeakMap(), bangB = new WeakMap();
    const nccG = (a, b, n_, c_, w_, dx, dy) => { const m = w_ * w_;
      let A = bangA.get(a); if (!A) { let s_ = 0; for (let j = 0; j < w_; j++) for (let i = 0; i < w_; i++) s_ += a[(c_ + j) * n_ + c_ + i]; const tb = s_ / m, ac = new Float64Array(m); let q2 = 0;
        for (let j = 0; j < w_; j++) for (let i = 0; i < w_; i++) { const v = a[(c_ + j) * n_ + c_ + i] - tb; ac[j * w_ + i] = v; q2 += v * v; } A = { ac, q2 }; bangA.set(a, A); }
      const N1 = n_ + 1; let B = bangB.get(b); if (!B) { const I1 = new Float64Array(N1 * N1), I2 = new Float64Array(N1 * N1);
        for (let y = 0; y < n_; y++) { let r1 = 0, r2 = 0; for (let x = 0; x < n_; x++) { const v = b[y * n_ + x]; r1 += v; r2 += v * v; I1[(y + 1) * N1 + x + 1] = I1[y * N1 + x + 1] + r1; I2[(y + 1) * N1 + x + 1] = I2[y * N1 + x + 1] + r2; } }
        B = { I1, I2 }; bangB.set(b, B); }
      const ac = A.ac; let sab = 0; for (let j = 0; j < w_; j++) { const rb = (c_ + j + dy) * n_ + c_ + dx, ra = j * w_; for (let i = 0; i < w_; i++) sab += ac[ra + i] * b[rb + i]; }
      const x0 = c_ + dx, y0 = c_ + dy, x1 = x0 + w_, y1 = y0 + w_, I1 = B.I1, I2 = B.I2;
      const sb = I1[y1 * N1 + x1] - I1[y0 * N1 + x1] - I1[y1 * N1 + x0] + I1[y0 * N1 + x0], sbb = I2[y1 * N1 + x1] - I2[y0 * N1 + x1] - I2[y1 * N1 + x0] + I2[y0 * N1 + x0];
      const ca = A.q2, cb = sbb - sb * sb / m; return ca > 1 && cb > 1 ? sab / Math.sqrt(ca * cb) : 0; };
    const ncc = (a, b, dx, dy) => nccG(a, b, n, c0, cw, dx, dy);
    const nho2 = (g, n_) => { const h = n_ >> 1, o = new Float32Array(h * h); for (let j = 0; j < h; j++) for (let i = 0; i < h; i++) o[j * h + i] = 0.25 * (g[2 * j * n_ + 2 * i] + g[2 * j * n_ + 2 * i + 1] + g[(2 * j + 1) * n_ + 2 * i] + g[(2 * j + 1) * n_ + 2 * i + 1]); return o; };
    // dò xa (21/12, giấy gồ ở nếp gấp: hai ảnh lệch tới 50-60 điểm ảnh): chỗ dò gần không khớp thì dò +-4SW điểm ảnh tờ ra ở 1/4 độ phân giải rồi chỉnh ở 1/2;
    // chỉ nhận khi khớp rõ (từ 0,75, hơn chỗ không dời từ 0,3) và đỉnh khác hẳn đỉnh thứ hai (bảng, chữ lặp dễ khớp nhầm)
    const doXa = (ka, kb, X0, Y0, n0) => {
      const cx = 2 * SW + 2, nx = cw + 2 * cx; const qa = mieng(ka, X0, Y0, cx, nx); if (!qa) return null; const qb = mieng(kb, X0, Y0, cx, nx); if (!qb) return null;
      const ha = nho2(qa, nx), hb = nho2(qb, nx), n2 = nx >> 1, c2 = cx >> 1, w2 = cw >> 1, D = 2 * SW + 1, V = new Float32Array(D * D); let best = -2;
      for (let dy = -SW; dy <= SW; dy++) for (let dx = -SW; dx <= SW; dx++) { const v = nccG(ha, hb, n2, c2, w2, dx, dy); V[(dy + SW) * D + dx + SW] = v; if (v > best) best = v; }
      let bx = 0, by = 0, r2 = Infinity; for (let dy = -SW; dy <= SW; dy++) for (let dx = -SW; dx <= SW; dx++) if (V[(dy + SW) * D + dx + SW] >= best - 0.01 && dx * dx + dy * dy < r2) { r2 = dx * dx + dy * dy; bx = dx; by = dy; }
      let v2 = -2; for (let dy = -SW; dy <= SW; dy++) for (let dx = -SW; dx <= SW; dx++) if ((dx - bx) ** 2 + (dy - by) ** 2 > 9 && V[(dy + SW) * D + dx + SW] > v2) v2 = V[(dy + SW) * D + dx + SW];
      let nbx = -2, fx = 0, fy = 0; for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const v = nccG(qa, qb, nx, cx, cw, 2 * bx + dx, 2 * by + dy); if (v > nbx) { nbx = v; fx = 2 * bx + dx; fy = 2 * by + dy; } }
      if (opt.luuXa && opt.luuXa.length < 600) opt.luuXa.push({ ka, kb, X0, Y0, n0, best, v2, bx, by, nb: nbx, fx, fy, nx, qa: Array.from(qa, Math.round), qb: Array.from(qb, Math.round) });   // gỡ lỗi
      if (nbx >= (opt.xaNguong ?? 0.75) && nbx - n0 >= 0.3 && best - v2 >= 0.1) return { nb: nbx, dx: fx, dy: fy };
      // nét thẳng dài (21/12 chiều, A55: khung, đường kẻ gãy 30-50 điểm ảnh): khớp đều dọc theo nét nên không có đỉnh riêng, chỉ biết độ dời vuông góc với nét.
      // Các chỗ khớp gần đỉnh (kém dưới 0,1) nằm trên một dải mảnh (độ lệch chuẩn theo chiều ngang dải đến 1,5 ô 1/4): lấy độ dời vuông góc với dải
      // (dọc nét coi như không dời, như dò gần); nhiều dải song song, mảng rộng (bảng, chữ lặp) thì dải không mảnh: bỏ như cũ
      if (opt.xaDai === false) return null;
      let sN = 0, sX = 0, sY = 0, sXX = 0, sYY = 0, sXY = 0;
      for (let dy = -SW; dy <= SW; dy++) for (let dx = -SW; dx <= SW; dx++) if (V[(dy + SW) * D + dx + SW] >= best - 0.1) { sN++; sX += dx; sY += dy; sXX += dx * dx; sYY += dy * dy; sXY += dx * dy; }
      const mX = sX / sN, mY = sY / sN, cxx = sXX / sN - mX * mX, cyy = sYY / sN - mY * mY, cxy = sXY / sN - mX * mY;
      const tr = cxx + cyy, dt = Math.sqrt(Math.max(0, (cxx - cyy) ** 2 / 4 + cxy * cxy)), lMin = tr / 2 - dt;
      if (Math.sqrt(Math.max(0, lMin)) > 1.5 || Math.sqrt(tr / 2 + dt) < 3) return null;   // không mảnh, hoặc gọn một chỗ (không phải dải: đã xét ở trên)
      let ux = Math.abs(cxy) > 1e-9 ? lMin - cyy : (cxx <= cyy ? 1 : 0), uy = Math.abs(cxy) > 1e-9 ? cxy : (cxx <= cyy ? 0 : 1); const un = Math.hypot(ux, uy); ux /= un; uy /= un;   // pháp tuyến dải (vectơ riêng trị nhỏ)
      let pb_ = -2, px = 0, py = 0; for (let dy = -SW; dy <= SW; dy++) for (let dx = -SW; dx <= SW; dx++) if (V[(dy + SW) * D + dx + SW] > pb_) { pb_ = V[(dy + SW) * D + dx + SW]; px = dx; py = dy; }
      // độ khớp lấy ở đỉnh (chỉnh ở 1/2 quanh đỉnh), độ dời đưa về chỉ lấy phần vuông góc với dải (điểm trên dải gần không dời nhất)
      let nr = -2, hx = 0, hy = 0; for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const qx = 2 * px + dx, qy = 2 * py + dy; if (Math.abs(qx) > cx || Math.abs(qy) > cx) continue; const v = nccG(qa, qb, nx, cx, cw, qx, qy); if (v > nr) { nr = v; hx = qx; hy = qy; } }
      const t = hx * ux + hy * uy, gx = Math.round(t * ux), gy = Math.round(t * uy);
      if (opt.luuXa && opt.luuXa.length) Object.assign(opt.luuXa[opt.luuXa.length - 1], { dai: [ux, uy, Math.sqrt(Math.max(0, lMin)), nr, gx, gy] });
      return nr >= 0.75 && nr - n0 >= 0.3 ? { nb: nr, dx: gx, dy: gy, dai: true } : null; };
    const dl = (a) => { let s_ = 0, s2 = 0; for (let j = 0; j < cw; j++) for (let i = 0; i < cw; i++) { const v = a[(c0 + j) * n + c0 + i]; s_ += v; s2 += v * v; } const m = cw * cw; return Math.sqrt(Math.max(0, s2 / m - (s_ / m) ** 2)); };
    const CB = B / L, bwc = Math.ceil(lw / CB), bhc = Math.ceil(lh / CB); const co = new Int8Array(bwc * bhc), lechBlk = new Float32Array(bwc * bhc);   // 1 lệch, 2 không khớp
    let nSo = 0; const dichDo = []; const GS = { mieng: 0, do: 0, xa: 0 }, tS0 = performance.now();
    for (let by_ = 0; by_ < bhc; by_++) for (let bx_ = 0; bx_ < bwc; bx_++) {
      const dem2 = new Map();
      for (let y = by_ * CB; y < Math.min(lh, (by_ + 1) * CB); y++) for (let x = bx_ * CB; x < Math.min(lw, (bx_ + 1) * CB); x++) { const a_ = nhan[y * lw + x]; if (a_ < 0) continue;
        for (const [nx, ny] of [[x + 1, y], [x, y + 1]]) { if (nx >= lw || ny >= lh) continue; const b_ = nhan[ny * lw + nx]; if (b_ < 0 || b_ === a_) continue; const key = Math.min(a_, b_) * 100 + Math.max(a_, b_); dem2.set(key, (dem2.get(key) || 0) + 1); } }
      if (!dem2.size) continue; let key = 0, mx_ = 0; for (const [k_, v] of dem2) if (v > mx_) { mx_ = v; key = k_; }
      const ka = Math.floor(key / 100), kb = key % 100; const X0 = bx_ * B, Y0 = by_ * B;
      let tS = performance.now(); const pa = mieng(ka, X0, Y0); if (!pa) continue; const pb = mieng(kb, X0, Y0); if (!pb) continue; if (opt.doGio) { GS.mieng += performance.now() - tS; tS = performance.now(); }
      if (dl(pa) < 8 || dl(pb) < 8) continue;   // không có nét: lệch cũng không thấy
      nSo++; if (opt.luuDG && SH === opt.danhGiaSH) opt.luuDG.push({ ka, kb, X0, Y0, n, pa: Array.from(pa, Math.round), pb: Array.from(pb, Math.round) });   // chạy thử: miếng để đo chỗ nối
      const n0 = ncc(pa, pb, 0, 0); let nb = n0, bdx = 0, bdy = 0;
      if (!GAN) { for (let dy = -SH; dy <= SH; dy++) for (let dx = -SH; dx <= SH; dx++) { if (!dx && !dy) continue; const v = ncc(pa, pb, dx, dy); if (v > nb) { nb = v; bdx = dx; bdy = dy; } } }
      else {   // dò rộng: đường thẳng dài khớp đều dọc theo nó; trong các chỗ khớp gần bằng đỉnh (kém dưới GAN), lấy chỗ dời ít nhất (vuông góc với nét)
        const V = new Float32Array((2 * SH + 1) ** 2); for (let dy = -SH; dy <= SH; dy++) for (let dx = -SH; dx <= SH; dx++) { const v = dx || dy ? ncc(pa, pb, dx, dy) : n0; V[(dy + SH) * (2 * SH + 1) + dx + SH] = v; if (v > nb) nb = v; }
        let r2 = Infinity; for (let dy = -SH; dy <= SH; dy++) for (let dx = -SH; dx <= SH; dx++) if (V[(dy + SH) * (2 * SH + 1) + dx + SH] >= nb - GAN && dx * dx + dy * dy < r2) { r2 = dx * dx + dy * dy; bdx = dx; bdy = dy; } }
      if (opt.doGio) { GS.do += performance.now() - tS; tS = performance.now(); }
      let xa = null; if (SW && nb < 0.6) { xa = doXa(ka, kb, X0, Y0, n0); if (xa) { nb = xa.nb; bdx = xa.dx; bdy = xa.dy; } }
      if (opt.doGio) { GS.xa += performance.now() - tS; }
      // tinh chỉnh dưới 1 điểm ảnh (parabol theo từng trục quanh đỉnh)
      let fdx = bdx, fdy = bdy; if (!xa && Math.abs(bdx) < SH && Math.abs(bdy) < SH) { const c_ = nb, l_ = ncc(pa, pb, bdx - 1, bdy), r_ = ncc(pa, pb, bdx + 1, bdy), u_ = ncc(pa, pb, bdx, bdy - 1), d_ = ncc(pa, pb, bdx, bdy + 1);
        const ex = l_ - 2 * c_ + r_, ey = u_ - 2 * c_ + d_; if (ex < 0) fdx += Math.max(-0.5, Math.min(0.5, 0.5 * (l_ - r_) / ex)); if (ey < 0) fdy += Math.max(-0.5, Math.min(0.5, 0.5 * (u_ - d_) / ey)); }
      const dich = Math.hypot(fdx, fdy) / SC; const i_ = by_ * bwc + bx_; dichDo.push(dich); if (opt.thongKeSoat) opt.thongKeSoat.push([+n0.toFixed(3), +nb.toFixed(3), +dich.toFixed(2), bdx, bdy, X0, Y0, +Math.min(dl(pa), dl(pb)).toFixed(1), ka, kb, SH, xa ? 1 : 0]); if (opt.luuMieng && n0 < 0.3 && opt.luuMieng.length < 16) opt.luuMieng.push({ ka, kb, X0, Y0, n0, nb, n, pa: Array.from(pa), pb: Array.from(pb) });
      // lệch thấy được: dời khớp nhất từ 6 điểm ảnh tờ ra (0,75 mm ở 200 dpi) và dời xong khớp hẳn hơn; không khớp: dời cách nào cũng không giống (thường do lệch quá 8 điểm ảnh, mờ khác nhau, bóng, tay)
      if (phanHoi && nb >= 0.7 && dich >= 2.5 && (xa || dich <= Math.max(12, 1.5 * SH / SC))) phanHoi.push({ ka, kb, X: X0 + B / 2, Y: Y0 + B / 2, sx: fdx / SC, sy: fdy / SC });
      if (nb >= 0.85 && dich >= (opt.lechSoat ?? 8) && nb - n0 >= 0.4 && n0 <= 0.45) { co[i_] = 1; lechBlk[i_] = dich; }   // ngưỡng chặt: đã đối chiếu bằng mắt, ô bị báo phần lớn lệch thấy được
      else if (nb < 0.4 && n0 < 0.4) co[i_] = 2;
    }
    // ô thô: chỉ ảnh cả tờ (trong khung bản vẽ) ; mờ (có nét, ảnh chọn mờ dưới 0,35 trung vị)
    // có nét: độ nét lớn nhất tại chỗ từ trung vị các ô trong khung trở lên (giấy trắng, vân giấy bị loại)
    const trongKhung = (i) => { const X = (i % lw) * L, Y = ((i / lw) | 0) * L; return X >= le && Y >= le && X <= le + OWk && Y <= le + OHk; };
    const mk = []; for (let i = 0; i < nL; i++) if (trongKhung(i) && maxNet[i] > 0) mk.push(maxNet[i]); mk.sort((p_, q_) => p_ - q_); const coNet = mk[mk.length >> 1] || 1;
    const cn = []; for (let i = 0; i < nL; i++) if (nhan[i] >= 0 && maxNet[i] >= coNet) cn.push(netCho[nhan[i]][i]); cn.sort((p_, q_) => p_ - q_); const medN = cn[cn.length >> 1] || 1;
    const loaiO = new Int8Array(nL); for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) { const i = y * lw + x, X = x * L, Y = y * L; if (X < le || Y < le || X > le + OWk || Y > le + OHk) continue;
      if (nhan[i] < 0) loaiO[i] = 3; else if (maxNet[i] >= coNet && netCho[nhan[i]][i] < 0.4 * medN) loaiO[i] = 4; }
    // gộp thành vùng: theo loại, nới 2 ô thô, thành phần liên thông, khung bao; bỏ vùng mờ / chỉ ảnh cả tờ quá nhỏ
    const vung = []; const tenLoai = { 1: 'lech', 2: 'khac', 3: 'tong', 4: 'mo' };
    for (const lo of [1, 2]) {   // theo ô 64 điểm ảnh: thành phần liền kề, khung bao, vùng dài chia khúc 6 x 6 ô
      const m = cv.Mat.zeros(bhc, bwc, cv.CV_8U); const md_ = m.data; let co_ = false; for (let i = 0; i < bwc * bhc; i++) if (co[i] === lo) { md_[i] = 255; co_ = true; } if (!co_) { m.delete(); continue; }
      const lab = new cv.Mat(), st = new cv.Mat(), tm_ = new cv.Mat(); const nc = cv.connectedComponentsWithStats(m, lab, st, tm_, 8, cv.CV_32S); const ld = lab.data32S;
      for (let c = 1; c < nc; c++) { const x = st.intAt(c, 0), y = st.intAt(c, 1), w_ = st.intAt(c, 2), h_ = st.intAt(c, 3);
        for (let ty = y; ty < y + h_; ty += 6) for (let tx = x; tx < x + w_; tx += 6) { let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1, dmax = 0;
          for (let yy = ty; yy < Math.min(y + h_, ty + 6); yy++) for (let xx = tx; xx < Math.min(x + w_, tx + 6); xx++) { const bi = yy * bwc + xx; if (ld[bi] !== c) continue; x0 = Math.min(x0, xx); y0 = Math.min(y0, yy); x1 = Math.max(x1, xx); y1 = Math.max(y1, yy); dmax = Math.max(dmax, lechBlk[bi]); }
          if (x1 >= 0) vung.push({ loai: tenLoai[lo], x: x0 * B, y: y0 * B, w: (x1 - x0 + 1) * B, h: (y1 - y0 + 1) * B, lech: +dmax.toFixed(1) }); } }
      m.delete(); lab.delete(); st.delete(); tm_.delete(); }
    for (const lo of [3, 4]) { const m = cv.Mat.zeros(lh, lw, cv.CV_8U); const md_ = m.data; let co_ = false; for (let i = 0; i < nL; i++) if (loaiO[i] === lo) { md_[i] = 255; co_ = true; } if (!co_) { m.delete(); continue; }
      cv.dilate(m, m, cv.Mat.ones(5, 5, cv.CV_8U)); const lab = new cv.Mat(), st = new cv.Mat(), tm_ = new cv.Mat(); const nc = cv.connectedComponentsWithStats(m, lab, st, tm_, 8, cv.CV_32S);
      for (let c = 1; c < nc; c++) { const x = st.intAt(c, 0), y = st.intAt(c, 1), w_ = st.intAt(c, 2), h_ = st.intAt(c, 3), ar = st.intAt(c, 4); if (ar < (lo === 4 ? 250 : 60)) continue; vung.push({ loai: tenLoai[lo], x: x * L, y: y * L, w: w_ * L, h: h_ * L, lech: 0 }); }
      m.delete(); lab.delete(); st.delete(); tm_.delete(); }
    if (opt.doGio) ghi('  soát: ' + JSON.stringify(Object.fromEntries(Object.entries({ ...GS, tong: performance.now() - tS0 }).map(([a, b]) => [a, +(b / 1000).toFixed(2)]))));
    const demL = (t) => vung.filter(v => v.loai === t).length;
    const sx_ = dichDo.slice().sort((p_, q_) => p_ - q_); let nL1 = 0, nL2 = 0; for (const v of co) { if (v === 1) nL1++; if (v === 2) nL2++; }
    ghi(`vùng cần soát: so ${nSo} ô ở chỗ nối (dời khớp nhất trung vị ${(sx_[sx_.length >> 1] || 0).toFixed(1)}, 90% ${(sx_[Math.floor(0.9 * sx_.length)] || 0).toFixed(1)} điểm ảnh; ${nL1} ô lệch, ${nL2} ô không khớp); ${demL('lech')} vùng ghép lệch, ${demL('khac')} vùng hai ảnh khác nhau, ${demL('tong')} vùng chỉ có ảnh cả tờ, ${demL('mo')} vùng mờ`);
    return vung;
  };
  // phản hồi (21/12): đường thẳng dài (khung, đường kẻ) ít góc nên luồng quang học không có điểm, lưới nắn không biết chỗ lệch; chỗ nối nào so được rõ
  // (khớp nhất từ 0,7, dời 2,5-12 điểm ảnh) thì lấy chính độ dời đó làm điểm khớp thêm (nặng gấp 4), giải lại lưới nắn rồi mới hoà; đường nối giữ nguyên
  const phanHoi = opt.phanHoi === false || !luoi ? null : [];
  let soat = opt.soat === false && !phanHoi ? [] : tinhSoat(luoi, phanHoi);
  // vòng sau bắt các chỗ vòng trước đưa về tầm đo. 21/12 chiều (A55, giấy gồ ở nếp gấp): 4 vòng (trước 2), từ vòng 2 dừng sớm khi còn dưới 10 chỗ;
  // 3 bộ A55: chỗ nối còn lệch từ 12 điểm ảnh 54 -> 32 (cùng sửa nét thẳng dài ở dò xa), mỗi vòng thêm khoảng 8 giây (Node máy nhà)
  const VONG = opt.phanHoiVong ?? 4; let capThem = [];
  for (let vong = 0; phanHoi && phanHoi.length >= (vong ? 10 : 1) && vong < VONG; vong++) {
    const them = phanHoi.map(({ ka, kb, X, Y, sx, sy }) => { const da = luoi.dich(ka, X, Y), db = luoi.dich(kb, X + sx, Y + sy); const pa = chieu(Gi[ka], X - da[0], Y - da[1]), pb = chieu(Gi[kb], X + sx - db[0], Y + sy - db[1]); return { a: ka, b: kb, P: [0, 1, 2, 3].map(() => [pa[0], pa[1], pb[0], pb[1]]) }; });
    capThem = capThem.concat(them); ghi(`phản hồi chỗ nối${VONG > 1 ? ' vòng ' + (vong + 1) : ''}: ${phanHoi.length} chỗ đo được độ dời, giải lại lưới nắn`); luoi = giaiLuoi([...capLuoi, ...capThem], G, OW, OH, N, opt, ghi);
    phanHoi.length = 0; soat = opt.soat === false && vong === VONG - 1 ? [] : tinhSoat(luoi, vong < VONG - 1 ? phanHoi : null);
  }
  if (opt.soat === false) soat = [];
  if (opt.danhGiaSH && luoi) { ghi(`đánh giá chỗ nối (dò +-${2 * opt.danhGiaSH} điểm ảnh):`); tinhSoat(luoi, null, opt.danhGiaSH, 0.01); }   // chỉ để so các cách (chạy thử)
  anh2k.forEach(t => t.m.delete());
  const SIGHOA = opt.sigHoa ?? 1; const trongSo = [];
  for (let k = 0; k < N; k++) { const m = new cv.Mat(lh, lw, cv.CV_32F); { const md_ = m.data32F; for (let i = 0; i < nL; i++) md_[i] = nhan[i] === k ? 1 : 0; } if (SIGHOA > 0) cv.GaussianBlur(m, m, new cv.Size(0, 0), SIGHOA);
    const w = new Float32Array(nL), nd = nho[k].data, md2 = m.data32F; for (let i = 0; i < nL; i++) w[i] = nd[4 * i + 3] > 0 ? md2[i] : 0; m.delete(); trongSo.push(w); }
  nho.forEach(m => m.delete());
  // 4.8 ảnh ra (RGBA): nền là ảnh tổng thể ở chỗ không ảnh gần nào có trọng số
  const out = new Uint8ClampedArray(OW * OH * 4); const tong0 = new Uint8Array(nL); for (let i = 0; i < nL; i++) { let t = 0; for (let k = 0; k < N; k++) t += trongSo[k][i]; tong0[i] = t < 1e-3 ? 1 : 0; }
  { const D = 512; for (let y0 = 0; y0 < OH; y0 += D) {
      const hh = Math.min(D, OH - y0); let can = false; for (let y = Math.floor(y0 / L); y < Math.min(lh, Math.ceil((y0 + hh) / L)) && !can; y++) for (let x = 0; x < lw; x++) if (tong0[y * lw + x]) { can = true; break; }
      if (!can) continue; const r = new cv.Mat(); const M = ptPerspective(cv, chuan(nhan3(dichChuyen(0, -y0), Rt))); cv.warpPerspective(tm, r, M, new cv.Size(OW, hh), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(255, 255, 255, 255)); M.delete();
      const rd = r.data; for (let y = 0; y < hh; y++) { const ly = Math.min(lh - 1, Math.floor((y0 + y) / L)) * lw; for (let x = 0; x < OW; x++) { const i = (y * OW + x) * 4, o = ((y0 + y) * OW + x) * 4; out[o] = rd[i]; out[o + 1] = rd[i + 1]; out[o + 2] = rd[i + 2]; out[o + 3] = 255; } } r.delete();
    } }
  tm.delete(); tongNho.delete();
  // 4.9 từng ảnh gần: lấy mẫu ảnh gốc một lần qua (lưới nắn + phép chiếu), hoà theo trọng số tích luỹ (trung bình có trọng số tuần tự), nhân hệ số sáng
  const Wacc = new Float32Array(nL); const bil = (arr, fx, fy) => { const x0 = Math.max(0, Math.min(lw - 1, fx | 0)), y0 = Math.max(0, Math.min(lh - 1, fy | 0)), x1 = Math.min(lw - 1, x0 + 1), y1 = Math.min(lh - 1, y0 + 1), ax = Math.max(0, Math.min(1, fx - x0)), ay = Math.max(0, Math.min(1, fy - y0)); return (arr[y0 * lw + x0] * (1 - ax) + arr[y0 * lw + x1] * ax) * (1 - ay) + (arr[y1 * lw + x0] * (1 - ax) + arr[y1 * lw + x1] * ax) * ay; };
  const GIO = opt.doGio ? {} : null, gio = (ten, t0) => { if (GIO) GIO[ten] = (GIO[ten] || 0) + performance.now() - t0; return performance.now(); };
  for (let k = 0; k < N; k++) {
    const w = trongSo[k]; let x0 = lw, y0 = lh, x1 = -1, y1 = -1;
    for (let i = 0; i < nL; i++) if (w[i] > 1e-4) { const x = i % lw, y = (i / lw) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) continue;
    const bx = Math.max(0, (x0 - 1) * L), by = Math.max(0, (y0 - 1) * L), bw = Math.min(OW, (x1 + 2) * L) - bx, bh = Math.min(OH, (y1 + 2) * L) - by;
    const c1 = chieu(G[k], 0, anh[k].h / 2), c2 = chieu(G[k], anh[k].w, anh[k].h / 2); const sk = Math.min(1, 1.2 * Math.hypot(c2[0] - c1[0], c2[1] - c1[1]) / anh[k].w);
    let tg = performance.now(); const m = await layAnh(k, sk); tg = gio('đọc ảnh', tg); const Hi = nghich3(chuan(nhan3(G[k], coGian(1 / sk)))); const g0 = gain[0][k], g1 = gain[1][k], g2 = gain[2][k];
    // theo dải: bản đồ lấy mẫu (lưới nắn + phép chiếu) và tỷ lệ hoà tính ở lưới thưa 8 điểm ảnh rồi phóng (song tuyến), hoà bằng OpenCV
    const D = 256, Q = 8, gwq = Math.ceil(bw / Q) + 2; const gs = new cv.Mat(1, 1, cv.CV_32FC4, new cv.Scalar(g0, g1, g2, 1));
    for (let yy = 0; yy < bh; yy += D) {
      const hh = Math.min(D, bh - yy), Y0 = by + yy, ghq = Math.ceil(hh / Q) + 2;
      const TS = truongSang && truongSang[k], sg = TS ? [0, 1, 2].map(() => new cv.Mat(ghq, gwq, cv.CV_32F)) : null;   // cấp phát hết Mat rồi mới lấy mảng dữ liệu
      const sx = new cv.Mat(ghq, gwq, cv.CV_32F), sy = new cv.Mat(ghq, gwq, cv.CV_32F), sa = new cv.Mat(ghq, gwq, cv.CV_32F); const fx = sx.data32F, fy = sy.data32F, fa = sa.data32F, SG = sg && sg.map(m_ => m_.data32F);
      for (let jq = 0; jq < ghq; jq++) { const Y = Y0 + Q * (jq - 1) + (Q - 1) / 2; for (let iq = 0; iq < gwq; iq++) { const X = bx + Q * (iq - 1) + (Q - 1) / 2; let Xs = X, Ys = Y;
          if (luoi) { const dv = luoi.dich(k, X, Y); Xs -= dv[0]; Ys -= dv[1]; }
          const d = Hi[6] * Xs + Hi[7] * Ys + Hi[8]; const t = jq * gwq + iq; fx[t] = (Hi[0] * Xs + Hi[1] * Ys + Hi[2]) / d; fy[t] = (Hi[3] * Xs + Hi[4] * Ys + Hi[5]) / d;
          const fxL = X / L - 0.5, fyL = Y / L - 0.5, wk = bil(w, fxL, fyL); fa[t] = wk > 1e-5 ? wk / (bil(Wacc, fxL, fyL) + wk) : 0; if (SG) for (let c = 0; c < 3; c++) SG[c][t] = bil(TS[c], fxL, fyL); } }
      tg = gio('bản đồ JS', tg); const big = (a) => { const r = new cv.Mat(); cv.resize(a, r, new cv.Size(gwq * Q, ghq * Q), 0, 0, cv.INTER_LINEAR); a.delete(); const v = r.roi(new cv.Rect(Q, Q, bw, hh)); const c = v.clone(); const o = new cv.Mat(); c.copyTo(o); v.delete(); c.delete(); r.delete(); return o; };
      const mx = big(sx), my = big(sy), al = big(sa); tg = gio('phóng bản đồ', tg);
      const r = new cv.Mat(); cv.remap(m, r, mx, my, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0)); mx.delete(); my.delete(); tg = gio('remap', tg);   // thử bản đồ số nguyên (21/12): nhanh hơn 1/3 nhưng sau làm đẹp 20% điểm khác cũ (bước đẩy trắng khuếch đại lệch 1 mức): bỏ
      // tỷ lệ hoà = al x (điểm hợp lệ: kênh alpha của ảnh nắn) ; ra = cũ + (mới x hệ số sáng - cũ) x tỷ lệ
      const kc = new cv.MatVector(); cv.split(r, kc); const va = new cv.Mat(); kc.get(3).convertTo(va, cv.CV_32F, 1 / 255); kc.delete(); cv.multiply(al, va, al); va.delete();
      const old = new cv.Mat(hh, bw, cv.CV_8UC4); { const od = old.data; for (let y = 0; y < hh; y++) od.set(out.subarray(((Y0 + y) * OW + bx) * 4, ((Y0 + y) * OW + bx + bw) * 4), y * bw * 4); }
      const nf = new cv.Mat(), of = new cv.Mat(); r.convertTo(nf, cv.CV_32FC4); old.convertTo(of, cv.CV_32FC4); r.delete();
      if (sg) { const v4 = new cv.MatVector(); const gb = sg.map(big); gb.forEach(m_ => v4.push_back(m_)); const mot = new cv.Mat(hh, bw, cv.CV_32F, new cv.Scalar(1)); v4.push_back(mot); const gm = new cv.Mat(); cv.merge(v4, gm); v4.delete(); gb.forEach(m_ => m_.delete()); mot.delete(); cv.multiply(nf, gm, nf); gm.delete(); }
      else { const gm = new cv.Mat(hh, bw, cv.CV_32FC4, new cv.Scalar(g0, g1, g2, 1)); cv.multiply(nf, gm, nf); gm.delete(); }
      cv.subtract(nf, of, nf); const a4 = new cv.MatVector(); a4.push_back(al); a4.push_back(al); a4.push_back(al); a4.push_back(al); const al4 = new cv.Mat(); cv.merge(a4, al4); a4.delete(); al.delete();
      cv.multiply(nf, al4, nf); al4.delete(); cv.add(of, nf, of); nf.delete(); of.convertTo(old, cv.CV_8UC4); of.delete();
      { const od = old.data; for (let y = 0; y < hh; y++) { const o0 = ((Y0 + y) * OW + bx) * 4; out.set(od.subarray(y * bw * 4, (y + 1) * bw * 4), o0); } }
      old.delete(); tg = gio('hoà (số thực)', tg);
    }
    gs.delete();
    m.delete(); for (let i = 0; i < nL; i++) Wacc[i] += w[i]; bao(0.3 + 0.55 * (k + 1) / N, 'ghép ảnh ' + (k + 1) + '/' + N);
  }
  ghi('ghép các ảnh xong' + (GIO ? ' ' + JSON.stringify(Object.fromEntries(Object.entries(GIO).map(([a, b]) => [a, +(b / 1000).toFixed(1)]))) : ''));
  // 4.7 làm đẹp: nền giấy về trắng (chống vệt nếp gấp, giữ màu tô), đẩy mức đen trắng, xoá vệt xám nhạt, làm nét
  if (opt.lamDep !== false && opt.lamDep !== 'tho') { const tt = lamDep(cv, out, OW, OH, opt); ghi('làm đẹp xong (nền trắng, chống nếp gấp, làm nét): ' + JSON.stringify(tt)); }
  else if (opt.lamDep !== 'tho') { lamPhangCu(cv, out, OW, OH, L, lw, lh); ghi('làm phẳng nền (kiểu cũ)'); }   // 'tho': để nguyên bản ghép (chạy thử bước làm đẹp riêng)
  ghi(`xong: ${OW}x${OH} (${dpi} dpi, khổ ${khoMm} mm)`); bao(1, 'xong');
  return { out, OW, OH, log, saiDau, saiCuoi, nCap: caps.length, soat, luoiTk: luoi ? luoi.tk : null, tkSoat: opt.thongKeSoat, mieng: opt.luuMieng, luuXa: opt.luuXa, luuDG: opt.luuDG, ghiThu: opt.ghiThu };
}

/* ---------- nắn cục bộ theo lưới (như bv/ghep_noi.py) ---------- */
// Mỗi ảnh k một trường dịch chuyển u_k trên tờ ra (lưới ô GL điểm ảnh, nội suy song tuyến): nội dung ở p dời tới p + u_k(p).
// Điểm khớp cặp (a, b): p_a = G_a(x_a), p_b = G_b(x_b) cần u_a(p_a) - u_b(p_b) = p_b - p_a. Giải chung: khớp điểm (Huber 2) + trơn (LS) + giữ gần 0 (L0), gradient liên hợp.
// Đo lệch thật ở chỗ hai ảnh chồng nhau (20/12): nắn hai ảnh (bản 2000 px) về tờ ra ở nửa độ phân giải theo phép chiếu đã chỉnh, dò góc trên ảnh a,
// dò theo luồng quang học (Lucas-Kanade) sang ảnh b, giữ điểm đi-về khớp dưới 0,3 điểm ảnh. Điểm khớp ORB ở bản 2000 px chỉ chính xác khoảng 1-2 điểm ảnh tờ ra,
// điểm theo luồng quang học chính xác dưới 0,5 và nằm đúng chỗ chồng nhau (chỗ nối). Cặp được dưới 30 điểm thì giữ điểm ORB.
function chinhCapLK(cv, caps, anh, anh2k, G, OW, OH, ghi, opt_lk = {}) {
  const SC = 0.5, out = []; let dem = 0, giu = 0; const Gi = G.map(nghich3);
  const hop = (k) => { const { w, h } = anh[k]; const q = [[0, 0], [w, 0], [w, h], [0, h]].map(([x, y]) => chieu(G[k], x, y)); return [Math.min(...q.map(p => p[0])), Math.min(...q.map(p => p[1])), Math.max(...q.map(p => p[0])), Math.max(...q.map(p => p[1]))]; };
  const crit = new cv.TermCriteria(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01), win = new cv.Size(opt_lk.cua || 15, opt_lk.cua || 15);   // 350 điểm, cửa sổ 15 (21/12): nhanh hơn khoảng 30%, chất lượng như 600/21
  const xam = anh2k.map(t => { const g = new cv.Mat(); cv.cvtColor(t.m, g, cv.COLOR_RGBA2GRAY); const mot = new cv.Mat(g.rows, g.cols, cv.CV_8U, new cv.Scalar(1)); cv.max(g, mot, g); mot.delete(); return g; });   // ảnh xám 2000 px, tối thiểu 1: số 0 chỉ là ngoài ảnh
  for (const c of caps) {
    // vùng đo: hộp bao các điểm khớp ORB của cặp (đúng chỗ chồng thật; hộp bao giao hai ảnh xoay rộng hơn nhiều) nới 64 điểm ảnh, trong giao hai hộp ảnh
    const A = hop(c.a), B = hop(c.b); let qx0 = Infinity, qy0 = Infinity, qx1 = -Infinity, qy1 = -Infinity; for (const [xa, ya] of c.P) { const [X, Y] = chieu(G[c.a], xa, ya); if (X < qx0) qx0 = X; if (X > qx1) qx1 = X; if (Y < qy0) qy0 = Y; if (Y > qy1) qy1 = Y; }
    const x0 = Math.max(0, A[0], B[0], qx0 - 64), y0 = Math.max(0, A[1], B[1], qy0 - 64), x1 = Math.min(OW, A[2], B[2], qx1 + 64), y1 = Math.min(OH, A[3], B[3], qy1 + 64);
    const w = Math.round((x1 - x0) * SC), h = Math.round((y1 - y0) * SC); if (w < 40 || h < 40) { out.push(c); continue; }
    const nan = (k) => { const t = anh2k[k]; const M = ptPerspective(cv, chuan(nhan3(nhan3(coGian(SC), dichChuyen(-x0, -y0)), nhan3(G[k], coGian(1 / t.s))))); const r = new cv.Mat(); cv.warpPerspective(xam[k], r, M, new cv.Size(w, h), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0)); M.delete();
      const al = new cv.Mat(); cv.threshold(r, al, 0, 255, cv.THRESH_BINARY); return { g: r, al }; };   // ảnh xám nắn, nền ngoài ảnh = 0
    const a = nan(c.a), b = nan(c.b); const mk = new cv.Mat(); cv.bitwise_and(a.al, b.al, mk); cv.threshold(mk, mk, 250, 255, cv.THRESH_BINARY); const k9 = cv.Mat.ones(9, 9, cv.CV_8U); cv.erode(mk, mk, k9); k9.delete();
    // góc: trị riêng nhỏ của ma trận gradient lớn nhất trong từng ô 24 điểm ảnh (rải đều), lấy tối đa 600 ô mạnh nhất
    const ev = new cv.Mat(); cv.cornerMinEigenVal(a.g, ev, 7, 3); const E = ev.data32F, MK = mk.data, ung = []; let emax = 0; for (let i = 0; i < E.length; i++) if (MK[i] && E[i] > emax) emax = E[i];
    const O = 24; for (let y = 0; y + O <= h; y += O) for (let x = 0; x + O <= w; x += O) { let bi = -1, be = 0.02 * emax; for (let yy = y; yy < y + O; yy++) for (let xx = x; xx < x + O; xx++) { const i = yy * w + xx; if (MK[i] && E[i] > be) { be = E[i]; bi = i; } } if (bi >= 0) ung.push([be, bi % w, (bi / w) | 0]); }
    ev.delete(); mk.delete(); ung.sort((p_, q_) => q_[0] - p_[0]); const chon = ung.slice(0, opt_lk.diem || 350); const p0 = cv.matFromArray(chon.length, 1, cv.CV_32FC2, chon.flatMap(t => [t[1], t[2]]));
    const P = []; if (p0.rows >= 10) {
      const p1 = new cv.Mat(), st = new cv.Mat(), er = new cv.Mat(), pb = new cv.Mat(), st2 = new cv.Mat(), er2 = new cv.Mat();
      cv.calcOpticalFlowPyrLK(a.g, b.g, p0, p1, st, er, win, 3, crit); cv.calcOpticalFlowPyrLK(b.g, a.g, p1, pb, st2, er2, win, 3, crit);
      const A0 = p0.data32F, A1 = p1.data32F, AB = pb.data32F;
      for (let i = 0; i < p0.rows; i++) { if (!st.data[i] || !st2.data[i]) continue; const fb = Math.hypot(AB[2 * i] - A0[2 * i], AB[2 * i + 1] - A0[2 * i + 1]), d = Math.hypot(A1[2 * i] - A0[2 * i], A1[2 * i + 1] - A0[2 * i + 1]); if (fb > 0.3 || d > (opt_lk.dMax || 12)) continue;
        const XA = x0 + A0[2 * i] / SC, YA = y0 + A0[2 * i + 1] / SC, XB = x0 + A1[2 * i] / SC, YB = y0 + A1[2 * i + 1] / SC; const pa = chieu(Gi[c.a], XA, YA), pb_ = chieu(Gi[c.b], XB, YB); P.push([pa[0], pa[1], pb_[0], pb_[1]]); }
      [p1, st, er, pb, st2, er2].forEach(m => m.delete());
    }
    p0.delete(); a.g.delete(); a.al.delete(); b.g.delete(); b.al.delete();
    if (opt_lk.ghiCap) opt_lk.ghiCap.push([c.a, c.b, c.P.length, P.length, chon.length, w, h]);
    if (P.length >= 30) { out.push({ a: c.a, b: c.b, P }); dem += P.length; } else { out.push(c); giu++; }
  }
  ghi(`đo lệch chỗ chồng nhau (luồng quang học): ${dem} điểm ở ${caps.length - giu}/${caps.length} cặp${giu ? `, ${giu} cặp giữ điểm ORB` : ''}`); xam.forEach(m_ => m_.delete()); return out;
}
// Cắt đồ thị nhỏ nhất (Dinic, lặp không đệ quy). Cạnh i lẻ là cạnh ngược của i-1. Trả mảng: 1 = phía nguồn trong đồ thị dư.
function catDoThi(n, s, t, head, nxt, to, cap) {
  const lev = new Int32Array(n), it = new Int32Array(n), q = new Int32Array(n), stE = new Int32Array(n + 1), EPS = 1e-9;
  for (;;) {
    lev.fill(-1); lev[s] = 0; let qh = 0, qt = 0; q[qt++] = s;
    while (qh < qt) { const u = q[qh++]; for (let e = head[u]; e >= 0; e = nxt[e]) if (cap[e] > EPS && lev[to[e]] < 0) { lev[to[e]] = lev[u] + 1; q[qt++] = to[e]; } }
    if (lev[t] < 0) break;
    for (let i = 0; i < n; i++) it[i] = head[i];
    let top = 0, u = s;
    for (;;) {
      if (u === t) { let f = Infinity, bi = 0; for (let k = 0; k < top; k++) if (cap[stE[k]] < f) { f = cap[stE[k]]; bi = k; } for (let k = 0; k < top; k++) { cap[stE[k]] -= f; cap[stE[k] ^ 1] += f; } top = bi; u = top === 0 ? s : to[stE[top - 1]]; continue; }
      let e = it[u]; for (; e >= 0; e = nxt[e]) if (cap[e] > EPS && lev[to[e]] === lev[u] + 1) break; it[u] = e;
      if (e >= 0) { stE[top++] = e; u = to[e]; }
      else { lev[u] = -1; if (top === 0) break; top--; u = top === 0 ? s : to[stE[top - 1]]; it[u] = nxt[it[u]]; }
    }
  }
  const den = new Uint8Array(n); const q2 = [s]; den[s] = 1; while (q2.length) { const u = q2.pop(); for (let e = head[u]; e >= 0; e = nxt[e]) if (cap[e] > EPS && !den[to[e]]) { den[to[e]] = 1; q2.push(to[e]); } }
  return den;
}

// Chọn đường nối (21/12): đường nối theo khoảng cách tới mép ảnh hay chạy qua chỗ hai ảnh lệch nhau (nếp gấp, giấy không phẳng) -> nét đôi, bậc.
// Với mỗi cặp ảnh đang giáp nhau trên lưới nhãn: lấy mẫu hai ảnh (bản 2000 px, qua phép chiếu + lưới nắn) ở nửa độ phân giải tờ ra trong vùng hai ảnh
// cùng phủ, độ khác = |lọc thông cao a - lọc thông cao b| trung bình từng ô thô (nới 1 ô), rồi cắt đồ thị nhị phân a/b trong vùng đó:
// cạnh giữa hai ô kề = độ khác trung bình + 1; ô giáp phần chỉ a (b) giữ phía a (b); hơi ưu tiên nhãn cũ và ảnh nét hơn. Đường nối đi qua chỗ hai ảnh giống nhau.
function chonDuongNoi(cv, nhan, c) {
  const { N, L, lw, lh, anh, anh2k, Gi, luoi, netCho, maxNet, ghi } = c, nL = lw * lh, SC = c.SC || 0.33, nC = L * SC, LAM0 = 1, LSH = c.LSH ?? 6, EPSW = 1;   // ưu tiên ảnh nét: 2 làm chữ chỗ đổi đường nối mờ đi (21/12), 6 giữ nét
  const hop = anh.map((a, k) => { const v = new Uint8Array(nL), Hi = Gi[k], b = 0.01 * Math.min(a.w, a.h);
    for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) { const X = x * L + L / 2, Y = y * L + L / 2, d = Hi[6] * X + Hi[7] * Y + Hi[8], u = (Hi[0] * X + Hi[1] * Y + Hi[2]) / d, w_ = (Hi[3] * X + Hi[4] * Y + Hi[5]) / d; if (u > b && w_ > b && u < a.w - b && w_ < a.h - b) v[y * lw + x] = 1; }
    return v; });
  const xam = anh2k.map(t => { const g = new cv.Mat(); cv.cvtColor(t.m, g, cv.COLOR_RGBA2GRAY); return g; });
  const layXam = (k, X0, Y0, W, H) => {   // ảnh k lấy mẫu ở vùng tờ ra [X0, X0 + W/SC) x [Y0, Y0 + H/SC), cỡ W x H
    const Q = 4, gw = Math.ceil(W / Q) + 2, gh = Math.ceil(H / Q) + 2, sk = anh2k[k].s, Hi = Gi[k];
    const sx = new cv.Mat(gh, gw, cv.CV_32F), sy = new cv.Mat(gh, gw, cv.CV_32F), mx = new cv.Mat(), my = new cv.Mat(), r = new cv.Mat(); const fx = sx.data32F, fy = sy.data32F;
    for (let jq = 0; jq < gh; jq++) for (let iq = 0; iq < gw; iq++) { let X = X0 + (iq - 1) * Q / SC, Y = Y0 + (jq - 1) * Q / SC; if (luoi) { const dv = luoi.dich(k, X, Y); X -= dv[0]; Y -= dv[1]; }
      const d = Hi[6] * X + Hi[7] * Y + Hi[8], t = jq * gw + iq; fx[t] = sk * (Hi[0] * X + Hi[1] * Y + Hi[2]) / d; fy[t] = sk * (Hi[3] * X + Hi[4] * Y + Hi[5]) / d; }
    cv.resize(sx, mx, new cv.Size(gw * Q, gh * Q), 0, 0, cv.INTER_LINEAR); cv.resize(sy, my, new cv.Size(gw * Q, gh * Q), 0, 0, cv.INTER_LINEAR); sx.delete(); sy.delete();
    const vx = mx.roi(new cv.Rect(Q, Q, W, H)), vy = my.roi(new cv.Rect(Q, Q, W, H)); cv.remap(xam[k], r, vx, vy, cv.INTER_LINEAR, cv.BORDER_REPLICATE); vx.delete(); vy.delete(); mx.delete(); my.delete();
    const f = new cv.Mat(); r.convertTo(f, cv.CV_32F); r.delete(); const b = new cv.Mat(); cv.GaussianBlur(f, b, new cv.Size(0, 0), 4 * SC); cv.subtract(f, b, f); b.delete(); return f; };
  const ke = new Set(); for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) { const i = y * lw + x, a = nhan[i]; if (a < 0) continue; if (x + 1 < lw) { const b = nhan[i + 1]; if (b >= 0 && b !== a) ke.add(Math.min(a, b) * 256 + Math.max(a, b)); } if (y + 1 < lh) { const b = nhan[i + lw]; if (b >= 0 && b !== a) ke.add(Math.min(a, b) * 256 + Math.max(a, b)); } }
  // cắt trên lưới thô hơn F x F ô (nhanh hơn F^2 lần trở lên); ô lớn là nút khi mọi ô con là a/b và cả hai ảnh phủ; độ khác ô lớn = lớn nhất các ô con
  const F = c.F || 3, gw = Math.ceil(lw / F), gh = Math.ceil(lh / F), nG = gw * gh;
  let doi = 0, giaTruoc = 0, giaSau = 0, soCap = 0, tgM = 0, tgC = 0, tgN = 0;
  for (const key of ke) {
    const a = key >> 8, b = key & 255;
    // nhãn ô lớn: a / b nếu mọi ô con là a hoặc b và cả hai ảnh phủ (nút), không thì nhãn chiếm nhiều nhất (cố định)
    const la = new Int16Array(nG), laN = new Int32Array(nG).fill(-1); let X0 = gw, Y0 = gh, X1 = -1, Y1 = -1; const nut = [];
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) { const g = gy * gw + gx; let la_ = 0, lb_ = 0, khac = 0, khongPhu = 0, dem_ = new Map();
      for (let yy = gy * F; yy < Math.min(lh, gy * F + F); yy++) for (let xx = gx * F; xx < Math.min(lw, gx * F + F); xx++) { const i = yy * lw + xx, l = nhan[i]; dem_.set(l, (dem_.get(l) || 0) + 1); if (l === a) la_++; else if (l === b) lb_++; else khac++; if (!hop[a][i] || !hop[b][i]) khongPhu++; }
      if (khac === 0 && khongPhu === 0 && (la_ + lb_) > 0) { laN[g] = nut.length; nut.push(g); la[g] = la_ >= lb_ ? a : b; if (gx < X0) X0 = gx; if (gx > X1) X1 = gx; if (gy < Y0) Y0 = gy; if (gy > Y1) Y1 = gy; }
      else { let best = -1, bn = -1; for (const [l, n_] of dem_) if (n_ > bn) { bn = n_; best = l; } la[g] = best; } }
    if (nut.length < 8) continue; soCap++; tgN += nut.length;
    const cw = (X1 - X0 + 1) * F, ch = (Y1 - Y0 + 1) * F, W = Math.round(cw * nC), H = Math.round(ch * nC);
    let t_ = Date.now(); const fa = layXam(a, X0 * F * L, Y0 * F * L, W, H), fb = layXam(b, X0 * F * L, Y0 * F * L, W, H); cv.absdiff(fa, fb, fa); fb.delete();
    const dc = new cv.Mat(); cv.resize(fa, dc, new cv.Size(cw / F, ch / F), 0, 0, cv.INTER_AREA); fa.delete(); const k3 = cv.Mat.ones(3, 3, cv.CV_8U); cv.dilate(dc, dc, k3); k3.delete(); const D = new Float32Array(dc.data32F); dc.delete(); tgM += Date.now() - t_;
    const dG = (g) => D[(((g / gw) | 0) - Y0) * (X1 - X0 + 1) + (g % gw) - X0];
    const netG = (k, g) => { let s_ = 0, n_ = 0; const gx = g % gw, gy = (g / gw) | 0; for (let yy = gy * F; yy < Math.min(lh, gy * F + F); yy++) for (let xx = gx * F; xx < Math.min(lw, gx * F + F); xx++) { const i = yy * lw + xx; s_ += netCho[k][i] / maxNet[i]; n_++; } return s_ / n_; };
    const n = nut.length + 2, S_ = n - 2, T_ = n - 1, mE = 16 * n + 16; const head = new Int32Array(n).fill(-1), nxt = new Int32Array(mE), to = new Int32Array(mE), cap = new Float64Array(mE); let ne = 0;
    const them = (u, v, c1, c2) => { to[ne] = v; cap[ne] = c1; nxt[ne] = head[u]; head[u] = ne++; to[ne] = u; cap[ne] = c2; nxt[ne] = head[v]; head[v] = ne++; };
    const cs = new Float64Array(nut.length), ct = new Float64Array(nut.length);
    for (let q = 0; q < nut.length; q++) { const g = nut[q]; cs[q] += LSH * (1 - netG(b, g)) + (la[g] === a ? LAM0 : 0); ct[q] += LSH * (1 - netG(a, g)) + (la[g] === b ? LAM0 : 0); }
    const keG = (g) => { const x = g % gw, y = (g / gw) | 0; return [[g + 1, x + 1 < gw], [g - 1, x > 0], [g + gw, y + 1 < gh], [g - gw, y > 0]]; };
    for (let q = 0; q < nut.length; q++) { const g = nut[q], dg = dG(g);
      for (const [h_, ok] of keG(g)) { if (!ok) continue; const p_ = laN[h_];
        if (p_ >= 0) { if (h_ > g) { const w = F * ((dg + dG(h_)) / 2 + EPSW); them(q, p_, w, w); giaTruoc += la[g] !== la[h_] ? w : 0; } }
        else if (la[h_] === a) { cs[q] += F * (dg + EPSW); giaTruoc += la[g] === b ? F * (dg + EPSW) : 0; } else if (la[h_] === b) { ct[q] += F * (dg + EPSW); giaTruoc += la[g] === a ? F * (dg + EPSW) : 0; } } }
    for (let q = 0; q < nut.length; q++) { if (cs[q] > 0) them(S_, q, cs[q], 0); if (ct[q] > 0) them(q, T_, ct[q], 0); }
    t_ = Date.now(); const den = catDoThi(n, S_, T_, head, nxt, to, cap); tgC += Date.now() - t_;
    for (let q = 0; q < nut.length; q++) { const g = nut[q], l = den[q] ? a : b; la[g] = l; const gx = g % gw, gy = (g / gw) | 0;
      for (let yy = gy * F; yy < Math.min(lh, gy * F + F); yy++) for (let xx = gx * F; xx < Math.min(lw, gx * F + F); xx++) { const i = yy * lw + xx; if (nhan[i] !== l) { nhan[i] = l; doi++; } } }
    for (let q = 0; q < nut.length; q++) { const g = nut[q], dg = dG(g);
      for (const [h_, ok] of keG(g)) { if (!ok) continue; const p_ = laN[h_]; if (p_ >= 0) { if (h_ > g && la[g] !== la[h_]) giaSau += F * ((dg + dG(h_)) / 2 + EPSW); } else if ((la[h_] === a && la[g] === b) || (la[h_] === b && la[g] === a)) giaSau += F * (dg + EPSW); } }
  }
  xam.forEach(m_ => m_.delete());
  ghi(`chọn đường nối qua chỗ hai ảnh giống nhau: ${soCap} cặp, đổi ${doi} ô; tổng độ khác dọc đường nối ${giaTruoc.toFixed(0)} -> ${giaSau.toFixed(0)} (lấy mẫu ${tgM} ms, cắt ${tgC} ms, ${tgN} nút)`);
}

function giaiLuoi(caps, G, OW, OH, N, opt, ghi) {
  const GL = opt.GL || 64, gx = Math.ceil(OW / GL) + 1, gy = Math.ceil(OH / GL) + 1, NN = gx * gy, Nt = N * NN;
  const P = []; for (const c of caps) for (const [xa, ya, xb, yb] of c.P) { const pa = chieu(G[c.a], xa, ya), pb = chieu(G[c.b], xb, yb); P.push([c.a, pa[0], pa[1], c.b, pb[0], pb[1]]); }
  if (P.length < 20) return null;
  const bil = (k, x, y) => { const fx = x / GL, fy = y / GL; const ix = Math.max(0, Math.min(gx - 2, Math.floor(fx))), iy = Math.max(0, Math.min(gy - 2, Math.floor(fy))); const ax = fx - ix, ay = fy - iy; const b0 = k * NN + iy * gx + ix; return [[b0, b0 + 1, b0 + gx, b0 + gx + 1], [(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay]]; };
  const tr = [], ho = []; P.forEach((p, i) => (i % 5 === 2 ? ho : tr).push(p));
  const nT = tr.length; const ids = new Int32Array(nT * 8), wts = new Float64Array(nT * 8), DX = new Float64Array(nT), DY = new Float64Array(nT), wd = new Float64Array(nT);
  const dem = new Map(); tr.forEach(([ka, xa, ya]) => { const key = ka * 1e6 + Math.floor(ya / GL) * 1000 + Math.floor(xa / GL); dem.set(key, (dem.get(key) || 0) + 1); });
  tr.forEach(([ka, xa, ya, kb, xb, yb], r) => { const [ia, wa] = bil(ka, xa, ya), [ib, wb] = bil(kb, xb, yb); for (let s = 0; s < 4; s++) { ids[r * 8 + s] = ia[s]; wts[r * 8 + s] = wa[s]; ids[r * 8 + 4 + s] = ib[s]; wts[r * 8 + 4 + s] = -wb[s]; } DX[r] = xb - xa; DY[r] = yb - ya; wd[r] = Math.min(1, 12 / dem.get(ka * 1e6 + Math.floor(ya / GL) * 1000 + Math.floor(xa / GL))); });
  // 21/12: cạnh lưới tính theo vị trí (không mảng chỉ số), mảng đệm dùng lại; cùng thứ tự cộng nên kết quả như cũ, nhanh hơn
  const LS = opt.LS ?? 0.3, L0 = opt.L0 ?? 0.05, DEL = 2;
  const Jv = (v, o = new Float64Array(nT)) => { for (let r = 0; r < nT; r++) { let s_ = 0; for (let t = 0; t < 8; t++) s_ += wts[r * 8 + t] * v[ids[r * 8 + t]]; o[r] = s_; } return o; };
  const jvB = new Float64Array(nT), avB = new Float64Array(Nt);
  const Av = (v, w, out = avB) => { out.fill(0); const jv = Jv(v, jvB); for (let r = 0; r < nT; r++) { const q = w[r] * jv[r]; for (let t = 0; t < 8; t++) out[ids[r * 8 + t]] += wts[r * 8 + t] * q; }
    for (let k = 0; k < N; k++) for (let y = 0; y < gy; y++) for (let x = 0; x < gx; x++) { const i = k * NN + y * gx + x; if (x + 1 < gx) { const d = v[i] - v[i + 1]; out[i] += LS * d; out[i + 1] -= LS * d; } if (y + 1 < gy) { const d = v[i] - v[i + gx]; out[i] += LS * d; out[i + gx] -= LS * d; } }
    for (let i = 0; i < Nt; i++) out[i] += L0 * v[i]; return out; };
  const dot = (a, b) => { let s_ = 0; for (let i = 0; i < a.length; i++) s_ += a[i] * b[i]; return s_; };
  const cg = (b, w, x) => { let r = b.map((v, i) => v); const ax = Av(x, w); for (let i = 0; i < Nt; i++) r[i] -= ax[i]; let p = r.slice(), rr = dot(r, r); const bb = dot(b, b) + 1e-12;   // Av trả mảng đệm dùng chung: dùng xong mới gọi lại
    for (let it = 0; it < 120; it++) { const ap = Av(p, w); const al = rr / Math.max(dot(p, ap), 1e-12); for (let i = 0; i < Nt; i++) { x[i] += al * p[i]; r[i] -= al * ap[i]; } const rn = dot(r, r); if (rn < 1e-8 * bb) break; for (let i = 0; i < Nt; i++) p[i] = r[i] + rn / rr * p[i]; rr = rn; } return x; };
  const rhs = (D, w) => { const o = new Float64Array(Nt); for (let r = 0; r < nT; r++) { const q = w[r] * D[r]; for (let t = 0; t < 8; t++) o[ids[r * 8 + t]] += wts[r * 8 + t] * q; } return o; };
  let ux = new Float64Array(Nt), uy = new Float64Array(Nt), w = wd.slice();
  for (let vong = 0; vong < 3; vong++) { ux = cg(rhs(DX, w), w, ux); uy = cg(rhs(DY, w), w, uy); const jx = Jv(ux), jy = Jv(uy); for (let r = 0; r < nT; r++) { const e = Math.hypot(jx[r] - DX[r], jy[r] - DY[r]); w[r] = wd[r] * (e <= DEL ? 1 : DEL / e); } }
  const LM = opt.luoiMax ?? 24; for (let i = 0; i < Nt; i++) { ux[i] = Math.max(-LM, Math.min(LM, ux[i])); uy[i] = Math.max(-LM, Math.min(LM, uy[i])); }
  // đo trên điểm để riêng (1/5): lệch trước và sau khi nắn, điểm ảnh tờ ra
  const r0 = [], r1 = []; for (const [ka, xa, ya, kb, xb, yb] of ho) { const [ia, wa] = bil(ka, xa, ya), [ib, wb] = bil(kb, xb, yb); let ex = xb - xa, ey = yb - ya; r0.push(Math.hypot(ex, ey)); for (let t = 0; t < 4; t++) { ex -= ux[ia[t]] * wa[t] - ux[ib[t]] * wb[t]; ey -= uy[ia[t]] * wa[t] - uy[ib[t]] * wb[t]; } r1.push(Math.hypot(ex, ey)); }
  const tv = (a, q) => { const b = a.slice().sort((p_, q_) => p_ - q_); return b[Math.min(b.length - 1, Math.floor(q * b.length))] || 0; }; const tren = (a, t) => a.filter(v => v > t).length / Math.max(1, a.length);
  const tk = { n: P.length, truoc: [tv(r0, 0.5), tv(r0, 0.9)], sau: [tv(r1, 0.5), tv(r1, 0.9)], tren3: [tren(r0, 3), tren(r1, 3)] };
  ghi(`nắn cục bộ: ${P.length} điểm khớp; lệch (điểm ảnh tờ ra, 20% điểm để riêng) trung vị ${tk.truoc[0].toFixed(1)} -> ${tk.sau[0].toFixed(1)}, 90% ${tk.truoc[1].toFixed(1)} -> ${tk.sau[1].toFixed(1)}, trên 3 điểm ảnh ${(100 * tk.tren3[0]).toFixed(0)}% -> ${(100 * tk.tren3[1]).toFixed(0)}%`);
  const UX = new Float32Array(ux), UY = new Float32Array(uy);
  return { tk, dich: (k, X, Y) => { const fx = X / GL, fy = Y / GL; const ix = Math.max(0, Math.min(gx - 2, fx | 0)), iy = Math.max(0, Math.min(gy - 2, fy | 0)); const ax = fx - ix, ay = fy - iy; const b0 = k * NN + iy * gx + ix;
    const a00 = (1 - ax) * (1 - ay), a01 = ax * (1 - ay), a10 = (1 - ax) * ay, a11 = ax * ay; return [UX[b0] * a00 + UX[b0 + 1] * a01 + UX[b0 + gx] * a10 + UX[b0 + gx + 1] * a11, UY[b0] * a00 + UY[b0 + 1] * a01 + UY[b0 + gx] * a10 + UY[b0 + gx + 1] * a11]; } };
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
  // 1b. bóng lớn (21/12: bóng người, tay cầm máy đè lên ảnh gần; ảnh cả tờ tối dần về phía người chụp, các ảnh gần chỉnh sáng theo nó):
  //     nền giấy mượt cỡ vài cm, chỉ làm sáng (truongBong); q = ảnh 1/4 đã bù, các bước sau đọc q
  const bong = opt.bong === false ? null : truongBong(cv, nd, sw, sh, opt); const Gb = bong ? bong.G : null;
  const q = new Float32Array(3 * n); for (let j = 0; j < n; j++) { const gj = Gb ? Gb[j] : 1; q[3 * j] = nd[4 * j] * gj; q[3 * j + 1] = nd[4 * j + 1] * gj; q[3 * j + 2] = nd[4 * j + 2] * gj; }
  // 2. cân trắng tạm theo phần sáng nhất ít màu, rồi đánh dấu điểm giấy: gần như không màu, sáng, gần sáng nhất lân cận
  const lum = new cv.Mat(sh, sw, cv.CV_8U); const lumd = lum.data; for (let j = 0; j < n; j++) lumd[j] = Math.min(255, (0.299 * q[3 * j] + 0.587 * q[3 * j + 1] + 0.114 * q[3 * j + 2]) | 0);
  const hist = new Uint32Array(256); for (let j = 0; j < n; j++) hist[lumd[j]]++; let acc = 0, p80 = 255, p90 = 255; for (let v = 0; v < 256; v++) { acc += hist[v]; if (p80 === 255 && acc >= 0.8 * n) p80 = v; if (acc >= 0.9 * n) { p90 = v; break; } }
  const sm = [0, 0, 0]; let ns = 0; for (let j = 0; j < n; j++) { if (lumd[j] < p90) continue; const r = q[3 * j], g = q[3 * j + 1], b = q[3 * j + 2]; const mx = Math.max(r, g, b), mn = Math.min(r, g, b); if (mx - mn < 0.04 * mx + 3) { sm[0] += r; sm[1] += g; sm[2] += b; ns++; } }   // mẫu giấy để cân trắng: 10% sáng nhất, gần như không màu
  const can = ns ? sm.map(v => v / ns) : [230, 230, 230]; const mxc = Math.max(...can); const gc = can.map(v => mxc / Math.max(1, v));
  // 3. nền: cân trắng một lần cho cả tờ (gc), rồi chỉ chỉnh độ sáng theo đường bao sáng (lớn nhất lân cận 28 điểm ảnh ra, làm mờ):
  //    chỗ tối hơn bao (vệt nếp gấp, bóng, ánh đèn lệch) sáng lên, mỗi chỗ tối đa GMAX (15%), không tối đi quá 3%; giữ nguyên sắc màu nên màu tô còn
  const L2 = new cv.Mat(sh, sw, cv.CV_8U); const l2d = L2.data;
  for (let j = 0; j < n; j++) l2d[j] = Math.min(255, 0.299 * q[3 * j] * gc[0] + 0.587 * q[3 * j + 1] * gc[1] + 0.114 * q[3 * j + 2] * gc[2]);
  const env = new cv.Mat(); cv.dilate(L2, env, cv.Mat.ones(7, 7, cv.CV_8U)); env.convertTo(env, cv.CV_32F); cv.GaussianBlur(env, env, new cv.Size(0, 0), opt.sigGap || 8);
  const envd = env.data32F; let s250 = 0, k250 = 0; for (let j = 0; j < n; j++) if (l2d[j] >= p80) { s250 += envd[j]; k250++; } const DICH = Math.min(252, Math.max(100, k250 ? s250 / k250 : 240));   // độ sáng giấy chuẩn
  // giới hạn sáng lên theo độ màu tại chỗ: giấy gần như không màu (vệt nếp gấp trên giấy thường tối hơn 20-30%) tới GMAXG, chỗ có màu tô chỉ tới GMAX
  const GMAX = opt.gapMax ?? 1.15, GMAXG = opt.gapMaxGiay ?? 1.4; const sac = new cv.Mat(sh, sw, cv.CV_32F); { const sd0 = sac.data32F;
  for (let j = 0; j < n; j++) { const r = q[3 * j] * gc[0], g = q[3 * j + 1] * gc[1], b = q[3 * j + 2] * gc[2]; const mx = Math.max(r, g, b); sd0[j] = mx > 0 ? (mx - Math.min(r, g, b)) * 250 / mx : 0; } }
  cv.dilate(sac, sac, cv.Mat.ones(5, 5, cv.CV_8U)); cv.GaussianBlur(sac, sac, new cv.Size(0, 0), 4);
  const nen = new cv.Mat(sh, sw, cv.CV_8UC4); const ed = nen.data;
  const sacd = sac.data32F; for (let j = 0; j < n; j++) { const tg = Math.max(0, Math.min(1, (16 - sacd[j]) / 8)); const gm = GMAX + (GMAXG - GMAX) * tg; const gL = Math.max(0.97, Math.min(gm, DICH / Math.max(1, envd[j]))) * 250 / DICH * (Gb ? Gb[j] : 1); for (let c = 0; c < 3; c++) ed[4 * j + c] = Math.max(20, Math.min(255, 250 / (gc[c] * gL))); ed[4 * j + 3] = 250; }
  nho.delete(); lum.delete(); L2.delete(); env.delete(); sac.delete(); const thongTin = { gc: gc.map(v => +v.toFixed(3)), giay: can.map(v => +v.toFixed(0)), DICH: +DICH.toFixed(0), mau: ns, bong: bong ? bong.tt : null };
  // 4. theo dải: chia nền (x250), kéo mức đen/trắng, làm nét (unsharp), điểm gần trắng không màu về trắng hẳn
  const DEN = opt.den ?? 18, TRANG = opt.trang ?? 255, kk = 255 / (TRANG - DEN), AM = opt.lamNet ?? 0.6, SIG = opt.sigNet ?? 1.1, P = 6;
  if (opt.lamDepNhanh !== false) { lamDepDai(cv, out, OW, OH, nen, F, D, P, DEN, kk, AM, SIG); nen.delete(); return thongTin; }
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
// Nền giấy mượt (bóng lớn) trên ảnh 1/4 của bản ghép: mỗi khối GB điểm lấy phân vị 90 độ sáng các điểm ít màu (giấy, màu tô nhạt
// sáng gần bằng giấy); làm mượt Gauss có trọng số, lặp hạ trọng số khối tối hơn mặt nền (màu tô đậm, hình xám) để mặt bám bao trên;
// khối không đủ điểm (màu tô kín) lấp từ khối quanh. Hệ số = mức giấy sáng (phân vị 95) / nền, chỉ làm sáng, tối đa BMAX.
// Trả G (hệ số từng điểm ảnh 1/4) hoặc null nếu tờ ít giấy (giấy màu, in kín).
function truongBong(cv, nd, sw, sh, opt = {}) {
  const GB = opt.bongKhoi || 24, bw = Math.ceil(sw / GB), bh = Math.ceil(sh / GB), nb = bw * bh;
  const SAC = opt.bongSac ?? 25, SG = opt.bongSig ?? 3, BMAX = opt.bongMax ?? 2.5;
  const lv = new Float32Array(nb), m = new Float32Array(nb), hs = new Uint32Array(256);
  for (let by = 0; by < bh; by++) for (let bx = 0; bx < bw; bx++) {
    hs.fill(0); let k = 0, tong = 0; const y1 = Math.min(sh, (by + 1) * GB), x1 = Math.min(sw, (bx + 1) * GB);
    for (let y = by * GB; y < y1; y++) for (let x = bx * GB; x < x1; x++) {
      const i = 4 * (y * sw + x), r = nd[i], g = nd[i + 1], b = nd[i + 2]; tong++;
      const mx = r > g ? (r > b ? r : b) : (g > b ? g : b), mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
      if (mx < 16 || (mx - mn) * 250 >= SAC * mx) continue; hs[(0.299 * r + 0.587 * g + 0.114 * b) | 0]++; k++;
    }
    if (k < 0.25 * tong) continue;
    let acc = 0, p = 255; for (let L = 0; L < 256; L++) { acc += hs[L]; if (acc >= 0.9 * k) { p = L; break; } }
    const j = by * bw + bx; lv[j] = Math.log(Math.max(8, p)); m[j] = 1;
  }
  let soKhoi = 0; for (let j = 0; j < nb; j++) soKhoi += m[j]; if (soKhoi < 0.15 * nb) return null;
  const smax = Math.max(4, Math.max(bw, bh) / 2);
  const mo = (w) => {   // trung bình Gauss có trọng số; chỗ thiếu lấp bằng mức Gauss lớn dần
    const A = cv.matFromArray(bh, bw, cv.CV_32F, Array.from(lv, (x, j) => x * w[j])), B = cv.matFromArray(bh, bw, cv.CV_32F, Array.from(w));
    const F = new Float32Array(nb), xong = new Uint8Array(nb); let con = nb;
    for (let s = SG; con > 0 && s <= smax * 2; s *= 2) {
      const Ab = new cv.Mat(), Bb = new cv.Mat(); const ss = Math.min(s, smax);
      cv.GaussianBlur(A, Ab, new cv.Size(0, 0), ss, ss, cv.BORDER_REFLECT); cv.GaussianBlur(B, Bb, new cv.Size(0, 0), ss, ss, cv.BORDER_REFLECT);
      const ad = Ab.data32F, bd = Bb.data32F;
      for (let j = 0; j < nb; j++) if (!xong[j] && bd[j] > 0.05) { F[j] = ad[j] / bd[j]; xong[j] = 1; con--; }
      Ab.delete(); Bb.delete(); if (ss >= smax) break;
    }
    if (con > 0) { let sa = 0, sb = 0; for (let j = 0; j < nb; j++) { sa += lv[j] * w[j]; sb += w[j]; } for (let j = 0; j < nb; j++) if (!xong[j]) F[j] = sb ? sa / sb : 5; }
    A.delete(); B.delete(); return F;
  };
  const w = Float32Array.from(m); let F = mo(w);
  for (let lan = 0; lan < 3; lan++) {   // bám bao trên: khối tối hơn mặt quá 4% giảm trọng số
    for (let j = 0; j < nb; j++) if (m[j]) { const d = lv[j] - F[j] + 0.04; w[j] = d >= 0 ? 1 : Math.exp(-(d / 0.06) * (d / 0.06)); }
    F = mo(w);
  }
  const ds = []; for (let j = 0; j < nb; j++) if (m[j]) ds.push(F[j]); ds.sort((a, b) => a - b); const P = ds[Math.floor(0.95 * (ds.length - 1))];
  const G = new Float32Array(nb); let gmax = 1; for (let j = 0; j < nb; j++) { G[j] = Math.min(BMAX, Math.max(1, Math.exp(P - F[j]))); if (G[j] > gmax) gmax = G[j]; }
  const Gm = cv.matFromArray(bh, bw, cv.CV_32F, Array.from(G)), Gu = new cv.Mat(); const M = cv.matFromArray(2, 3, cv.CV_64F, [1 / GB, 0, 0.5 / GB - 0.5, 0, 1 / GB, 0.5 / GB - 0.5]);
  cv.warpAffine(Gm, Gu, M, new cv.Size(sw, sh), cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, cv.BORDER_REPLICATE);
  const Gp = Float32Array.from(Gu.data32F); Gm.delete(); Gu.delete(); M.delete();
  const gs = Array.from(G).sort((a, b) => a - b);
  return { G: Gp, tt: { khoi: soKhoi + '/' + nb, giay: +Math.exp(P).toFixed(0), heSo: [gs[Math.floor(0.5 * (nb - 1))], gs[Math.floor(0.95 * (nb - 1))], gmax].map(v => +v.toFixed(2)) } };
}
// Bước 4 của lamDep, cách nhanh (21/12; làm đẹp tờ A0: Node 30,3 -> 18,3 s, Chrome 33,5 -> 19,5 s): 3 kênh thay 4 (kênh alpha bỏ đi);
// kéo mức đen trắng bằng bảng tra (giống hệt convertTo);
// làm nét: làm mờ Gauss 9x9 (như cũ) trên số thực rồi làm tròn (cũ: làm mờ số nguyên, chậm gấp 5): khác cũ ở một số điểm làm tròn khác
function lamDepDai(cv, out, OW, OH, nen4, F, D, P, DEN, kk, AM, SIG) {
  const sw = nen4.cols, sh = nen4.rows; const nen = new cv.Mat(); cv.cvtColor(nen4, nen, cv.COLOR_RGBA2RGB);
  const lut = new cv.Mat(1, 256, cv.CV_8U); { const t = new cv.Mat(1, 256, cv.CV_8U), r = new cv.Mat(); for (let v = 0; v < 256; v++) t.data[v] = v; t.convertTo(r, -1, kk, -DEN * kk); lut.data.set(r.data); t.delete(); r.delete(); }   // bảng tra lấy đúng từ convertTo
  const K = 9; let truoc = null;
  for (let y0 = 0; y0 < OH; y0 += D) {
    const y1 = Math.min(OH, y0 + D), a0 = Math.max(0, y0 - P), a1 = Math.min(OH, y1 + P), hh = a1 - a0;
    const s4 = new cv.Mat(hh, OW, cv.CV_8UC4); s4.data.set(out.subarray(a0 * OW * 4, a1 * OW * 4)); if (truoc && a0 < y0) s4.data.set(truoc, 0);
    truoc = out.slice((y1 - Math.min(P, y1 - y0)) * OW * 4, y1 * OW * 4);
    const src = new cv.Mat(); cv.cvtColor(s4, src, cv.COLOR_RGBA2RGB); s4.delete();
    // nền: phóng như cũ bằng warpAffine (3 kênh). Thử resize (nhanh gấp 7): nền lệch 1 mức ở nhiều điểm, sau phép chia độ màu lệch tới 3 mức,
    // bước đẩy điểm gần trắng (nhạy với độ màu) làm điểm ra lệch tới 18 mức: bỏ
    const bg = new cv.Mat(); const M = cv.matFromArray(2, 3, cv.CV_64F, [1 / F, 0, 0.5 / F - 0.5, 0, 1 / F, (a0 + 0.5) / F - 0.5]);
    cv.warpAffine(nen, bg, M, new cv.Size(OW, hh), cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, cv.BORDER_REPLICATE); M.delete();
    const q = new cv.Mat(); cv.divide(src, bg, q, 250);
    src.delete(); bg.delete(); cv.LUT(q, lut, q);
    const qf = new cv.Mat(), bf = new cv.Mat(), bl = new cv.Mat(), sh2 = new cv.Mat(); q.convertTo(qf, cv.CV_32F); cv.GaussianBlur(qf, bf, new cv.Size(K, K), SIG, SIG); qf.delete();
    bf.convertTo(bl, cv.CV_8U); bf.delete(); cv.addWeighted(q, 1 + AM, bl, -AM, 0, sh2);   // làm mờ trên số thực rồi làm tròn (bản 8 bit cũ chậm gấp 5): chỉ khác cũ ở điểm làm tròn khác
    const d = sh2.data, yb = y0 - a0, ye = y1 - a0;
    for (let y = yb; y < ye; y++) { const ro = y * OW * 3, oo = (a0 + y) * OW * 4; for (let x = 0; x < OW; x++) { const i = ro + 3 * x, o = oo + 4 * x;
      let r = d[i], g = d[i + 1], bb = d[i + 2];
      const mn = r < g ? (r < bb ? r : bb) : (g < bb ? g : bb), mx = r > g ? (r > bb ? r : bb) : (g > bb ? g : bb); const cc = mx - mn; if (mn > 205 && cc < 14) { let w = (mn - 205) / 35; if (w > 1) w = 1; w = w * w * (3 - 2 * w) * (1 - cc / 14); r += (255 - r) * w; g += (255 - g) * w; bb += (255 - bb) * w; }   // gần trắng, ít màu: đẩy mượt về trắng (như cũ)
      out[o] = r; out[o + 1] = g; out[o + 2] = bb; out[o + 3] = 255; } }
    q.delete(); bl.delete(); sh2.delete();
  }
  nen.delete(); lut.delete();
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

const BanVe = { timKhung, tyLeThat, phepToTong, goiYLuoi, luoiTheoAnh, chiaO, lamDep, chuanBiTong, datAnh, datAnhQuaLang, kiemO, ghep, taoPdf, _: { nhan3, nghich3, chieu, chuan, coGian } };
if (typeof module !== 'undefined' && module.exports) module.exports = BanVe; else goc.BanVe = BanVe;
})(typeof globalThis !== 'undefined' ? globalThis : this);
