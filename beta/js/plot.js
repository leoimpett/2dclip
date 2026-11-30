// Canvas renderer for the 2D map: thumbnails at (animated) positions with
// pan/zoom, hover and selection. World coordinates are the unit square.

const M = { l: 64, b: 52, t: 14, r: 14 };

export class Plot {
  constructor(canvas, { onHover, onSelect, getThumb } = {}) {
    this.c = canvas;
    this.g = canvas.getContext('2d');
    this.onHover = onHover; this.onSelect = onSelect; this.getThumb = getThumb;
    this.n = 0;
    this.cur = { x: new Float64Array(0), y: new Float64Array(0) };
    this.from = this.cur; this.to = this.cur; this.truth = this.cur;
    this.view = { k: 1, tx: 0, ty: 0 };
    this.thumb = 30;
    this.colours = null; this.dim = null; this.selected = -1; this.hover = -1;
    this.axes = { xLabel: '', yLabel: '', xTick: u => u.toFixed(2), yTick: u => u.toFixed(2), trend: null, guide: null };
    this.anim = null; this.dirty = true;
    this.reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this._bind();
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    const loop = () => { this._frame(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  get plotW() { return Math.max(10, this.w - M.l - M.r); }
  get plotH() { return Math.max(10, this.h - M.t - M.b); }

  resize() {
    const r = this.c.parentElement.getBoundingClientRect();
    this.dpr = window.devicePixelRatio || 1;
    this.w = r.width; this.h = r.height;
    this.c.width = Math.round(r.width * this.dpr);
    this.c.height = Math.round(r.height * this.dpr);
    this.c.style.width = r.width + 'px'; this.c.style.height = r.height + 'px';
    this.dirty = true;
    this.onResize?.();
  }

  // x, y: displayed positions; tx, ty: true data positions (for the hover guide)
  setPositions(x, y, tx, ty, animate = true) {
    const n = x.length;
    this.n = n;
    const start = this.cur.x.length === n ? this.cur : { x: Float64Array.from(x), y: Float64Array.from(y) };
    this.from = { x: Float64Array.from(start.x), y: Float64Array.from(start.y) };
    this.to = { x: Float64Array.from(x), y: Float64Array.from(y) };
    this.truth = { x: tx, y: ty };
    if (!animate || this.reduceMotion) { this.cur = { x: Float64Array.from(x), y: Float64Array.from(y) }; this.anim = null; }
    else { this.cur = { x: Float64Array.from(this.from.x), y: Float64Array.from(this.from.y) }; this.anim = performance.now(); }
    this.dirty = true;
  }

  setStyle(s) { Object.assign(this, s); this.dirty = true; }
  setAxes(a) { Object.assign(this.axes, a); this.dirty = true; }
  invalidate() { this.dirty = true; }

  resetView() { this.view = { k: 1, tx: 0, ty: 0 }; this.dirty = true; }
  zoomBy(f, cx = M.l + this.plotW / 2, cy = M.t + this.plotH / 2) {
    const v = this.view, k = Math.max(0.6, Math.min(80, v.k * f)), r = k / v.k;
    v.tx = (cx - M.l) - ((cx - M.l) - v.tx) * r;
    v.ty = (cy - M.t) - ((cy - M.t) - v.ty) * r;
    v.k = k; this.dirty = true;
  }

  toScreen(wx, wy) {
    const v = this.view;
    return [M.l + v.tx + wx * this.plotW * v.k, M.t + v.ty + (1 - wy) * this.plotH * v.k];
  }
  size() { return this.thumb * Math.sqrt(this.view.k); }

  focus(i) {
    if (i < 0) return;
    const v = this.view; v.k = Math.max(v.k, 3);
    const [sx, sy] = [this.to.x[i] * this.plotW * v.k, (1 - this.to.y[i]) * this.plotH * v.k];
    v.tx = this.plotW / 2 - sx; v.ty = this.plotH / 2 - sy;
    this.dirty = true;
  }

  pick(px, py) {
    const half = Math.max(this.size() / 2, 4);
    // topmost = drawn last: selected, then reverse index order
    const order = [];
    if (this.selected >= 0) order.push(this.selected);
    for (let i = this.n - 1; i >= 0; i--) if (i !== this.selected) order.push(i);
    for (const i of order) {
      if (this.dim && this.dim[i]) continue;
      const [sx, sy] = this.toScreen(this.cur.x[i], this.cur.y[i]);
      if (Math.abs(sx - px) <= half && Math.abs(sy - py) <= half) return i;
    }
    return -1;
  }

  _bind() {
    const c = this.c;
    let drag = null, moved = false;
    const pos = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); drag = { p: pos(e), tx: this.view.tx, ty: this.view.ty }; moved = false; });
    c.addEventListener('pointermove', e => {
      const p = pos(e);
      if (drag) {
        const dx = p[0] - drag.p[0], dy = p[1] - drag.p[1];
        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
        this.view.tx = drag.tx + dx; this.view.ty = drag.ty + dy; this.dirty = true;
        return;
      }
      const i = this.pick(...p);
      if (i !== this.hover) { this.hover = i; this.dirty = true; c.style.cursor = i >= 0 ? 'pointer' : 'grab'; }
      this.onHover?.(i, e.clientX, e.clientY);
    });
    c.addEventListener('pointerup', e => {
      if (drag && !moved) { const i = this.pick(...pos(e)); this.onSelect?.(i); }
      drag = null;
    });
    c.addEventListener('pointerleave', () => { if (this.hover >= 0) { this.hover = -1; this.dirty = true; this.onHover?.(-1); } });
    c.addEventListener('wheel', e => { e.preventDefault(); const p = pos(e); this.zoomBy(Math.exp(-e.deltaY * 0.0015), ...p); }, { passive: false });
    c.addEventListener('dblclick', e => { this.zoomBy(2, ...pos(e)); });
    c.tabIndex = 0;
    c.addEventListener('keydown', e => {
      const step = 40;
      if (e.key === '+' || e.key === '=') this.zoomBy(1.3);
      else if (e.key === '-') this.zoomBy(1 / 1.3);
      else if (e.key === '0') this.resetView();
      else if (e.key === 'ArrowLeft') this.view.tx += step;
      else if (e.key === 'ArrowRight') this.view.tx -= step;
      else if (e.key === 'ArrowUp') this.view.ty += step;
      else if (e.key === 'ArrowDown') this.view.ty -= step;
      else return;
      e.preventDefault(); this.dirty = true;
    });
  }

  _frame() {
    if (this.anim != null) {
      const t = Math.min(1, (performance.now() - this.anim) / 650), e = 1 - Math.pow(1 - t, 3);
      for (let i = 0; i < this.n; i++) {
        this.cur.x[i] = this.from.x[i] + (this.to.x[i] - this.from.x[i]) * e;
        this.cur.y[i] = this.from.y[i] + (this.to.y[i] - this.from.y[i]) * e;
      }
      if (t >= 1) this.anim = null;
      this.dirty = true;
    }
    if (this.dirty) { this.dirty = false; this.draw(); }
  }

  draw() {
    const g = this.g, { w, h, dpr } = this;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.fillStyle = getComputedStyle(this.c).getPropertyValue('--plot-bg') || '#fff';
    g.fillRect(M.l, M.t, this.plotW, this.plotH);
    this._axes(g);
    g.save();
    g.beginPath(); g.rect(M.l, M.t, this.plotW, this.plotH); g.clip();
    const a = this.axes;
    if (a.trend) {
      const [x0, y0] = this.toScreen(a.trend[0], a.trend[1]), [x1, y1] = this.toScreen(a.trend[2], a.trend[3]);
      g.strokeStyle = 'rgba(190,40,40,.75)'; g.setLineDash([6, 5]); g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); g.setLineDash([]);
    }
    const s = this.size(), half = s / 2;
    const order = [];
    for (let i = 0; i < this.n; i++) if (i !== this.selected && i !== this.hover) order.push(i);
    if (this.hover >= 0 && this.hover !== this.selected) order.push(this.hover);
    if (this.selected >= 0) order.push(this.selected);
    for (const i of order) {
      const [sx, sy] = this.toScreen(this.cur.x[i], this.cur.y[i]);
      if (sx < M.l - s || sx > M.l + this.plotW + s || sy < M.t - s || sy > M.t + this.plotH + s) continue;
      const dim = this.dim && this.dim[i];
      g.globalAlpha = dim ? 0.12 : 1;
      const col = this.colours?.[i];
      if (s < 7) {
        g.fillStyle = col || '#555';
        g.beginPath(); g.arc(sx, sy, Math.max(2, half), 0, 6.283); g.fill();
        continue;
      }
      const bmp = this.getThumb?.(i);
      if (bmp) {
        const sc = Math.min(s / bmp.width, s / bmp.height), dw = bmp.width * sc, dh = bmp.height * sc;
        g.drawImage(bmp, sx - dw / 2, sy - dh / 2, dw, dh);
        if (col || i === this.selected || i === this.hover) {
          g.lineWidth = i === this.selected ? 3 : col ? 2.5 : 2;
          g.strokeStyle = i === this.selected ? '#000' : (col || '#000');
          g.strokeRect(sx - dw / 2, sy - dh / 2, dw, dh);
        }
      } else {
        g.fillStyle = bmp === null ? '#d8d4cc' : '#e8e4dc';
        g.fillRect(sx - half, sy - half, s, s);
        g.strokeStyle = col || '#aaa'; g.lineWidth = col ? 2.5 : 1; g.strokeRect(sx - half, sy - half, s, s);
      }
    }
    g.globalAlpha = 1;
    // true-position guide for displaced items
    const i = this.hover >= 0 ? this.hover : this.selected;
    if (i >= 0 && this.truth.x[i] !== undefined) {
      const [dx, dy] = this.toScreen(this.cur.x[i], this.cur.y[i]), [tx, ty] = this.toScreen(this.truth.x[i], this.truth.y[i]);
      if (Math.hypot(dx - tx, dy - ty) > 2) {
        g.strokeStyle = '#d33'; g.lineWidth = 1; g.beginPath(); g.moveTo(dx, dy); g.lineTo(tx, ty); g.stroke();
      }
      g.strokeStyle = '#d33'; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(tx - 5, ty - 5); g.lineTo(tx + 5, ty + 5); g.moveTo(tx + 5, ty - 5); g.lineTo(tx - 5, ty + 5); g.stroke();
    }
    g.restore();
  }

  _axes(g) {
    const a = this.axes, css = getComputedStyle(this.c);
    const ink = css.getPropertyValue('--ink') || '#222', faint = css.getPropertyValue('--grid') || '#ddd';
    g.font = '11px ui-monospace, Menlo, monospace';
    g.fillStyle = ink; g.strokeStyle = faint; g.lineWidth = 1;
    const v = this.view;
    for (let t = 0; t <= 5; t++) {
      const f = t / 5;
      // tick positions follow the *visible* range
      const ux = ((f * this.plotW) - v.tx) / (this.plotW * v.k), uy = 1 - ((f * this.plotH) - v.ty) / (this.plotH * v.k);
      const sx = M.l + f * this.plotW, sy = M.t + (1 - f) * this.plotH;
      const wy = 1 - ((M.t + (1 - f) * this.plotH - M.t) - v.ty) / (this.plotH * v.k);
      g.beginPath(); g.moveTo(sx, M.t); g.lineTo(sx, M.t + this.plotH); g.moveTo(M.l, sy); g.lineTo(M.l + this.plotW, sy); g.stroke();
      g.textAlign = 'center'; g.fillText(a.xTick(ux), sx, M.t + this.plotH + 14);
      g.textAlign = 'right'; g.fillText(a.yTick(wy), M.l - 6, sy + 4);
      void uy;
    }
    g.font = '13px ui-monospace, Menlo, monospace';
    g.textAlign = 'center';
    g.fillText(a.xLabel + '  →', M.l + this.plotW / 2, this.h - 10);
    g.save(); g.translate(14, M.t + this.plotH / 2); g.rotate(-Math.PI / 2); g.fillText(a.yLabel + '  →', 0, 0); g.restore();
  }

  snapshot() { return this.c.toDataURL('image/png'); }
}
