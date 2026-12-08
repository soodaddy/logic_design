/**
 * HiDPI Canvas 2D Charting & Colormap Utilities (Zero External Dependencies)
 */

export const PALETTE = {
  bg: '#0b1120',
  panel: '#111827',
  grid: 'rgba(148, 163, 184, 0.14)',
  axis: 'rgba(148, 163, 184, 0.45)',
  text: '#cbd5e1',
  muted: '#94a3b8',
  cyan: '#22d3ee',
  blue: '#38bdf8',
  violet: '#a78bfa',
  emerald: '#34d399',
  amber: '#fbbf24',
  rose: '#fb7185',
  pink: '#f472b6',
  orange: '#fb923c'
};

export function setupCanvas(canvas, cssWidth, cssHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(120, Math.round(cssWidth || canvas.clientWidth || 500));
  const h = Math.max(100, Math.round(cssHeight || canvas.clientHeight || 280));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h, dpr };
}

/**
 * Smooth scientific perceptually-uniform-inspired colormaps (0..1 -> [r,g,b])
 */
export function sampleColormap(t, scheme = 'inferno') {
  const x = Math.max(0, Math.min(1, t));
  const stops = scheme === 'viridis'
    ? [
        [0.0, [13, 18, 48]],
        [0.25, [59, 82, 139]],
        [0.5, [33, 145, 140]],
        [0.75, [94, 201, 98]],
        [1.0, [253, 231, 37]]
      ]
    : scheme === 'coolwarm'
    ? [
        [0.0, [30, 64, 175]],
        [0.25, [56, 189, 248]],
        [0.5, [226, 232, 240]],
        [0.75, [251, 146, 60]],
        [1.0, [225, 29, 72]]
      ]
    : [
        [0.0, [10, 12, 28]],
        [0.22, [74, 20, 118]],
        [0.48, [175, 42, 108]],
        [0.74, [242, 121, 36]],
        [1.0, [252, 245, 164]]
      ];

  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (x >= t0 && x <= t1) {
      const f = (x - t0) / (t1 - t0 || 1);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f)
      ];
    }
  }
  return stops[stops.length - 1][1];
}

/**
 * Draw clean 2D Line/Scatter Plot on Canvas
 */
export function drawLineChart(canvas, opts) {
  const { ctx, w, h } = setupCanvas(canvas, opts.width, opts.height);
  const pad = { top: 26, right: 18, bottom: 38, left: 56, ...(opts.padding || {}) };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  ctx.fillStyle = PALETTE.bg;
  ctx.fillRect(0, 0, w, h);

  const xMin = opts.xMin ?? 0;
  const xMax = opts.xMax ?? 1;
  const yLog = Boolean(opts.yLog);
  const yMin = yLog ? Math.log10(Math.max(opts.yMin ?? 1e-4, 1e-12)) : (opts.yMin ?? 0);
  const yMax = yLog ? Math.log10(Math.max(opts.yMax ?? 1e3, 1e-11)) : (opts.yMax ?? 1);

  const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin || 1)) * pw;
  const sy = (y) => {
    const v = yLog ? Math.log10(Math.max(y, 1e-12)) : y;
    return pad.top + ph - ((v - yMin) / (yMax - yMin || 1)) * ph;
  };

  // Gridlines
  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  const xTicks = opts.xTicks || 5;
  const yTicks = opts.yTicks || 5;

  ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = PALETTE.muted;

  for (let i = 0; i <= xTicks; i++) {
    const xv = xMin + ((xMax - xMin) * i) / xTicks;
    const px = sx(xv);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + ph);
    ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillText(opts.xFormat ? opts.xFormat(xv) : xv.toFixed(2), px, pad.top + ph + 15);
  }

  for (let i = 0; i <= yTicks; i++) {
    const yv = yMin + ((yMax - yMin) * i) / yTicks;
    const py = pad.top + ph - (i / yTicks) * ph;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + pw, py);
    ctx.stroke();
    ctx.textAlign = 'right';
    const label = yLog
      ? `10^${Math.round(yv)}`
      : (opts.yFormat ? opts.yFormat(yv) : yv.toFixed(1));
    ctx.fillText(label, pad.left - 7, py + 3.5);
  }

  // Optional reference horizontal/vertical lines
  for (const ref of (opts.refLines || [])) {
    ctx.save();
    ctx.strokeStyle = ref.color || PALETTE.rose;
    ctx.setLineDash(ref.dash || [5, 4]);
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    if (ref.y !== undefined) {
      const py = sy(ref.y);
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      if (ref.label) {
        ctx.fillStyle = ref.color || PALETTE.rose;
        ctx.textAlign = 'right';
        ctx.fillText(ref.label, pad.left + pw - 4, py - 4);
      }
    } else if (ref.x !== undefined) {
      const px = sx(ref.x);
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + ph);
      ctx.stroke();
      if (ref.label) {
        ctx.fillStyle = ref.color || PALETTE.amber;
        ctx.textAlign = 'left';
        ctx.fillText(ref.label, px + 4, pad.top + 12);
      }
    }
    ctx.restore();
  }

  // Axes frame
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1.2;
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  // Series
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, pw, ph);
  ctx.clip();

  for (const s of (opts.series || [])) {
    if (!s.points || !s.points.length) continue;
    ctx.strokeStyle = s.color || PALETTE.cyan;
    ctx.lineWidth = s.width || 2;
    ctx.setLineDash(s.dash || []);

    if (s.fill) {
      ctx.beginPath();
      s.points.forEach((pt, idx) => {
        const px = sx(pt[0]), py = sy(pt[1]);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.lineTo(sx(s.points[s.points.length - 1][0]), pad.top + ph);
      ctx.lineTo(sx(s.points[0][0]), pad.top + ph);
      ctx.closePath();
      ctx.fillStyle = s.fill;
      ctx.fill();
    }

    if (!s.scatterOnly) {
      ctx.beginPath();
      s.points.forEach((pt, idx) => {
        const px = sx(pt[0]), py = sy(pt[1]);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    if (s.markers || s.scatterOnly) {
      ctx.fillStyle = s.color || PALETTE.cyan;
      for (const pt of s.points) {
        ctx.beginPath();
        ctx.arc(sx(pt[0]), sy(pt[1]), s.markerRadius || 3.5, 0, Math.PI * 2);
        ctx.fill();
        if (pt[2]) {
          ctx.fillStyle = PALETTE.text;
          ctx.font = '9.5px ui-monospace, monospace';
          ctx.textAlign = 'left';
          ctx.fillText(pt[2], sx(pt[0]) + 6, sy(pt[1]) + 3);
          ctx.fillStyle = s.color || PALETTE.cyan;
        }
      }
    }
  }

  // Highlight markers (e.g., current operating point)
  for (const mk of (opts.markers || [])) {
    const px = sx(mk.x), py = sy(mk.y);
    ctx.fillStyle = mk.color || PALETTE.amber;
    ctx.beginPath();
    ctx.arc(px, py, mk.r || 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (mk.label) {
      ctx.fillStyle = mk.color || PALETTE.amber;
      ctx.font = 'bold 10.5px ui-monospace, monospace';
      ctx.textAlign = px > pad.left + pw * 0.65 ? 'right' : 'left';
      ctx.fillText(mk.label, px + (px > pad.left + pw * 0.65 ? -8 : 8), py - 7);
    }
  }
  ctx.restore();

  // Labels & Legend
  ctx.fillStyle = PALETTE.text;
  ctx.font = 'bold 11.5px -apple-system, BlinkMacSystemFont, sans-serif';
  if (opts.title) {
    ctx.textAlign = 'left';
    ctx.fillText(opts.title, pad.left, 16);
  }
  if (opts.xLabel) {
    ctx.textAlign = 'center';
    ctx.fillStyle = PALETTE.muted;
    ctx.font = '10.5px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillText(opts.xLabel, pad.left + pw / 2, h - 6);
  }
  if (opts.yLabel) {
    ctx.save();
    ctx.translate(14, pad.top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillStyle = PALETTE.muted;
    ctx.font = '10.5px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillText(opts.yLabel, 0, 0);
    ctx.restore();
  }

  if (opts.legend !== false && opts.series?.some((s) => s.label)) {
    let lx = pad.left + pw;
    ctx.font = '10px ui-monospace, monospace';
    for (let i = opts.series.length - 1; i >= 0; i--) {
      const s = opts.series[i];
      if (!s.label) continue;
      const tw = ctx.measureText(s.label).width;
      lx -= tw + 22;
      ctx.fillStyle = s.color || PALETTE.cyan;
      ctx.fillRect(lx, 8, 10, 3);
      ctx.fillStyle = PALETTE.text;
      ctx.textAlign = 'left';
      ctx.fillText(s.label, lx + 14, 13);
    }
  }
}
