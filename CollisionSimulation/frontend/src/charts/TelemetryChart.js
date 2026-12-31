/**
 * Interactive Synchronized SVG Telemetry Chart Component.
 * Clicking or dragging along the time axis jumps the 3D simulation playback to that exact frame.
 */

export function renderTelemetryChart(container, config) {
  const {
    title,
    yUnit = '',
    times = [],
    series = [], // [{ label, values, color, dashed }]
    currentFrameIndex = 0,
    onSelectFrame = null,
    provenanceBadge = null,
  } = config;

  const n = times.length;
  if (!n || !series.length) {
    container.innerHTML = `<div class="chart-card"><div class="chart-title">${title}</div><p class="page-subtitle">No time-series data available.</p></div>`;
    return;
  }

  const W = 540, H = 205;
  const padL = 52, padR = 16, padT = 14, padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  let yMin = Infinity, yMax = -Infinity;
  for (const s of series) {
    for (const v of s.values) {
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) { yMin = 0; yMax = 1; }
  if (Math.abs(yMax - yMin) < 1e-6) { yMin -= 1; yMax += 1; }
  const margin = (yMax - yMin) * 0.08;
  yMin -= margin;
  yMax += margin;

  const tMin = times[0];
  const tMax = times[n - 1] || 1;
  const xFor = (t) => padL + ((t - tMin) / Math.max(tMax - tMin, 1e-6)) * plotW;
  const yFor = (v) => padT + (1 - (v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

  // Gridlines (4 horizontal, 5 vertical)
  let gridSvg = '';
  for (let i = 0; i <= 4; i++) {
    const val = yMin + ((yMax - yMin) * i) / 4;
    const y = yFor(val);
    gridSvg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#1e293b" stroke-width="1"/>`;
    gridSvg += `<text x="${padL - 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#7c8fa6" font-size="10" font-family="monospace">${val.toFixed(Math.abs(val) >= 100 ? 0 : 2)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const tv = tMin + ((tMax - tMin) * i) / 4;
    const x = xFor(tv);
    gridSvg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#1a2433" stroke-width="1"/>`;
    gridSvg += `<text x="${x.toFixed(1)}" y="${H - 11}" text-anchor="middle" fill="#7c8fa6" font-size="10" font-family="monospace">${tv.toFixed(2)}s</text>`;
  }

  // Zero line if in range
  if (yMin < 0 && yMax > 0) {
    const y0 = yFor(0);
    gridSvg += `<line x1="${padL}" y1="${y0.toFixed(1)}" x2="${W - padR}" y2="${y0.toFixed(1)}" stroke="#334155" stroke-width="1.2" stroke-dasharray="3,3"/>`;
  }

  // Series paths
  let pathsSvg = '';
  for (const s of series) {
    const pts = s.values
      .map((v, i) => `${xFor(times[i]).toFixed(1)},${yFor(v).toFixed(1)}`)
      .join(' ');
    const dash = s.dashed ? 'stroke-dasharray="5,3"' : '';
    pathsSvg += `<polyline fill="none" stroke="${s.color}" stroke-width="2" ${dash} points="${pts}"/>`;
  }

  const curIdx = Math.max(0, Math.min(n - 1, currentFrameIndex));
  const curX = xFor(times[curIdx]);
  let dotsSvg = '';
  const readoutParts = [`t=${times[curIdx].toFixed(3)}s`];
  for (const s of series) {
    const v = s.values[curIdx];
    if (v !== undefined) {
      dotsSvg += `<circle cx="${curX.toFixed(1)}" cy="${yFor(v).toFixed(1)}" r="3.6" fill="${s.color}" stroke="#0b0f14" stroke-width="1.2"/>`;
      readoutParts.push(`${s.label}: ${v.toFixed(Math.abs(v) >= 100 ? 1 : 3)}${yUnit ? ' ' + yUnit : ''}`);
    }
  }

  const legendHtml = series
    .map((s) => `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span>${s.label}</span>`)
    .join('');

  container.innerHTML = `
    <div class="chart-card">
      <div class="chart-header">
        <div>
          <span class="chart-title">${title}</span>
          ${yUnit ? `<span class="mono" style="font-size:11px;color:var(--text-muted);margin-left:6px;">(${yUnit})</span>` : ''}
          ${provenanceBadge ? `<span style="margin-left:6px;">${provenanceBadge}</span>` : ''}
        </div>
        <div class="chart-legend">${legendHtml}</div>
      </div>
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
        ${gridSvg}
        ${pathsSvg}
        <line class="playhead-line" x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${H - padB}" stroke="#38bdf8" stroke-width="1.4" stroke-dasharray="3,2"/>
        ${dotsSvg}
      </svg>
      <div class="mono" style="font-size:11px;color:var(--text-secondary);margin-top:4px;display:flex;justify-content:space-between;">
        <span>${readoutParts.join(' · ')}</span>
        <span style="color:var(--text-muted);">Click graph to sync 3D playback</span>
      </div>
    </div>
  `;

  if (onSelectFrame) {
    const svg = container.querySelector('svg');
    const pickFromEvent = (e) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
      const idx = Math.round(frac * (n - 1));
      onSelectFrame(idx);
    };
    let scrubbing = false;
    svg.addEventListener('mousedown', (e) => { e.preventDefault(); scrubbing = true; pickFromEvent(e); });
    window.addEventListener('mousemove', (e) => { if (scrubbing) pickFromEvent(e); });
    window.addEventListener('mouseup', () => { scrubbing = false; });
  }
}
