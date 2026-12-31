/**
 * Shared UI helpers, provenance badges, safety banners, and interactive 3D viewport+playback widget.
 */
import { DEFAULT_LAYERS, WebGL3DViewer } from '../three/WebGL3DViewer.js';

export function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

export function provenanceBadge(provenance) {
  switch (provenance) {
    case 'directly_simulated':
      return '<span class="badge badge-sim" title="Directly computed by physics time-stepping solver">SIMULATED</span>';
    case 'calculated':
      return '<span class="badge badge-calc" title="Derived mathematically from recorded simulation states">CALCULATED</span>';
    case 'estimated':
      return '<span class="badge badge-est" title="Approximate biomechanics/restraint estimate — not experimentally validated">ESTIMATED</span>';
    case 'not_supported':
    default:
      return '<span class="badge badge-na" title="Not modeled in current beta">NOT MODELED</span>';
  }
}

export function researchNoticeBanner(compact = false) {
  if (compact) {
    return `
      <div class="notice-banner" role="note">
        <strong>Research Notice:</strong>
        <span>Simulation outputs use idealized prescribed collision pulses and simplified restraint models. Not validated for canine injury prediction or safety certification.</span>
      </div>
    `;
  }
  return `
    <div class="notice-banner" role="note">
      <div>
        <strong>Engineering Research &amp; Development Notice — Not a Certified Animal Safety Product:</strong>
        Results represent computational outputs from an idealized prescribed vehicle deceleration pulse and simplified multibody canine/harness mechanics derived from <code>MusculoskeletalDog</code>.
        Soft-tissue deformation, organ loading, bone fracture, and real-world harness failure are <strong>not modeled or experimentally validated</strong>. Physical sled testing and qualified veterinary/biomechanical review are required before making safety claims.
      </div>
    </div>
  `;
}

export function tooltipIcon(text) {
  return `<span class="tooltip-hint" title="${escapeHtml(text)}">?</span>`;
}

export function fmtNum(val, decimals = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return Number(val).toFixed(decimals);
}

export const KG_TO_LBS = 2.20462262185;
export const KMH_TO_MPH = 0.621371192237;

export function kgToLbs(kg) {
  return Number(kg) * KG_TO_LBS;
}

export function lbsToKg(lbs) {
  return Number(lbs) / KG_TO_LBS;
}

export function kmhToMph(kmh) {
  return Number(kmh) * KMH_TO_MPH;
}

export function mphToKmh(mph) {
  return Number(mph) / KMH_TO_MPH;
}

/**
 * Generates a static preview frame from backend-validated dog segments & vehicle cabin
 * so the 3D viewport works immediately on Dog Configuration and Harness Designer pages
 * before a simulation is run.
 */
export function buildPreviewFrameFromConfig(dogValidation, vehicleSpec, harnessCfg, dogCfg) {
  if (!dogValidation || !dogValidation.segments || !vehicleSpec) return [];
  const zSeat = vehicleSpec.cabin_bounds_m.z_seat;
  const [sx0, sx1] = vehicleSpec.seat_surface_x;
  const seatMidX = 0.5 * (sx0 + sx1);
  const posYMap = { rear_center: 0, rear_left: 0.34, rear_right: -0.34, cargo_center: 0, front_passenger: 0 };
  const yOff = posYMap[dogCfg?.vehicle_position] || 0;

  // Find lowest segment z in scaled baseline so paws rest cleanly on zSeat
  let minZ = Infinity;
  for (const s of dogValidation.segments) {
    const zLow = s.world_pos_m[2] - s.collision_radius_m;
    if (zLow < minZ) minZ = zLow;
  }
  const dz = zSeat - minZ;
  const torsoSeg = dogValidation.segments.find((s) => s.name === 'torso') || dogValidation.segments[0];
  const dx = seatMidX - torsoSeg.world_pos_m[0] + 0.08;

  const bodies = {};
  for (const s of dogValidation.segments) {
    bodies[s.name] = {
      pos: [s.world_pos_m[0] + dx, s.world_pos_m[1] + yOff, s.world_pos_m[2] + dz],
      quat: [1, 0, 0, 0],
    };
  }

  const torsoPos = bodies.torso.pos;
  const sf = dogValidation.scale_factors;
  const anchors = vehicleSpec.default_anchors || {};
  const straps = (harnessCfg?.enabled ? harnessCfg.attachments || [] : []).map((att) => {
    const dpt = [
      torsoPos[0] + att.dog_local_offset_m[0] * sf.length_x,
      torsoPos[1] + att.dog_local_offset_m[1] * sf.width_y,
      torsoPos[2] + att.dog_local_offset_m[2] * sf.height_z,
    ];
    const anc = anchors[att.vehicle_anchor] || [-0.5, 0, 0.4];
    return {
      id: att.id,
      label: att.label,
      dog_pt: dpt,
      anchor_pt: [anc[0], anc[1] + yOff, anc[2]],
      tension_n: 0,
      stretch_m: 0,
    };
  });

  const com = dogValidation.center_of_mass_m;
  return [
    {
      time_s: 0,
      vehicle_decel_g: 0,
      com_pos_m: [com[0] + dx, com[1] + yOff, com[2] + dz],
      com_disp_m: [0, 0, 0],
      com_disp_mag_m: 0,
      com_acc_m_s2: [0, 0, 0],
      com_acc_g: 0,
      net_force_n: [0, 0, 0],
      harness_force_n: 0,
      harness_force_vec_n: [0, 0, 0],
      contact_force_n: 0,
      contacts: [],
      harness_straps: straps,
      behavior: { activation: 0 },
      bodies,
    },
  ];
}

const LAYER_LABELS = [
  ['dogModel', 'Dog Model'],
  ['skeleton', 'Skeleton (STL)'],
  ['muscles', 'Muscles (Tendons)'],
  ['centerOfMass', 'Center of Mass'],
  ['joints', 'Joint Locations'],
  ['forceVectors', 'Force Vectors'],
  ['accelerationVectors', 'Accel Vectors'],
  ['harnessGeometry', 'Harness Geometry'],
  ['harnessAttachments', 'Attachments'],
  ['contacts', 'Contacts'],
  ['vehicleInterior', 'Vehicle Interior'],
];

/**
 * Mounts a complete interactive 3D viewport with camera presets, layer toggles,
 * playback controls (when frames.length > 1), and optional segment picking callback.
 */
export function mount3DViewportWidget(container, opts) {
  const {
    frames = [],
    vehicleSpec = null,
    harnessConfig = null,
    dogScale = [1, 1, 1],
    boneMeshes = null,
    compact = false,
    showPlayback = true,
    showLayers = true,
    initialFrameIndex = 0,
    onFrameChange = null,
    onSelectSegment = null,
    titleBadge = '',
    initialLayers = null,
  } = opts;

  const layers = { ...DEFAULT_LAYERS, ...(initialLayers || {}) };
  let frameIdx = Math.max(0, Math.min(frames.length - 1, initialFrameIndex));
  let playing = false;
  let speed = 0.5;
  let rafId = null;
  let lastTs = 0;

  container.innerHTML = `
    <div class="viewport-container ${compact ? 'compact' : ''}">
      <canvas class="viewport-canvas"></canvas>
      <div class="viewport-hud-top">
        <div class="viewport-hud-group" data-role="cam-presets">
          ${titleBadge ? `<span class="badge badge-sim" style="margin-right:4px;">${escapeHtml(titleBadge)}</span>` : ''}
          <button class="btn-chip" data-cam="side">Side</button>
          <button class="btn-chip" data-cam="front">Front</button>
          <button class="btn-chip" data-cam="rear">Rear</button>
          <button class="btn-chip" data-cam="top">Top</button>
          <button class="btn-chip active" data-cam="free">Free</button>
        </div>
        <div class="hud-readout" data-role="hud-hint">Drag: Orbit · Shift+Drag: Pan · Wheel: Zoom</div>
      </div>
      <div class="viewport-hud-bottom">
        <div class="hud-readout" data-role="hud-time">t = 0.000 s</div>
        <div class="hud-readout" data-role="hud-telemetry">COM Δ = 0.000 m · 0.0 g</div>
      </div>
    </div>
    ${showPlayback && frames.length > 1 ? `
      <div class="playback-bar" data-role="playback-bar">
        <button class="btn btn-primary btn-sm" data-act="play" id="btn-play-pause">Play</button>
        <button class="btn btn-sm" data-act="reset">Reset</button>
        <button class="btn btn-sm" data-act="prev" title="Previous frame">◀</button>
        <button class="btn btn-sm" data-act="next" title="Next frame">▶</button>
        <input type="range" class="range playback-scrubber" min="0" max="${frames.length - 1}" value="${frameIdx}" data-role="scrubber" />
        <select class="select" style="width:78px;padding:4px 6px;font-size:12px;" data-role="speed">
          <option value="0.1">0.1×</option>
          <option value="0.25">0.25×</option>
          <option value="0.5" selected>0.5×</option>
          <option value="1">1.0×</option>
          <option value="2">2.0×</option>
        </select>
        <span class="mono" style="font-size:11.5px;min-width:110px;text-align:right;" data-role="frame-label">0 / ${frames.length - 1}</span>
      </div>
    ` : ''}
    ${showLayers ? `
      <div class="panel" style="margin-top:10px;margin-bottom:0;padding:12px;">
        <div class="panel-header" style="margin-bottom:8px;padding-bottom:6px;">
          <h3 class="panel-title">Visualization Layers</h3>
          <span style="font-size:11px;color:var(--text-muted);">Toggle 3D anatomy, vectors &amp; restraint geometry</span>
        </div>
        <div class="layer-grid" data-role="layers">
          ${LAYER_LABELS.map(([key, label]) => `
            <label class="checkbox-row">
              <input type="checkbox" data-layer="${key}" ${layers[key] ? 'checked' : ''} />
              <span>${label}</span>
            </label>
          `).join('')}
        </div>
      </div>
    ` : ''}
  `;

  const canvas = container.querySelector('canvas');
  const viewer = new WebGL3DViewer(canvas, { layers, onSelectSegment });
  if (boneMeshes) viewer.setSkeletonAssets(boneMeshes);
  viewer.setSimulationData({ frames, vehicleSpec, harnessConfig, dogScale });

  const hudTime = container.querySelector('[data-role="hud-time"]');
  const hudTel = container.querySelector('[data-role="hud-telemetry"]');
  const scrubber = container.querySelector('[data-role="scrubber"]');
  const frameLabel = container.querySelector('[data-role="frame-label"]');
  const playBtn = container.querySelector('[data-act="play"]');

  function updateHUD() {
    const f = frames[frameIdx];
    if (f) {
      hudTime.textContent = `t = ${f.time_s.toFixed(3)} s | Vehicle: ${f.vehicle_decel_g.toFixed(1)} g`;
      hudTel.textContent = `COM Δ = ${f.com_disp_mag_m.toFixed(3)} m · Acc = ${f.com_acc_g.toFixed(1)} g · Restraint = ${f.harness_force_n.toFixed(0)} N`;
    }
    if (scrubber) scrubber.value = String(frameIdx);
    if (frameLabel) frameLabel.textContent = `Frame ${frameIdx} / ${Math.max(0, frames.length - 1)}`;
  }

  function setFrame(idx, emit = true) {
    frameIdx = Math.max(0, Math.min(frames.length - 1, idx));
    viewer.setFrameIndex(frameIdx);
    updateHUD();
    if (emit && onFrameChange) onFrameChange(frameIdx);
  }

  function stopLoop() {
    playing = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = null;
    if (playBtn) playBtn.textContent = 'Play';
  }

  function tick(ts) {
    if (!playing) return;
    if (!lastTs) lastTs = ts;
    const elapsedSec = (ts - lastTs) / 1000;
    const totalDur = frames.length > 1 ? (frames[frames.length - 1].time_s - frames[0].time_s) || 0.45 : 0.45;
    const dtFrame = totalDur / Math.max(1, frames.length - 1);
    if (elapsedSec * speed >= dtFrame) {
      lastTs = ts;
      const nextIdx = frameIdx + 1 >= frames.length ? 0 : frameIdx + 1;
      setFrame(nextIdx, true);
    }
    rafId = requestAnimationFrame(tick);
  }

  // Camera buttons
  container.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      viewer.setCameraPreset(btn.dataset.cam);
    });
  });

  // Layer toggles
  container.querySelectorAll('[data-layer]').forEach((cb) => {
    cb.addEventListener('change', () => {
      viewer.setLayer(cb.dataset.layer, cb.checked);
    });
  });

  // Playback handlers
  if (playBtn) {
    playBtn.addEventListener('click', () => {
      if (playing) {
        stopLoop();
      } else {
        playing = true;
        lastTs = 0;
        playBtn.textContent = 'Pause';
        rafId = requestAnimationFrame(tick);
      }
    });
  }
  container.querySelector('[data-act="reset"]')?.addEventListener('click', () => {
    stopLoop();
    setFrame(0, true);
  });
  container.querySelector('[data-act="prev"]')?.addEventListener('click', () => {
    stopLoop();
    setFrame(frameIdx - 1, true);
  });
  container.querySelector('[data-act="next"]')?.addEventListener('click', () => {
    stopLoop();
    setFrame(frameIdx + 1, true);
  });
  scrubber?.addEventListener('input', (e) => {
    stopLoop();
    setFrame(Number(e.target.value), true);
  });
  container.querySelector('[data-role="speed"]')?.addEventListener('change', (e) => {
    speed = Number(e.target.value);
  });

  setFrame(frameIdx, false);

  return {
    viewer,
    setFrame: (idx) => setFrame(idx, false),
    setCameraPreset: (p) => viewer.setCameraPreset(p),
    setSkeletonAssets: (m) => viewer.setSkeletonAssets(m),
    destroy: () => {
      stopLoop();
      viewer.destroy();
    },
  };
}
