/**
 * Page 4: Harness Designer — Configure unrestrained baseline, preset harnesses, custom strap stiffness/slack/anchors,
 * structural plates, and live 3D attachment visualization.
 */
import {
  buildPreviewFrameFromConfig,
  escapeHtml,
  fmtNum,
  kmhToMph,
  mount3DViewportWidget,
  tooltipIcon,
} from '../components/ui.js';
import { buildSimulationRequest, notify, runSimulationAsync, state } from '../hooks/store.js';

export function renderHarnessDesignerPage(root, cleanupFns) {
  const presets = state.harnessPresets?.presets || [];
  const vehicle = (state.vehiclePresets?.vehicles || []).find((v) => v.id === state.collision.vehicle_id) ||
    state.vehiclePresets?.vehicles?.[0];
  const anchorKeys = Object.keys(vehicle?.default_anchors || {});
  const isEng = state.uiMode === 'engineering';

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Harness &amp; Restraint Designer</h1>
        <p class="page-subtitle">
          Evaluate attachment geometry, anchor points, strap stiffness, slack, and load-distributing vest plates.
        </p>
      </div>
      <div class="header-actions">
        <button class="btn" id="har-go-compare">Compare Harnesses →</button>
        <button class="btn btn-primary" id="har-run-btn">Run With This Harness</button>
      </div>
    </div>

    <div class="notice-banner">
      <div>
        <strong>Simplified Restraint Model Notice:</strong>
        Beta harnesses are represented by unilateral tension-only spring-damper webbing elements and idealized anchor points. They do <strong>not</strong> model fabric tearing, hardware buckle failure, or soft-tissue pressure distribution, and must not be treated as physically validated safety harnesses.
      </div>
    </div>

    <div class="split-main">
      <div>
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Restraint Presets</h2>
            <span class="badge badge-est">SIMPLIFIED WEBBING</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:6px;margin-bottom:14px;">
            ${presets.map((p) => `
              <button class="btn-chip ${state.harness.preset_id === p.id ? 'active' : ''}" data-hpreset="${p.id}" style="padding:9px 11px;text-align:left;">
                <div style="display:flex;justify-content:space-between;">
                  <strong>${escapeHtml(p.name)}</strong>
                  <span class="mono" style="font-size:10.5px;">${p.enabled ? `${p.attachments.length} strap(s)` : 'OFF'}</span>
                </div>
                <div style="font-size:11px;color:var(--text-muted);margin-top:2px;">${escapeHtml(p.description)}</div>
              </button>
            `).join('')}
          </div>

          ${state.harness.enabled ? `
            <div class="form-group">
              <label class="form-label">
                <span>Strap Webbing Stiffness (N/m) ${tooltipIcon('Axial tensile stiffness of restraint webbing. Higher values arrest motion sooner with higher peak tension.')}</span>
                <span class="form-value-mono" id="val-hstiff">${fmtNum(state.harness.strap_stiffness_n_m, 0)} N/m</span>
              </label>
              <input type="range" class="range" id="har-stiff" min="5000" max="120000" step="1000" value="${state.harness.strap_stiffness_n_m}" />
            </div>

            <div class="form-group">
              <label class="form-label">
                <span>Initial Strap Slack (m) ${tooltipIcon('Free excursion before tension engages. Minimizing slack reduces impact velocity against webbing.')}</span>
                <span class="form-value-mono" id="val-hslack">${fmtNum(state.harness.strap_slack_m, 3)} m</span>
              </label>
              <input type="range" class="range" id="har-slack" min="0" max="0.35" step="0.005" value="${state.harness.strap_slack_m}" />
            </div>

            ${isEng ? `
              <div class="form-group">
                <label class="form-label">
                  <span>Webbing Damping (N·s/m)</span>
                  <span class="form-value-mono" id="val-hdamp">${fmtNum(state.harness.strap_damping_n_s_m, 0)} N·s/m</span>
                </label>
                <input type="range" class="range" id="har-damp" min="50" max="4000" step="50" value="${state.harness.strap_damping_n_s_m}" />
              </div>
            ` : ''}

            <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--border-subtle);">
              <div class="form-label" style="margin-bottom:6px;"><span>Structural Design Elements (Visual &amp; Compliance)</span></div>
              <div class="grid-2">
                <label class="checkbox-row"><input type="checkbox" data-comp="chest_plate" ${state.harness.components.chest_plate ? 'checked' : ''} /><span>Chest Plate</span></label>
                <label class="checkbox-row"><input type="checkbox" data-comp="belly_plate" ${state.harness.components.belly_plate ? 'checked' : ''} /><span>Belly Plate</span></label>
                <label class="checkbox-row"><input type="checkbox" data-comp="back_plate" ${state.harness.components.back_plate ? 'checked' : ''} /><span>Back Plate</span></label>
                <label class="checkbox-row"><input type="checkbox" data-comp="shoulder_support" ${state.harness.components.shoulder_support ? 'checked' : ''} /><span>Shoulder Support</span></label>
              </div>
            </div>
          ` : `<p style="font-size:12px;color:var(--text-muted);">Unrestrained baseline selected. Choose a harness preset above to configure straps and anchors.</p>`}
        </div>
      </div>

      <div>
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">3D Harness Geometry &amp; Anchor Preview</h2>
            <span class="mono" style="font-size:11px;color:var(--text-muted);">Green: Dog Attachment · Amber: Vehicle Anchor</span>
          </div>
          <div id="har-preview-viewport"></div>
        </div>

        ${state.harness.enabled ? `
          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title">Attachment Points &amp; Vehicle Anchors (${state.harness.attachments.length})</h2>
              ${isEng ? `<button class="btn btn-sm" id="har-add-strap">+ Add Strap</button>` : ''}
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Strap</th>
                    <th>Dog Offset [X, Y, Z] (m)</th>
                    <th>Vehicle Anchor</th>
                    <th>Slack (m)</th>
                    ${isEng ? '<th></th>' : ''}
                  </tr>
                </thead>
                <tbody>
                  ${state.harness.attachments.map((a, idx) => `
                    <tr>
                      <td>${escapeHtml(a.label)}</td>
                      <td class="mono">[${a.dog_local_offset_m.map((v) => fmtNum(v, 2)).join(', ')}]</td>
                      <td>
                        <select class="select" style="padding:4px 6px;font-size:12px;" data-att-anchor="${idx}">
                          ${anchorKeys.map((k) => `<option value="${k}" ${a.vehicle_anchor === k ? 'selected' : ''}>${k}</option>`).join('')}
                        </select>
                      </td>
                      <td>
                        <input type="number" class="input mono" style="width:74px;padding:4px 6px;font-size:12px;" step="0.01" min="0" max="0.5" value="${a.slack_m}" data-att-slack="${idx}" />
                      </td>
                      ${isEng ? `<td><button class="btn btn-danger btn-sm" data-att-del="${idx}">×</button></td>` : ''}
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </div>
        ` : ''}
      </div>
    </div>
  `;

  const previewFrames = buildPreviewFrameFromConfig(state.dogValidation, vehicle, state.harness, state.dog);
  const sf = state.dogValidation?.scale_factors;
  const widget = mount3DViewportWidget(root.querySelector('#har-preview-viewport'), {
    frames: previewFrames,
    vehicleSpec: vehicle,
    harnessConfig: state.harness,
    dogScale: sf ? [sf.length_x, sf.width_y, sf.height_z] : [1, 1, 1],
    boneMeshes: state.boneMeshes,
    compact: true,
    showPlayback: false,
    showLayers: false,
    titleBadge: 'HARNESS PREVIEW',
    initialLayers: { harnessGeometry: true, harnessAttachments: true, dogModel: true, skeleton: true, vehicleInterior: true },
  });
  cleanupFns.push(() => widget.destroy());

  root.querySelectorAll('[data-hpreset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = presets.find((x) => x.id === btn.dataset.hpreset);
      if (!p) return;
      state.harness = {
        preset_id: p.id,
        name: p.name,
        enabled: p.enabled,
        strap_stiffness_n_m: p.strap_stiffness_n_m,
        strap_damping_n_s_m: p.strap_damping_n_s_m,
        strap_slack_m: p.strap_slack_m,
        components: structuredClone(p.components),
        attachments: structuredClone(p.attachments),
      };
      notify();
    });
  });

  root.querySelector('#har-stiff')?.addEventListener('input', (e) => {
    state.harness.strap_stiffness_n_m = Number(e.target.value);
    root.querySelector('#val-hstiff').textContent = `${fmtNum(e.target.value, 0)} N/m`;
  });
  root.querySelector('#har-slack')?.addEventListener('input', (e) => {
    const sl = Number(e.target.value);
    state.harness.strap_slack_m = sl;
    for (const a of state.harness.attachments) a.slack_m = sl;
    root.querySelector('#val-hslack').textContent = `${fmtNum(sl, 3)} m`;
  });
  root.querySelector('#har-slack')?.addEventListener('change', () => notify());

  root.querySelector('#har-damp')?.addEventListener('input', (e) => {
    state.harness.strap_damping_n_s_m = Number(e.target.value);
    root.querySelector('#val-hdamp').textContent = `${fmtNum(e.target.value, 0)} N·s/m`;
  });

  root.querySelectorAll('[data-comp]').forEach((cb) => {
    cb.addEventListener('change', () => {
      state.harness.components[cb.dataset.comp] = cb.checked;
      notify();
    });
  });

  root.querySelectorAll('[data-att-anchor]').forEach((sel) => {
    sel.addEventListener('change', () => {
      state.harness.attachments[Number(sel.dataset.attAnchor)].vehicle_anchor = sel.value;
      state.harness.preset_id = 'custom';
      notify();
    });
  });
  root.querySelectorAll('[data-att-slack]').forEach((inp) => {
    inp.addEventListener('change', () => {
      state.harness.attachments[Number(inp.dataset.attSlack)].slack_m = Number(inp.value);
      state.harness.preset_id = 'custom';
      notify();
    });
  });
  root.querySelectorAll('[data-att-del]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.harness.attachments.splice(Number(btn.dataset.attDel), 1);
      state.harness.preset_id = 'custom';
      notify();
    });
  });
  root.querySelector('#har-add-strap')?.addEventListener('click', () => {
    const idx = state.harness.attachments.length + 1;
    state.harness.attachments.push({
      id: `custom_strap_${idx}`,
      label: `Custom Tether ${idx}`,
      dog_body: 'torso',
      dog_local_offset_m: [0.02, 0.0, 0.10],
      vehicle_anchor: anchorKeys[0] || 'top_tether',
      stiffness_scale: 1.0,
      slack_m: state.harness.strap_slack_m,
    });
    state.harness.preset_id = 'custom';
    notify();
  });

  root.querySelector('#har-go-compare')?.addEventListener('click', () => { state.route = 'compare'; notify(); });
  root.querySelector('#har-run-btn')?.addEventListener('click', async () => {
    try {
      const req = buildSimulationRequest({
        label: `${state.collision.collision_type.toUpperCase()} ${Math.round(kmhToMph(state.collision.initial_speed_kmh))} mph — ${state.harness.name}`,
      });
      await runSimulationAsync(req, { navigateToResults: true });
    } catch { /* toasted */ }
  });
}
