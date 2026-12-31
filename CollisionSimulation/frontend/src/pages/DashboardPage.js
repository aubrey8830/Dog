/**
 * Page 1: Dashboard — Platform overview, live 3D simulation preview, KPI summary, and primary workflow actions.
 */
import {
  buildPreviewFrameFromConfig,
  escapeHtml,
  fmtNum,
  kgToLbs,
  kmhToMph,
  mount3DViewportWidget,
  provenanceBadge,
  researchNoticeBanner,
} from '../components/ui.js';
import { buildSimulationRequest, notify, runSimulationAsync, state } from '../hooks/store.js';

export function renderDashboardPage(root, cleanupFns) {
  const active = state.activeSimData;
  const completedCount = state.history.filter((s) => s.status === 'completed').length;
  const vehicle = (state.vehiclePresets?.vehicles || []).find((v) => v.id === state.collision.vehicle_id) ||
    state.vehiclePresets?.vehicles?.[0];

  const metrics = active?.results?.metrics;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Canine Automotive Collision Simulation</h1>
        <p class="page-subtitle">
          Computational biomechanics and restraint R&amp;D workbench grounded in the <code>MusculoskeletalDog</code> anatomical model.
        </p>
      </div>
      <div class="header-actions">
        <button class="btn" id="dash-go-dog">Configure Dog</button>
        <button class="btn" id="dash-go-harness">Design Harness</button>
        <button class="btn btn-primary" id="dash-run-now">Run Current Simulation</button>
      </div>
    </div>

    ${researchNoticeBanner(false)}

    <div class="grid-4" style="margin-bottom:16px;">
      <div class="kpi-card">
        <div class="kpi-label"><span>Configured Dog Weight</span>${provenanceBadge('directly_simulated')}</div>
        <div class="kpi-value">${fmtNum(kgToLbs(state.dog.weight_kg), 1)}<span class="kpi-unit">lbs</span></div>
        <div class="kpi-meta">${escapeHtml(state.dog.preset_id)} · ${escapeHtml(state.dog.posture)} · ${state.dogValidation?.segment_count || 61} bodies</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Max COM Displacement</span>${provenanceBadge(metrics ? 'directly_simulated' : 'not_supported')}</div>
        <div class="kpi-value">${metrics ? fmtNum(metrics.max_com_displacement_m.value, 3) : '—'}<span class="kpi-unit">m</span></div>
        <div class="kpi-meta">${active ? escapeHtml(active.simulation.label) : 'Run a simulation to measure'}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Peak COM Acceleration</span>${provenanceBadge(metrics ? 'calculated' : 'not_supported')}</div>
        <div class="kpi-value">${metrics ? fmtNum(metrics.peak_acceleration_g.value, 1) : '—'}<span class="kpi-unit">g</span></div>
        <div class="kpi-meta">${metrics ? `${fmtNum(metrics.peak_acceleration_m_s2.value, 1)} m/s²` : 'Awaiting simulation run'}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Peak Restraint Force</span>${provenanceBadge(metrics?.peak_restraint_force_n?.provenance || 'not_supported')}</div>
        <div class="kpi-value">${metrics ? fmtNum(metrics.peak_restraint_force_n.value, 0) : '—'}<span class="kpi-unit">N</span></div>
        <div class="kpi-meta">Completed runs: ${completedCount} · Comparisons: ${state.comparisons.length}</div>
      </div>
    </div>

    <div class="split-viewer">
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">
            ${active ? `Interactive 3D Playback — ${escapeHtml(active.simulation.label)}` : 'Interactive 3D Baseline Preview (Current Configuration)'}
          </h2>
          ${active ? `<button class="btn btn-sm" id="dash-open-results">Open Full Analysis →</button>` : '<span class="badge badge-est">STATIC PREVIEW</span>'}
        </div>
        <div id="dash-viewport"></div>
      </div>

      <div>
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Active Study Configuration</h2>
            <span class="badge badge-sim">${state.uiMode.toUpperCase()} MODE</span>
          </div>
          <div class="mono" style="font-size:12px;display:flex;flex-direction:column;gap:7px;color:var(--text-secondary);">
            <div><strong>Model:</strong> ${escapeHtml(state.dog.model_variant)}</div>
            <div><strong>Dog:</strong> ${fmtNum(kgToLbs(state.dog.weight_kg), 1)} lbs (${fmtNum(state.dog.weight_kg, 1)} kg) · L=${fmtNum(state.dog.body_length_m, 2)} m · H=${fmtNum(state.dog.shoulder_height_m, 2)} m</div>
            <div><strong>Behavior:</strong> ${escapeHtml(state.behavior.mode)} ${state.behavior.mode === 'active' ? `(${Math.round(state.behavior.activation_intensity * 100)}% ${state.behavior.activation_profile})` : '(zero active muscle drive)'}</div>
            <div><strong>Collision:</strong> ${escapeHtml(state.collision.collision_type)} · ${fmtNum(kmhToMph(state.collision.initial_speed_kmh), 0)} mph · ${fmtNum(state.collision.peak_deceleration_g, 1)} g</div>
            <div><strong>Vehicle:</strong> ${escapeHtml(vehicle?.name || state.collision.vehicle_id)}</div>
            <div><strong>Harness:</strong> ${escapeHtml(state.harness.name)}</div>
            <div><strong>Engine:</strong> ${escapeHtml(state.health?.engine_diagnostics?.active_default_engine || 'initializing')}</div>
          </div>
          <div style="margin-top:14px;display:flex;gap:8px;flex-wrap:wrap;">
            <button class="btn btn-primary" style="flex:1;" id="dash-run-primary">Execute Backend Simulation</button>
            <button class="btn" id="dash-go-compare">Compare Runs</button>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Quick Engineering Workflow</h2>
          </div>
          <ol style="margin:0;padding-left:18px;color:var(--text-secondary);font-size:12.5px;display:flex;flex-direction:column;gap:6px;">
            <li>Configure scaled dog mass, proportions &amp; posture on <strong>Dog Configuration</strong>.</li>
            <li>Choose vehicle cabin, crash pulse &amp; passive/active behavior on <strong>Collision Setup</strong>.</li>
            <li>Select unrestrained baseline or multi-anchor webbing on <strong>Harness Designer</strong>.</li>
            <li>Inspect synchronized 3D kinematics &amp; telemetry on <strong>Results and Analysis</strong>.</li>
            <li>Run condition-locked A/B restraint studies on <strong>Compare Simulations</strong>.</li>
          </ol>
        </div>
      </div>
    </div>
  `;

  const vpEl = root.querySelector('#dash-viewport');
  const frames = active
    ? active.frames
    : buildPreviewFrameFromConfig(state.dogValidation, vehicle, state.harness, state.dog);
  const vspec = active ? active.results.vehicle_spec : vehicle;
  const hcfg = active ? active.simulation.harness : state.harness;
  const sf = active ? active.results.dog_scaling.scale_factors : state.dogValidation?.scale_factors;
  const dogScale = sf ? [sf.length_x, sf.width_y, sf.height_z] : [1, 1, 1];

  const widget = mount3DViewportWidget(vpEl, {
    frames,
    vehicleSpec: vspec,
    harnessConfig: hcfg,
    dogScale,
    boneMeshes: state.boneMeshes,
    showPlayback: Boolean(active),
    showLayers: false,
    titleBadge: active ? 'RECORDED PHYSICS' : 'CONFIG PREVIEW',
  });
  cleanupFns.push(() => widget.destroy());

  root.querySelector('#dash-go-dog')?.addEventListener('click', () => { state.route = 'dog'; notify(); });
  root.querySelector('#dash-go-harness')?.addEventListener('click', () => { state.route = 'harness'; notify(); });
  root.querySelector('#dash-go-compare')?.addEventListener('click', () => { state.route = 'compare'; notify(); });
  root.querySelector('#dash-open-results')?.addEventListener('click', () => { state.route = 'results'; notify(); });

  const triggerRun = async () => {
    try {
      await runSimulationAsync(buildSimulationRequest(), { navigateToResults: true });
    } catch { /* toasted in store */ }
  };
  root.querySelector('#dash-run-now')?.addEventListener('click', triggerRun);
  root.querySelector('#dash-run-primary')?.addEventListener('click', triggerRun);
}
