/**
 * Page 3: Collision Setup — Prescribed collision scenarios, speed/deceleration, vehicle cabin,
 * passive/active canine behavior, and background simulation submission.
 */
import { escapeHtml, fmtNum, kmhToMph, mphToKmh, tooltipIcon } from '../components/ui.js';
import { buildSimulationRequest, notify, runSimulationAsync, state } from '../hooks/store.js';

export function renderCollisionSetupPage(root) {
  const scenarios = state.vehiclePresets?.collision_scenarios || [];
  const vehicles = state.vehiclePresets?.vehicles || [];
  const isEng = state.uiMode === 'engineering';
  const behDoc = state.dogModels?.behavior_documentation;
  const speedMph = kmhToMph(state.collision.initial_speed_kmh);

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Collision Setup &amp; Canine Behavior</h1>
        <p class="page-subtitle">
          Configure vehicle impact conditions, starting orientation, and passive vs. active neuromuscular bracing.
        </p>
      </div>
      <div class="header-actions">
        <button class="btn btn-primary" id="col-run-btn" ${state.runningSim ? 'disabled' : ''}>
          ${state.runningSim ? 'Simulation Running…' : 'Run Simulation'}
        </button>
      </div>
    </div>

    <div class="notice-banner info">
      <div>
        <strong>Prescribed Idealized Collision Pulse:</strong>
        Beta collisions apply a prescribed vehicle deceleration waveform (half-sine, trapezoidal, or constant) inside an idealized rigid/cushioned cabin geometry rather than a finite-element full-vehicle crash reconstruction.
      </div>
    </div>

    ${state.runningSim ? `
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Running Simulation: ${escapeHtml(state.runningSim.label)}</h2>
          <span class="badge badge-sim">${escapeHtml(state.runningSim.status.toUpperCase())} (${Math.round((state.runningSim.progress || 0) * 100)}%)</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${Math.round((state.runningSim.progress || 0) * 100)}%"></div></div>
      </div>
    ` : ''}

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">1. Predefined Collision Scenarios</h2>
        </div>
        <div style="display:flex;flex-direction:column;gap:6px;margin-bottom:14px;">
          ${scenarios.map((sc) => `
            <button class="btn-chip ${state.collision.scenario_id === sc.id ? 'active' : ''}" data-scenario="${sc.id}" style="padding:9px 11px;text-align:left;">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <strong>${escapeHtml(sc.name)}</strong>
                <span class="mono" style="font-size:11px;">${sc.collision_type.toUpperCase()} · ${Math.round(kmhToMph(sc.initial_speed_kmh))} mph · ${sc.peak_deceleration_g} g</span>
              </div>
              <div style="font-size:11px;color:var(--text-muted);margin-top:2px;">${escapeHtml(sc.description)}</div>
            </button>
          `).join('')}
        </div>

        <div class="form-group">
          <label class="form-label"><span>Simulation Study Label</span></label>
          <input class="input" id="col-label" value="${escapeHtml(state.simLabel)}" />
        </div>

        <div class="grid-2">
          <div class="form-group">
            <label class="form-label"><span>Collision Type</span></label>
            <select class="select" id="col-type">
              <option value="frontal" ${state.collision.collision_type === 'frontal' ? 'selected' : ''}>Frontal Collision (+X occupant inertial load)</option>
              <option value="rear" ${state.collision.collision_type === 'rear' ? 'selected' : ''}>Rear Collision (-X into seatback)</option>
              <option value="side" ${state.collision.collision_type === 'side' ? 'selected' : ''}>Side Collision (+Y toward door)</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label"><span>Vehicle Cabin Configuration</span></label>
            <select class="select" id="col-vehicle">
              ${vehicles.map((v) => `<option value="${v.id}" ${state.collision.vehicle_id === v.id ? 'selected' : ''}>${escapeHtml(v.name)}</option>`).join('')}
            </select>
          </div>
        </div>

        <div class="form-group">
          <label class="form-label">
            <span>Initial Vehicle Speed (mph) ${tooltipIcon('Nominal pre-crash speed in mph (converted to SI m/s internally to bound prescribed pulse delta-V).')}</span>
            <span class="form-value-mono" id="val-speed">${fmtNum(speedMph, 0)} mph (${fmtNum(state.collision.initial_speed_kmh / 3.6, 1)} m/s)</span>
          </label>
          <input type="range" class="range" id="col-speed" min="0" max="80" step="1" value="${Math.round(speedMph)}" />
        </div>

        <div class="form-group">
          <label class="form-label">
            <span>Peak Deceleration ${tooltipIcon('Peak prescribed cabin acceleration in g (1 g = 9.80665 m/s²). Set to 0 g for static gravity test.')}</span>
            <span class="form-value-mono" id="val-decel">${fmtNum(state.collision.peak_deceleration_g, 1)} g (${fmtNum(state.collision.peak_deceleration_g * 9.80665, 1)} m/s²)</span>
          </label>
          <input type="range" class="range" id="col-decel" min="0" max="45" step="0.5" value="${state.collision.peak_deceleration_g}" />
        </div>

        ${isEng ? `
          <div class="grid-3">
            <div class="form-group">
              <label class="form-label"><span>Pulse Shape</span></label>
              <select class="select" id="col-shape">
                <option value="half_sine" ${state.collision.pulse_shape === 'half_sine' ? 'selected' : ''}>Half-Sine</option>
                <option value="trapezoidal" ${state.collision.pulse_shape === 'trapezoidal' ? 'selected' : ''}>Trapezoidal</option>
                <option value="constant" ${state.collision.pulse_shape === 'constant' ? 'selected' : ''}>Constant</option>
              </select>
            </div>
            <div class="form-group">
              <label class="form-label"><span>Pulse Dur. (s)</span></label>
              <input type="number" class="input mono" id="col-pulse-dur" step="0.01" min="0.02" max="1.5" value="${state.collision.pulse_duration_s}" />
            </div>
            <div class="form-group">
              <label class="form-label"><span>Sim Dur. (s)</span></label>
              <input type="number" class="input mono" id="col-sim-dur" step="0.05" min="0.1" max="2.5" value="${state.collision.simulation_duration_s}" />
            </div>
          </div>
          <div class="form-group">
            <label class="form-label">
              <span>Dog Yaw Orientation in Cabin (deg)</span>
              <span class="form-value-mono" id="val-orient">${state.collision.dog_orientation_deg}°</span>
            </label>
            <input type="range" class="range" id="col-orient" min="-180" max="180" step="5" value="${state.collision.dog_orientation_deg}" />
          </div>
        ` : ''}
      </div>

      <div>
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">2. Passive vs. Active Canine Behavior</h2>
            <span class="badge badge-est">SIMPLIFIED NEUROMUSCULAR MODEL</span>
          </div>

          <div class="grid-2" style="margin-bottom:14px;">
            <button class="btn-chip ${state.behavior.mode === 'passive' ? 'active' : ''}" data-beh="passive" style="padding:10px;text-align:left;">
              <strong>Passive Behavior</strong>
              <div style="font-size:11px;color:var(--text-muted);margin-top:3px;">Zero active muscle activation. Retains gravity, skeleton, joint limits, passive stiffness/damping &amp; contacts.</div>
            </button>
            <button class="btn-chip ${state.behavior.mode === 'active' ? 'active' : ''}" data-beh="active" style="padding:10px;text-align:left;">
              <strong>Active Bracing Behavior</strong>
              <div style="font-size:11px;color:var(--text-muted);margin-top:3px;">Configurable muscular activation timing, intensity &amp; co-contraction bracing response.</div>
            </button>
          </div>

          ${state.behavior.mode === 'active' ? `
            <div class="form-group">
              <label class="form-label">
                <span>Activation Intensity ${tooltipIcon('Peak normalized muscle bracing intensity (0.0 to 1.0).')}</span>
                <span class="form-value-mono" id="val-act-int">${Math.round(state.behavior.activation_intensity * 100)}%</span>
              </label>
              <input type="range" class="range" id="beh-intensity" min="0" max="1" step="0.05" value="${state.behavior.activation_intensity}" />
            </div>

            ${isEng ? `
              <div class="grid-2">
                <div class="form-group">
                  <label class="form-label">
                    <span>Initial Activation (t=0)</span>
                    <span class="form-value-mono" id="val-act-init">${Math.round(state.behavior.initial_activation * 100)}%</span>
                  </label>
                  <input type="range" class="range" id="beh-init" min="0" max="1" step="0.05" value="${state.behavior.initial_activation}" />
                </div>
                <div class="form-group">
                  <label class="form-label">
                    <span>Onset Timing / Latency (s)</span>
                    <span class="form-value-mono" id="val-act-time">${fmtNum(state.behavior.activation_timing_s, 3)} s</span>
                  </label>
                  <input type="range" class="range" id="beh-timing" min="0" max="0.25" step="0.005" value="${state.behavior.activation_timing_s}" />
                </div>
              </div>
              <div class="form-group">
                <label class="form-label"><span>Activation Profile</span></label>
                <select class="select" id="beh-profile">
                  <option value="reflex_bracing" ${state.behavior.activation_profile === 'reflex_bracing' ? 'selected' : ''}>Reflex Bracing (Exponential rise after onset latency)</option>
                  <option value="ramped" ${state.behavior.activation_profile === 'ramped' ? 'selected' : ''}>Ramped Activation (80 ms linear ramp)</option>
                  <option value="constant" ${state.behavior.activation_profile === 'constant' ? 'selected' : ''}>Constant Activation (Step at onset)</option>
                </select>
              </div>
            ` : `<p style="font-size:12px;color:var(--text-muted);">Switch to <strong>Engineering Mode</strong> in the top bar to configure activation onset latency, initial tone, and time profile.</p>`}
          ` : ''}

          ${behDoc ? `
            <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--border-subtle);font-size:12px;">
              <strong style="color:var(--accent-cyan);">Represented in ${state.behavior.mode === 'passive' ? 'Passive' : 'Active'} Mode:</strong>
              <ul style="margin:4px 0 8px;padding-left:16px;color:var(--text-secondary);">
                ${behDoc[state.behavior.mode].represented.map((x) => `<li>${escapeHtml(x)}</li>`).join('')}
              </ul>
              <strong style="color:var(--accent-amber);">Not Modeled:</strong>
              <ul style="margin:4px 0 0;padding-left:16px;color:var(--text-secondary);">
                ${behDoc[state.behavior.mode].not_represented.map((x) => `<li>${escapeHtml(x)}</li>`).join('')}
              </ul>
            </div>
          ` : ''}
        </div>

        <div class="panel">
          <div class="panel-header"><h2 class="panel-title">3. Active Restraint Summary</h2></div>
          <p style="margin:0 0 10px;color:var(--text-secondary);font-size:12.5px;">
            Current harness: <strong>${escapeHtml(state.harness.name)}</strong>
            (${state.harness.enabled ? `${state.harness.attachments.length} strap(s), k=${state.harness.strap_stiffness_n_m} N/m, slack=${state.harness.strap_slack_m} m` : 'Unrestrained'}).
          </p>
          <button class="btn btn-sm" id="col-go-harness">Modify Harness Configuration →</button>
        </div>
      </div>
    </div>
  `;

  root.querySelectorAll('[data-scenario]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const sc = scenarios.find((x) => x.id === btn.dataset.scenario);
      if (!sc) return;
      state.collision = {
        ...state.collision,
        scenario_id: sc.id,
        collision_type: sc.collision_type,
        initial_speed_kmh: sc.initial_speed_kmh,
        peak_deceleration_g: sc.peak_deceleration_g,
        pulse_duration_s: sc.pulse_duration_s,
        simulation_duration_s: sc.simulation_duration_s,
        pulse_shape: sc.pulse_shape,
      };
      state.simLabel = `${sc.collision_type.toUpperCase()} ${Math.round(kmhToMph(sc.initial_speed_kmh))} mph — ${state.harness.preset_id}`;
      notify();
    });
  });

  root.querySelector('#col-label')?.addEventListener('input', (e) => { state.simLabel = e.target.value; });
  root.querySelector('#col-type')?.addEventListener('change', (e) => { state.collision.collision_type = e.target.value; });
  root.querySelector('#col-vehicle')?.addEventListener('change', (e) => { state.collision.vehicle_id = e.target.value; });

  root.querySelector('#col-speed')?.addEventListener('input', (e) => {
    const mph = Number(e.target.value);
    const kmh = Number(mphToKmh(mph).toFixed(4));
    state.collision.initial_speed_kmh = kmh;
    root.querySelector('#val-speed').textContent = `${fmtNum(mph, 0)} mph (${fmtNum(kmh / 3.6, 1)} m/s)`;
  });
  root.querySelector('#col-decel')?.addEventListener('input', (e) => {
    const g = Number(e.target.value);
    state.collision.peak_deceleration_g = g;
    root.querySelector('#val-decel').textContent = `${fmtNum(g, 1)} g (${fmtNum(g * 9.80665, 1)} m/s²)`;
  });
  root.querySelector('#col-shape')?.addEventListener('change', (e) => { state.collision.pulse_shape = e.target.value; });
  root.querySelector('#col-pulse-dur')?.addEventListener('change', (e) => { state.collision.pulse_duration_s = Number(e.target.value); });
  root.querySelector('#col-sim-dur')?.addEventListener('change', (e) => { state.collision.simulation_duration_s = Number(e.target.value); });
  root.querySelector('#col-orient')?.addEventListener('input', (e) => {
    state.collision.dog_orientation_deg = Number(e.target.value);
    root.querySelector('#val-orient').textContent = `${e.target.value}°`;
  });

  root.querySelectorAll('[data-beh]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.behavior.mode = btn.dataset.beh;
      notify();
    });
  });
  root.querySelector('#beh-intensity')?.addEventListener('input', (e) => {
    state.behavior.activation_intensity = Number(e.target.value);
    root.querySelector('#val-act-int').textContent = `${Math.round(e.target.value * 100)}%`;
  });
  root.querySelector('#beh-init')?.addEventListener('input', (e) => {
    state.behavior.initial_activation = Number(e.target.value);
    root.querySelector('#val-act-init').textContent = `${Math.round(e.target.value * 100)}%`;
  });
  root.querySelector('#beh-timing')?.addEventListener('input', (e) => {
    state.behavior.activation_timing_s = Number(e.target.value);
    root.querySelector('#val-act-time').textContent = `${fmtNum(e.target.value, 3)} s`;
  });
  root.querySelector('#beh-profile')?.addEventListener('change', (e) => { state.behavior.activation_profile = e.target.value; });

  root.querySelector('#col-go-harness')?.addEventListener('click', () => { state.route = 'harness'; notify(); });
  root.querySelector('#col-run-btn')?.addEventListener('click', async () => {
    try {
      await runSimulationAsync(buildSimulationRequest(), { navigateToResults: true });
    } catch { /* toasted */ }
  });
}
