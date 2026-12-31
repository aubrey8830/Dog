/**
 * Page 8: Engineering Settings — Solver timestep, integrator, physics engine adapter diagnostics,
 * contact stiffness scaling, stability guards, and original MusculoskeletalDog model audit.
 */
import { escapeHtml, fmtNum, tooltipIcon } from '../components/ui.js';
import { notify, showToast, state } from '../hooks/store.js';

export function renderEngineeringSettingsPage(root) {
  const diag = state.health?.engine_diagnostics || {};
  const manifest = state.dogModels?.manifest || {};
  const live = state.dogModels?.live_verification || {};

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Engineering Settings &amp; Solver Diagnostics</h1>
        <p class="page-subtitle">
          Configure numerical integration, contact compliance, stability safeguards, and inspect physics adapter status.
          Switching between Standard and Engineering Mode preserves all settings without changing physics.
        </p>
      </div>
      <div class="header-actions">
        <button class="btn" id="eng-reset-defaults">Reset Solver Defaults</button>
      </div>
    </div>

    ${!diag.mujoco_available ? `
      <div class="notice-banner info">
        <div>
          <strong>Physics Runtime Status:</strong>
          MuJoCo Python bindings are not installed in this environment (<code>mujoco_available = false</code>).
          The backend is running the verified pure-Python 3D <code>ArticulatedMultibodyEngine</code> parsed directly from <code>musculoskeletal_dog/models/dog.xml</code>.
          Install <code>backend/requirements.txt</code> in a Python environment with PyPI access to activate <code>MuJoCoSimulationEngine</code> automatically via the standardized <code>SimulationEngine</code> interface.
        </div>
      </div>
    ` : ''}

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">Numerical Solver Configuration</h2></div>

        <div class="form-group">
          <label class="form-label">
            <span>Physics Engine Adapter ${tooltipIcon('Auto selects MuJoCo when installed, otherwise falls back to ArticulatedMultibodyEngine.')}</span>
          </label>
          <select class="select" id="eng-engine">
            <option value="auto" ${state.solver.engine === 'auto' ? 'selected' : ''}>Auto (MuJoCo if installed, else Articulated Multibody)</option>
            <option value="articulated_multibody_python" ${state.solver.engine === 'articulated_multibody_python' ? 'selected' : ''}>Articulated Multibody Python (Built-in)</option>
            <option value="mujoco" ${state.solver.engine === 'mujoco' ? 'selected' : ''} ${!diag.mujoco_available ? 'disabled' : ''}>MuJoCo Native Adapter ${!diag.mujoco_available ? '(Not Installed)' : ''}</option>
          </select>
        </div>

        <div class="grid-2">
          <div class="form-group">
            <label class="form-label">
              <span>Simulation Timestep (s) ${tooltipIcon('Smaller timesteps improve contact & stiffness accuracy at higher CPU cost. Range: 0.0005 – 0.01 s.')}</span>
              <span class="form-value-mono" id="val-dt">${state.solver.timestep_s} s</span>
            </label>
            <select class="select mono" id="eng-dt">
              ${[0.0005, 0.001, 0.002, 0.004, 0.005, 0.008].map((v) => `<option value="${v}" ${state.solver.timestep_s === v ? 'selected' : ''}>${v} s (${Math.round(1 / v)} Hz)</option>`).join('')}
            </select>
          </div>
          <div class="form-group">
            <label class="form-label"><span>Time Integrator</span></label>
            <select class="select" id="eng-integrator">
              <option value="semi_implicit_euler" ${state.solver.integrator === 'semi_implicit_euler' ? 'selected' : ''}>Semi-Implicit Euler</option>
              <option value="rk4" ${state.solver.integrator === 'rk4' ? 'selected' : ''}>Midpoint / RK-Refined</option>
              <option value="implicitfast" ${state.solver.integrator === 'implicitfast' ? 'selected' : ''}>MuJoCo ImplicitFast</option>
            </select>
          </div>
        </div>

        <div class="form-group">
          <label class="form-label">
            <span>Frame Recording Rate (FPS)</span>
            <span class="form-value-mono" id="val-fps">${state.solver.record_fps} Hz</span>
          </label>
          <input type="range" class="range" id="eng-fps" min="40" max="240" step="20" value="${state.solver.record_fps}" />
        </div>

        <div class="grid-2">
          <div class="form-group">
            <label class="form-label">
              <span>Contact Stiffness Scale</span>
              <span class="form-value-mono" id="val-cstiff">${fmtNum(state.solver.contact_stiffness_scale, 2)}×</span>
            </label>
            <input type="range" class="range" id="eng-cstiff" min="0.4" max="2.5" step="0.1" value="${state.solver.contact_stiffness_scale}" />
          </div>
          <div class="form-group">
            <label class="form-label">
              <span>Contact Damping Scale</span>
              <span class="form-value-mono" id="val-cdamp">${fmtNum(state.solver.contact_damping_scale, 2)}×</span>
            </label>
            <input type="range" class="range" id="eng-cdamp" min="0.4" max="2.5" step="0.1" value="${state.solver.contact_damping_scale}" />
          </div>
        </div>

        <div class="form-group">
          <label class="form-label">
            <span>Divergence Speed Safeguard (m/s) ${tooltipIcon('Aborts simulation safely if any body velocity exceeds this threshold due to numerical instability.')}</span>
            <span class="form-value-mono" id="val-guard">${fmtNum(state.solver.max_body_speed_m_s, 0)} m/s</span>
          </label>
          <input type="range" class="range" id="eng-guard" min="20" max="150" step="5" value="${state.solver.max_body_speed_m_s}" />
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">System &amp; Physics Adapter Diagnostics</h2></div>
        <div class="mono" style="font-size:12px;color:var(--text-secondary);display:flex;flex-direction:column;gap:7px;">
          <div><strong>Active Default Engine:</strong> ${escapeHtml(diag.active_default_engine)}</div>
          <div><strong>MuJoCo Installed:</strong> ${diag.mujoco_available ? `Yes (${escapeHtml(diag.mujoco_version)})` : 'No'}</div>
          <div><strong>Fallback Solver:</strong> ${escapeHtml(diag.fallback_engine)} (${escapeHtml(diag.fallback_version)})</div>
          <div><strong>Planned Future Adapters:</strong> ${(diag.future_adapters_planned || []).join(', ')}</div>
          <div><strong>Baseline Model Hash:</strong> ${escapeHtml(live.model_version)}</div>
          <div><strong>Parsed Topology:</strong> ${live.body_count} bodies · ${live.joint_count} joints · ${live.muscle_count} spatial muscles</div>
          <div><strong>STL Visual Asset Cache:</strong> ${state.boneMeshes ? `${Object.keys(state.boneMeshes.body_meshes).length} bone meshes (${state.boneMeshes.total_triangles} tris)` : 'Loading…'}</div>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Baseline Canine Repository Audit (Read-Only Original Models)</h2>
        <span class="badge badge-calc">PRESERVED UNMODIFIED</span>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Model File</th><th>Actuation</th><th>Bodies / Joints / Actuators</th><th>Beta Status</th><th>Engineering Suitability Notes</th></tr>
          </thead>
          <tbody>
            ${(manifest.models || []).map((m) => `
              <tr>
                <td class="mono">${escapeHtml(m.id)}</td>
                <td>${escapeHtml(m.actuation_type)}</td>
                <td class="mono">${m.bodies}B / ${m.joints}J / ${m.actuators}A</td>
                <td>${m.beta_recommended ? '<span class="badge badge-calc">RECOMMENDED</span>' : '<span class="badge badge-est">REFERENCE</span>'}</td>
                <td style="font-size:12px;color:var(--text-secondary);">${escapeHtml(m.suitability_notes)}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>
  `;

  root.querySelector('#eng-engine')?.addEventListener('change', (e) => { state.solver.engine = e.target.value; });
  root.querySelector('#eng-dt')?.addEventListener('change', (e) => {
    state.solver.timestep_s = Number(e.target.value);
    root.querySelector('#val-dt').textContent = `${state.solver.timestep_s} s`;
  });
  root.querySelector('#eng-integrator')?.addEventListener('change', (e) => { state.solver.integrator = e.target.value; });
  root.querySelector('#eng-fps')?.addEventListener('input', (e) => {
    state.solver.record_fps = Number(e.target.value);
    root.querySelector('#val-fps').textContent = `${e.target.value} Hz`;
  });
  root.querySelector('#eng-cstiff')?.addEventListener('input', (e) => {
    state.solver.contact_stiffness_scale = Number(e.target.value);
    root.querySelector('#val-cstiff').textContent = `${fmtNum(e.target.value, 2)}×`;
  });
  root.querySelector('#eng-cdamp')?.addEventListener('input', (e) => {
    state.solver.contact_damping_scale = Number(e.target.value);
    root.querySelector('#val-cdamp').textContent = `${fmtNum(e.target.value, 2)}×`;
  });
  root.querySelector('#eng-guard')?.addEventListener('input', (e) => {
    state.solver.max_body_speed_m_s = Number(e.target.value);
    root.querySelector('#val-guard').textContent = `${fmtNum(e.target.value, 0)} m/s`;
  });
  root.querySelector('#eng-reset-defaults')?.addEventListener('click', () => {
    state.solver = {
      engine: 'auto',
      timestep_s: 0.002,
      integrator: 'semi_implicit_euler',
      record_fps: 120,
      contact_stiffness_scale: 1.0,
      contact_damping_scale: 1.0,
      max_body_speed_m_s: 60.0,
    };
    showToast('Solver settings reset to recommended defaults.', 'info');
    notify();
  });
}
