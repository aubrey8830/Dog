/**
 * Page 2: Dog Configuration — Size presets, dimensional scaling, validation, anatomical preview, and persistence.
 */
import { api } from '../services/api.js';
import {
  buildPreviewFrameFromConfig,
  escapeHtml,
  fmtNum,
  kgToLbs,
  kmhToMph,
  lbsToKg,
  mount3DViewportWidget,
  tooltipIcon,
} from '../components/ui.js';
import { notify, showToast, state } from '../hooks/store.js';

export function renderDogConfigPage(root, cleanupFns) {
  const presets = state.dogPresets?.presets || [];
  const val = state.dogValidation;
  const vehicle = (state.vehiclePresets?.vehicles || []).find((v) => v.id === state.collision.vehicle_id) ||
    state.vehiclePresets?.vehicles?.[0];
  const isEng = state.uiMode === 'engineering';
  const weightLbs = kgToLbs(state.dog.weight_kg);

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Dog Configuration</h1>
        <p class="page-subtitle">
          Parametric canine scaling layer separated from the read-only <code>MusculoskeletalDog</code> baseline. Software categories are not breed standards.
        </p>
      </div>
      <div class="header-actions">
        <button class="btn" id="dog-validate-btn">Validate &amp; Recompute Scaling</button>
        <button class="btn btn-primary" id="dog-save-btn">Save Configuration</button>
      </div>
    </div>

    ${val && !val.valid ? `
      <div class="notice-banner danger">
        <div>
          <strong>Unsupported Dog Dimensions Rejected:</strong>
          <ul style="margin:4px 0 0;padding-left:18px;">
            ${val.validation_errors.map((e) => `<li>${escapeHtml(e)}</li>`).join('')}
          </ul>
        </div>
      </div>
    ` : ''}

    ${val && val.validation_warnings?.length ? `
      <div class="notice-banner">
        <div>
          <strong>Scaling Warnings:</strong>
          <ul style="margin:4px 0 0;padding-left:18px;">
            ${val.validation_warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join('')}
          </ul>
        </div>
      </div>
    ` : ''}

    <div class="split-main">
      <div>
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Size Presets</h2>
            <span class="badge badge-est">SOFTWARE CATEGORIES</span>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:12px;">
            ${presets.map((p) => `
              <button class="btn-chip ${state.dog.preset_id === p.id ? 'active' : ''}" data-preset="${p.id}" style="padding:8px;text-align:left;">
                <div style="font-weight:600;">${escapeHtml(p.name)}</div>
                <div style="font-size:10.5px;color:var(--text-muted);">${fmtNum(kgToLbs(p.weight_kg), 0)} lbs · L ${p.body_length_m} m</div>
              </button>
            `).join('')}
          </div>

          <div class="form-group">
            <label class="form-label"><span>Configuration Name</span></label>
            <input class="input" id="dog-name" value="${escapeHtml(state.dog.name)}" />
          </div>

          <div class="form-group">
            <label class="form-label">
              <span>Weight (lbs) ${tooltipIcon('Total canine weight distributed across 61 segments using anatomical mass fractions. Limits: 7–143 lbs (3–65 kg SI internally).')}</span>
              <span class="form-value-mono" id="val-weight">${fmtNum(weightLbs, 1)} lbs (${fmtNum(state.dog.weight_kg, 1)} kg)</span>
            </label>
            <input type="range" class="range" id="dog-weight" min="7" max="143" step="1" value="${Math.round(weightLbs)}" />
          </div>

          <div class="form-group">
            <label class="form-label">
              <span>Body Length (m) ${tooltipIcon('Longitudinal torso/spine length scaling X-axis segment spacing and inertia. Limits: 0.30–1.30 m.')}</span>
              <span class="form-value-mono" id="val-len">${fmtNum(state.dog.body_length_m, 2)} m</span>
            </label>
            <input type="range" class="range" id="dog-length" min="0.30" max="1.30" step="0.01" value="${state.dog.body_length_m}" />
          </div>

          <div class="form-group">
            <label class="form-label">
              <span>Shoulder Height (m) ${tooltipIcon('Vertical standing height at scapula scaling limb length and Z-axis clearance. Limits: 0.18–0.92 m.')}</span>
              <span class="form-value-mono" id="val-height">${fmtNum(state.dog.shoulder_height_m, 2)} m</span>
            </label>
            <input type="range" class="range" id="dog-height" min="0.18" max="0.92" step="0.01" value="${state.dog.shoulder_height_m}" />
          </div>

          <div class="form-group">
            <label class="form-label">
              <span>Chest Circumference (m) ${tooltipIcon('Thoracic girth scaling lateral collision envelope and harness attachment width. Limits: 0.28–1.15 m.')}</span>
              <span class="form-value-mono" id="val-chest">${fmtNum(state.dog.chest_circumference_m, 2)} m</span>
            </label>
            <input type="range" class="range" id="dog-chest" min="0.28" max="1.15" step="0.01" value="${state.dog.chest_circumference_m}" />
          </div>

          <div class="form-group">
            <label class="form-label">
              <span>Neck Circumference (m) ${tooltipIcon('Cervical girth scaling C_1–C_7 segment radii. Must not exceed 92% of chest circumference.')}</span>
              <span class="form-value-mono" id="val-neck">${fmtNum(state.dog.neck_circumference_m, 2)} m</span>
            </label>
            <input type="range" class="range" id="dog-neck" min="0.16" max="0.72" step="0.01" value="${state.dog.neck_circumference_m}" />
          </div>

          <div class="grid-2">
            <div class="form-group">
              <label class="form-label"><span>Body Proportions</span></label>
              <select class="select" id="dog-proportion">
                ${['slender', 'balanced', 'athletic', 'stocky'].map((v) => `<option value="${v}" ${state.dog.body_proportion === v ? 'selected' : ''}>${v}</option>`).join('')}
              </select>
            </div>
            <div class="form-group">
              <label class="form-label"><span>Starting Posture</span></label>
              <select class="select" id="dog-posture">
                <option value="standing" ${state.dog.posture === 'standing' ? 'selected' : ''}>Standing</option>
                <option value="sitting" ${state.dog.posture === 'sitting' ? 'selected' : ''}>Sitting</option>
                <option value="lying_sternal" ${state.dog.posture === 'lying_sternal' ? 'selected' : ''}>Lying (Sternal)</option>
              </select>
            </div>
          </div>

          <div class="form-group">
            <label class="form-label"><span>Initial Vehicle Position</span></label>
            <select class="select" id="dog-vpos">
              <option value="rear_center" ${state.dog.vehicle_position === 'rear_center' ? 'selected' : ''}>Rear Seat — Center</option>
              <option value="rear_left" ${state.dog.vehicle_position === 'rear_left' ? 'selected' : ''}>Rear Seat — Left</option>
              <option value="rear_right" ${state.dog.vehicle_position === 'rear_right' ? 'selected' : ''}>Rear Seat — Right</option>
              <option value="cargo_center" ${state.dog.vehicle_position === 'cargo_center' ? 'selected' : ''}>Cargo Area — Center</option>
              <option value="front_passenger" ${state.dog.vehicle_position === 'front_passenger' ? 'selected' : ''}>Front Passenger Seat</option>
            </select>
          </div>

          ${isEng ? `
            <div class="form-group">
              <label class="form-label"><span>MuJoCo XML Model Variant</span></label>
              <select class="select" id="dog-variant">
                <option value="dog.xml" ${state.dog.model_variant === 'dog.xml' ? 'selected' : ''}>dog.xml (Torque Baseline — Recommended)</option>
                <option value="dog_muscles_Sigmoid.xml" ${state.dog.model_variant === 'dog_muscles_Sigmoid.xml' ? 'selected' : ''}>dog_muscles_Sigmoid.xml (127 Muscles)</option>
                <option value="dog_muscles_Millard.xml" ${state.dog.model_variant === 'dog_muscles_Millard.xml' ? 'selected' : ''}>dog_muscles_Millard.xml (127 Muscles)</option>
              </select>
            </div>
          ` : ''}
        </div>
      </div>

      <div>
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Scaled 3D Canine Anatomy Preview</h2>
            <span class="mono" style="font-size:11px;color:var(--text-muted);">${escapeHtml(val?.model_version || '')}</span>
          </div>
          <div id="dog-preview-viewport"></div>
        </div>

        ${val ? `
          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title">Consistent Biomechanical Scaling Verification</h2>
              <span class="badge ${val.valid ? 'badge-calc' : 'badge-err'}">${val.valid ? 'VALIDATED' : 'INVALID'}</span>
            </div>
            <div class="grid-4" style="margin-bottom:12px;">
              <div class="kpi-card">
                <div class="kpi-label">Total Scaled Weight</div>
                <div class="kpi-value">${fmtNum(kgToLbs(val.total_mass_kg), 1)}<span class="kpi-unit">lbs</span></div>
                <div class="kpi-meta">${fmtNum(val.total_mass_kg, 2)} kg (SI physics)</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Scale (X / Y / Z)</div>
                <div class="kpi-value" style="font-size:15px;">${val.scale_factors.length_x} / ${val.scale_factors.width_y} / ${val.scale_factors.height_z}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Model Topology</div>
                <div class="kpi-value" style="font-size:16px;">${val.segment_count}B · ${val.joint_count}J</div>
                <div class="kpi-meta">${val.muscle_count} muscle tendons</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Baseline COM (m)</div>
                <div class="kpi-value" style="font-size:13px;">[${val.center_of_mass_m.map((c) => fmtNum(c, 2)).join(', ')}]</div>
              </div>
            </div>
            <div class="grid-2" style="font-size:12px;">
              <div>
                <strong style="color:var(--accent-emerald);">Supported Scaled Properties:</strong>
                <ul style="margin:6px 0 0;padding-left:16px;color:var(--text-secondary);">
                  ${val.supported_adjustments.map((s) => `<li>${escapeHtml(s)}</li>`).join('')}
                </ul>
              </div>
              <div>
                <strong style="color:var(--accent-amber);">Not Modeled / Limitations:</strong>
                <ul style="margin:6px 0 0;padding-left:16px;color:var(--text-secondary);">
                  ${val.unsupported_adjustments.map((s) => `<li>${escapeHtml(s)}</li>`).join('')}
                </ul>
              </div>
            </div>
          </div>
        ` : ''}

        ${state.savedDogConfigs.length ? `
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Saved Dog Configurations (${state.savedDogConfigs.length})</h2></div>
            <div class="table-wrap">
              <table class="data-table">
                <thead><tr><th>Name</th><th>Weight</th><th>L × H</th><th>Posture</th><th>Action</th></tr></thead>
                <tbody>
                  ${state.savedDogConfigs.slice(0, 8).map((c) => `
                    <tr>
                      <td>${escapeHtml(c.input.name)}</td>
                      <td class="mono">${fmtNum(kgToLbs(c.input.weight_kg), 1)} lbs</td>
                      <td class="mono">${fmtNum(c.input.body_length_m, 2)} × ${fmtNum(c.input.shoulder_height_m, 2)} m</td>
                      <td>${escapeHtml(c.input.posture)}</td>
                      <td><button class="btn btn-sm" data-load-dog="${c.config_id}">Load</button></td>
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

  // Mount 3D preview
  const previewFrames = buildPreviewFrameFromConfig(val, vehicle, state.harness, state.dog);
  const sf = val?.scale_factors;
  const widget = mount3DViewportWidget(root.querySelector('#dog-preview-viewport'), {
    frames: previewFrames,
    vehicleSpec: vehicle,
    harnessConfig: state.harness,
    dogScale: sf ? [sf.length_x, sf.width_y, sf.height_z] : [1, 1, 1],
    boneMeshes: state.boneMeshes,
    compact: true,
    showPlayback: false,
    showLayers: false,
    titleBadge: 'SCALED ANATOMY',
  });
  cleanupFns.push(() => widget.destroy());

  async function revalidate(save = false) {
    try {
      const res = await api.configureDog(state.dog, save);
      state.dogValidation = res;
      if (save && res.valid) {
        state.savedDogConfigs = await api.listDogConfigs();
        showToast(`Saved dog configuration "${state.dog.name}".`, 'success');
      } else if (save && !res.valid) {
        showToast('Cannot save invalid dog dimensions.', 'error');
      }
      notify();
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  root.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = presets.find((x) => x.id === btn.dataset.preset);
      if (!p) return;
      state.dog = {
        ...state.dog,
        name: p.name,
        preset_id: p.id,
        weight_kg: p.weight_kg,
        body_length_m: p.body_length_m,
        shoulder_height_m: p.shoulder_height_m,
        chest_circumference_m: p.chest_circumference_m,
        neck_circumference_m: p.neck_circumference_m,
        body_proportion: p.body_proportion,
        posture: p.posture,
        vehicle_position: p.vehicle_position,
      };
      state.simLabel = `${state.collision.collision_type.toUpperCase()} ${Math.round(kmhToMph(state.collision.initial_speed_kmh))} mph — ${p.name}`;
      revalidate(false);
    });
  });

  const weightInput = root.querySelector('#dog-weight');
  weightInput?.addEventListener('input', () => {
    const lbs = Number(weightInput.value);
    const kg = Number(lbsToKg(lbs).toFixed(3));
    state.dog.weight_kg = kg;
    state.dog.preset_id = 'custom';
    root.querySelector('#val-weight').textContent = `${fmtNum(lbs, 1)} lbs (${fmtNum(kg, 1)} kg)`;
  });
  weightInput?.addEventListener('change', () => revalidate(false));

  const bindRange = (id, key, labelId, suffix, dec = 2) => {
    const el = root.querySelector(`#${id}`);
    el?.addEventListener('input', () => {
      state.dog[key] = Number(el.value);
      state.dog.preset_id = 'custom';
      root.querySelector(`#${labelId}`).textContent = `${fmtNum(el.value, dec)} ${suffix}`;
    });
    el?.addEventListener('change', () => revalidate(false));
  };
  bindRange('dog-length', 'body_length_m', 'val-len', 'm', 2);
  bindRange('dog-height', 'shoulder_height_m', 'val-height', 'm', 2);
  bindRange('dog-chest', 'chest_circumference_m', 'val-chest', 'm', 2);
  bindRange('dog-neck', 'neck_circumference_m', 'val-neck', 'm', 2);

  root.querySelector('#dog-name')?.addEventListener('change', (e) => { state.dog.name = e.target.value; });
  root.querySelector('#dog-proportion')?.addEventListener('change', (e) => { state.dog.body_proportion = e.target.value; revalidate(false); });
  root.querySelector('#dog-posture')?.addEventListener('change', (e) => { state.dog.posture = e.target.value; revalidate(false); });
  root.querySelector('#dog-vpos')?.addEventListener('change', (e) => { state.dog.vehicle_position = e.target.value; revalidate(false); });
  root.querySelector('#dog-variant')?.addEventListener('change', (e) => { state.dog.model_variant = e.target.value; revalidate(false); });

  root.querySelector('#dog-validate-btn')?.addEventListener('click', () => revalidate(false));
  root.querySelector('#dog-save-btn')?.addEventListener('click', () => revalidate(true));

  root.querySelectorAll('[data-load-dog]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const found = state.savedDogConfigs.find((c) => c.config_id === btn.dataset.loadDog);
      if (found) {
        state.dog = structuredClone(found.input);
        revalidate(false);
        showToast(`Loaded "${found.input.name}".`, 'success');
      }
    });
  });
}
