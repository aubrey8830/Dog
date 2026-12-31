/**
 * Page 6: Results and Analysis — Synchronized 3D replay, 11 toggleable visualization layers,
 * Engineering Mode segment picking inspector, provenance-tagged KPIs, synchronized interactive charts,
 * contact/attachment breakdowns, and CSV/JSON/Config exports.
 */
import { api } from '../services/api.js';
import { renderTelemetryChart } from '../charts/TelemetryChart.js';
import {
  escapeHtml,
  fmtNum,
  kgToLbs,
  mount3DViewportWidget,
  provenanceBadge,
  researchNoticeBanner,
} from '../components/ui.js';
import { notify, state } from '../hooks/store.js';

export function renderResultsPage(root, cleanupFns) {
  const active = state.activeSimData;
  const isEng = state.uiMode === 'engineering';

  if (!active) {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <h1>Results &amp; Engineering Analysis</h1>
          <p class="page-subtitle">No completed simulation loaded yet.</p>
        </div>
        <button class="btn btn-primary" id="res-go-col">Configure &amp; Run Simulation</button>
      </div>
      <div class="panel">
        <p style="margin:0;color:var(--text-secondary);">Run a simulation from the Dashboard or Collision Setup page, or open a saved run from Simulation History.</p>
      </div>
    `;
    root.querySelector('#res-go-col')?.addEventListener('click', () => { state.route = 'collision'; notify(); });
    return;
  }

  const { simulation: sim, results: res, frames } = active;
  const m = res.metrics;
  let currentFrame = 0;
  let selectedSeg = 'torso';

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Results &amp; Engineering Analysis</h1>
        <p class="page-subtitle">
          <strong>${escapeHtml(sim.label)}</strong> · <span class="mono">${escapeHtml(sim.simulation_id)}</span> · Engine: <span class="mono">${escapeHtml(sim.physics_engine)}</span>
        </p>
      </div>
      <div class="header-actions">
        <a class="btn btn-sm" href="${api.getExportUrl(sim.simulation_id, 'csv')}" download>Export CSV</a>
        <a class="btn btn-sm" href="${api.getExportUrl(sim.simulation_id, 'config')}" download>Export Config</a>
        <a class="btn btn-sm" href="${api.getExportUrl(sim.simulation_id, 'summary')}" download>Export Summary</a>
        <button class="btn btn-primary btn-sm" id="res-send-cmp">Compare This Run →</button>
      </div>
    </div>

    ${researchNoticeBanner(true)}

    <div class="grid-4" style="margin-bottom:14px;">
      <div class="kpi-card">
        <div class="kpi-label"><span>Max COM Displacement</span>${provenanceBadge(m.max_com_displacement_m.provenance)}</div>
        <div class="kpi-value">${fmtNum(m.max_com_displacement_m.value, 3)}<span class="kpi-unit">m</span></div>
        <div class="kpi-meta">Final: ${fmtNum(m.final_com_displacement_m.value, 3)} m · Skull max: ${fmtNum(m.max_segment_displacement_m.value, 3)} m</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Peak COM Acceleration</span>${provenanceBadge(m.peak_acceleration_g.provenance)}</div>
        <div class="kpi-value">${fmtNum(m.peak_acceleration_g.value, 2)}<span class="kpi-unit">g</span></div>
        <div class="kpi-meta">${fmtNum(m.peak_acceleration_m_s2.value, 1)} m/s² · Avg: ${fmtNum(m.average_acceleration_m_s2.value, 1)} m/s²</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Peak Restraint Force</span>${provenanceBadge(m.peak_restraint_force_n.provenance)}</div>
        <div class="kpi-value">${fmtNum(m.peak_restraint_force_n.value, 0)}<span class="kpi-unit">N</span></div>
        <div class="kpi-meta">${sim.harness.enabled ? `Rel. excursion: ${fmtNum(m.max_relative_harness_movement_m.value, 3)} m` : 'Unrestrained baseline'}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Peak Contact Force</span>${provenanceBadge(m.peak_contact_force_n.provenance)}</div>
        <div class="kpi-value">${fmtNum(m.peak_contact_force_n.value, 0)}<span class="kpi-unit">N</span></div>
        <div class="kpi-meta">Cervical peak: ${fmtNum(m.peak_cervical_angle_deg.value, 1)}° · Lumbar: ${fmtNum(m.peak_lumbar_angle_deg.value, 1)}°</div>
      </div>
    </div>

    <div class="${isEng ? 'split-viewer' : ''}">
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Interactive 3D Simulation Replay (${frames.length} Recorded Frames)</h2>
          <span class="mono" style="font-size:11px;color:var(--text-muted);">${isEng ? 'Click any dog segment in 3D to inspect' : 'Synced with telemetry graphs below'}</span>
        </div>
        <div id="res-viewport"></div>
      </div>

      ${isEng ? `
        <div class="panel" id="res-seg-inspector">
          <div class="panel-header">
            <h2 class="panel-title">Segment Inspector</h2>
            <span class="badge badge-sim">ENGINEERING</span>
          </div>
          <div class="form-group">
            <label class="form-label"><span>Selected Body Segment</span></label>
            <select class="select mono" id="res-seg-select">
              ${res.dog_scaling.segments_summary.map((s) => `<option value="${s.name}" ${s.name === selectedSeg ? 'selected' : ''}>${s.name} (${fmtNum(kgToLbs(s.mass_kg), 2)} lbs)</option>`).join('')}
            </select>
          </div>
          <div id="res-seg-details" class="mono" style="font-size:11.5px;color:var(--text-secondary);display:flex;flex-direction:column;gap:6px;"></div>
        </div>
      ` : ''}
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div id="chart-com"></div>
      <div id="chart-acc"></div>
      <div id="chart-forces"></div>
      <div id="chart-joints"></div>
      ${Object.keys(res.timeseries.attachments || {}).length ? `<div id="chart-attachments" style="grid-column:1 / -1;"></div>` : ''}
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">Contact Events Summary</h2>${provenanceBadge('directly_simulated')}</div>
        ${res.contact_summary.length ? `
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Vehicle Surface</th><th>Peak Force (N)</th><th>Duration (s)</th><th>Contacting Bodies</th></tr></thead>
              <tbody>
                ${res.contact_summary.map((c) => `
                  <tr>
                    <td class="mono">${escapeHtml(c.surface)}</td>
                    <td class="mono">${fmtNum(c.peak_force_n, 1)}</td>
                    <td class="mono">${fmtNum(c.duration_s, 3)}</td>
                    <td style="font-size:11.5px;color:var(--text-secondary);">${escapeHtml(c.bodies.join(', '))}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        ` : `<p style="margin:0;color:var(--text-muted);">No interior surface contacts recorded.</p>`}
      </div>

      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">Harness Attachment Loading &amp; Unmodeled Quantities</h2></div>
        ${res.attachment_loading.length ? `
          <div class="table-wrap" style="margin-bottom:12px;">
            <table class="data-table">
              <thead><tr><th>Attachment</th><th>Peak Force (N)</th><th>Max Stretch (m)</th><th>Peak Time (s)</th></tr></thead>
              <tbody>
                ${res.attachment_loading.map((a) => `
                  <tr>
                    <td>${escapeHtml(a.label)}</td>
                    <td class="mono">${fmtNum(a.peak_force_n, 1)}</td>
                    <td class="mono">${fmtNum(a.max_stretch_m, 4)}</td>
                    <td class="mono">${fmtNum(a.time_of_peak_s, 3)}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        ` : `<p style="margin:0 0 12px;color:var(--text-muted);font-size:12.5px;">No harness straps active in this simulation.</p>`}
        <div style="border-top:1px solid var(--border-subtle);padding-top:10px;font-size:12px;color:var(--text-secondary);display:flex;flex-direction:column;gap:6px;">
          <div>${provenanceBadge('not_supported')} <strong>Thoracic / Organ Injury Risk:</strong> ${escapeHtml(m.thoracic_organ_injury_risk.note)}</div>
          <div>${provenanceBadge('not_supported')} <strong>Bone Fracture Prediction:</strong> ${escapeHtml(m.bone_fracture_prediction.note)}</div>
          <div>${provenanceBadge('estimated')} <strong>Peak Muscle Force Index:</strong> <span class="mono">${fmtNum(m.peak_estimated_muscle_force_n.value, 1)} N</span> (${escapeHtml(sim.behavior.mode)} mode)</div>
        </div>
      </div>
    </div>
  `;

  const sf = res.dog_scaling.scale_factors;
  const dogScale = [sf.length_x, sf.width_y, sf.height_z];

  function updateSegmentInspector() {
    if (!isEng) return;
    const det = root.querySelector('#res-seg-details');
    if (!det) return;
    const segMeta = res.dog_scaling.segments_summary.find((s) => s.name === selectedSeg);
    const f = frames[currentFrame];
    const b = f?.bodies?.[selectedSeg];
    const segAcc = f?.segment_acc_m_s2?.[selectedSeg];
    det.innerHTML = `
      <div><strong>Body:</strong> ${escapeHtml(selectedSeg)}</div>
      <div><strong>Parent:</strong> ${escapeHtml(segMeta?.parent || 'world')}</div>
      <div><strong>Scaled Weight:</strong> ${fmtNum(kgToLbs(segMeta?.mass_kg), 2)} lbs (${fmtNum(segMeta?.mass_kg, 4)} kg)</div>
      <div><strong>Diag Inertia:</strong> [${(segMeta?.inertia_diag_kg_m2 || []).map((v) => fmtNum(v, 5)).join(', ')}] kg·m²</div>
      <div><strong>Collision Radius:</strong> ${fmtNum(segMeta?.collision_radius_m, 4)} m</div>
      <div><strong>World Pos (t=${fmtNum(f?.time_s, 3)}s):</strong> [${(b?.pos || []).map((v) => fmtNum(v, 3)).join(', ')}] m</div>
      <div><strong>World Quat:</strong> [${(b?.quat || []).map((v) => fmtNum(v, 3)).join(', ')}]</div>
      ${segAcc !== undefined ? `<div><strong>Segment Accel:</strong> ${fmtNum(segAcc, 2)} m/s²</div>` : ''}
      <div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border-subtle);">
        <strong>Joint Moments (t=${fmtNum(f?.time_s, 3)}s):</strong><br/>
        Cervical: ${fmtNum(f?.joint_moments_nm?.cervical_pitch, 1)} N·m · Lumbar: ${fmtNum(f?.joint_moments_nm?.lumbar_pitch, 1)} N·m
      </div>
    `;
  }

  let viewportWidget = null;

  function drawAllCharts() {
    const ts = res.timeseries;
    const onSelect = (idx) => {
      currentFrame = idx;
      viewportWidget?.setFrame(idx);
      drawAllCharts();
      updateSegmentInspector();
    };

    renderTelemetryChart(root.querySelector('#chart-com'), {
      title: 'Center-of-Mass Displacement vs. Time',
      yUnit: 'm',
      times: ts.time_s,
      currentFrameIndex: currentFrame,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('directly_simulated'),
      series: [
        { label: 'Total |ΔCOM|', values: ts.com_disp_mag_m, color: '#38bdf8' },
        { label: 'Forward ΔX', values: ts.com_disp_x_m, color: '#10b981' },
        { label: 'Lateral ΔY', values: ts.com_disp_y_m, color: '#f59e0b', dashed: true },
        { label: 'Vertical ΔZ', values: ts.com_disp_z_m, color: '#94a3b8', dashed: true },
      ],
    });

    renderTelemetryChart(root.querySelector('#chart-acc'), {
      title: 'Acceleration vs. Time (COM, Skull & Vehicle Pulse)',
      yUnit: 'm/s²',
      times: ts.time_s,
      currentFrameIndex: currentFrame,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('calculated'),
      series: [
        { label: 'COM Accel', values: ts.com_acc_m_s2, color: '#f59e0b' },
        { label: 'Skull Accel', values: ts.skull_acc_m_s2, color: '#ef4444' },
        { label: 'Pelvis Accel', values: ts.pelvis_acc_m_s2, color: '#38bdf8', dashed: true },
      ],
    });

    renderTelemetryChart(root.querySelector('#chart-forces'), {
      title: 'Restraint & Interior Contact Forces vs. Time',
      yUnit: 'N',
      times: ts.time_s,
      currentFrameIndex: currentFrame,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('directly_simulated'),
      series: [
        { label: 'Harness Restraint', values: ts.harness_force_n, color: '#10b981' },
        { label: 'Vehicle Contact', values: ts.contact_force_n, color: '#ef4444' },
        ...(sim.behavior.mode === 'active'
          ? [{ label: 'Est. Muscle Index', values: ts.estimated_muscle_force_n, color: '#f59e0b', dashed: true }]
          : []),
      ],
    });

    renderTelemetryChart(root.querySelector('#chart-joints'), {
      title: 'Anatomical Joint Angular Excursion vs. Time',
      yUnit: 'deg',
      times: ts.time_s,
      currentFrameIndex: currentFrame,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('directly_simulated'),
      series: [
        { label: 'Cervical Pitch', values: ts.cervical_pitch_deg, color: '#38bdf8' },
        { label: 'Lumbar Pitch', values: ts.lumbar_pitch_deg, color: '#f59e0b' },
        { label: 'Hip L', values: ts.hip_L_deg, color: '#10b981', dashed: true },
        { label: 'Shoulder L', values: ts.shoulder_L_deg, color: '#94a3b8', dashed: true },
      ],
    });

    const attEl = root.querySelector('#chart-attachments');
    if (attEl && Object.keys(ts.attachments || {}).length) {
      const colors = ['#10b981', '#38bdf8', '#f59e0b', '#ef4444'];
      const attSeries = Object.entries(ts.attachments).map(([aid, vals], i) => ({
        label: aid,
        values: vals,
        color: colors[i % colors.length],
      }));
      renderTelemetryChart(attEl, {
        title: 'Per-Attachment Harness Strap Loading vs. Time',
        yUnit: 'N',
        times: ts.time_s,
        currentFrameIndex: currentFrame,
        onSelectFrame: onSelect,
        provenanceBadge: provenanceBadge('directly_simulated'),
        series: attSeries,
      });
    }
  }

  viewportWidget = mount3DViewportWidget(root.querySelector('#res-viewport'), {
    frames,
    vehicleSpec: res.vehicle_spec,
    harnessConfig: sim.harness,
    dogScale,
    boneMeshes: state.boneMeshes,
    showPlayback: true,
    showLayers: true,
    titleBadge: sim.harness.enabled ? sim.harness.preset_id.toUpperCase() : 'UNRESTRAINED',
    onFrameChange: (idx) => {
      currentFrame = idx;
      drawAllCharts();
      updateSegmentInspector();
    },
    onSelectSegment: isEng
      ? (bname) => {
          selectedSeg = bname;
          const sel = root.querySelector('#res-seg-select');
          if (sel) sel.value = bname;
          updateSegmentInspector();
        }
      : null,
  });
  cleanupFns.push(() => viewportWidget.destroy());

  root.querySelector('#res-seg-select')?.addEventListener('change', (e) => {
    selectedSeg = e.target.value;
    viewportWidget.viewer.setSelectedSegment(selectedSeg);
    updateSegmentInspector();
  });

  root.querySelector('#res-send-cmp')?.addEventListener('click', () => {
    state.compareSlotA = sim.simulation_id;
    state.route = 'compare';
    notify();
  });

  drawAllCharts();
  updateSegmentInspector();
}
