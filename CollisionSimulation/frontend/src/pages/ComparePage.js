/**
 * Page 5: Compare Simulations — Condition-locked side-by-side 3D playback, metric deltas,
 * overlay synchronized charts, saved comparisons, and export.
 */
import { api } from '../services/api.js';
import { renderTelemetryChart } from '../charts/TelemetryChart.js';
import {
  escapeHtml,
  fmtNum,
  kgToLbs,
  kmhToMph,
  mount3DViewportWidget,
  provenanceBadge,
} from '../components/ui.js';
import {
  buildSimulationRequest,
  notify,
  refreshHistory,
  runSimulationAsync,
  showToast,
  state,
} from '../hooks/store.js';

export function renderComparePage(root, cleanupFns) {
  const completed = state.history.filter((s) => s.status === 'completed');
  const activeCmp = state.activeComparison;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Compare Simulations</h1>
        <p class="page-subtitle">
          Side-by-side condition-locked analysis of restraint designs, passive vs. active behavior, and crash scenarios.
        </p>
      </div>
      <div class="header-actions">
        ${activeCmp ? `
          <a class="btn btn-sm" href="${api.getComparisonExportUrl(activeCmp.comparison.comparison_id, 'csv')}" download>Export CSV</a>
          <a class="btn btn-sm" href="${api.getComparisonExportUrl(activeCmp.comparison.comparison_id, 'json')}" download>Export JSON</a>
        ` : ''}
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Quick Condition-Locked Pair Generator</h2>
        <span class="badge badge-calc">CONDITION LOCK ACTIVE</span>
      </div>
      <p style="margin:0 0 10px;color:var(--text-secondary);font-size:12.5px;">
        Automatically locks dog dimensions (${fmtNum(kgToLbs(state.dog.weight_kg), 1)} lbs, ${escapeHtml(state.dog.posture)}), vehicle (${escapeHtml(state.collision.vehicle_id)}), collision (${escapeHtml(state.collision.collision_type)} ${fmtNum(kmhToMph(state.collision.initial_speed_kmh), 0)} mph / ${fmtNum(state.collision.peak_deceleration_g, 1)} g), duration, and solver timestep (${state.solver.timestep_s} s) identically across both runs while varying only the target engineering variable.
      </p>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary" id="cmp-quick-harness" ${state.runningSim ? 'disabled' : ''}>Run Pair: No Harness vs. 3-Point Vest</button>
        <button class="btn" id="cmp-quick-ab" ${state.runningSim ? 'disabled' : ''}>Run Pair: Basic Tether vs. Dual ISOFIX</button>
        <button class="btn" id="cmp-quick-behavior" ${state.runningSim ? 'disabled' : ''}>Run Pair: Passive vs. Active Bracing</button>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Compare Any Two Completed Simulations</h2>
        <label class="checkbox-row" style="margin:0;">
          <input type="checkbox" id="cmp-lock-toggle" ${state.conditionLockEnabled ? 'checked' : ''} />
          <span>Warn on baseline condition mismatch</span>
        </label>
      </div>
      <div class="grid-3" style="align-items:end;">
        <div class="form-group" style="margin:0;">
          <label class="form-label"><span>Simulation A (Baseline)</span></label>
          <select class="select" id="cmp-sel-a">
            <option value="">— Select Simulation A —</option>
            ${completed.map((s) => `<option value="${s.simulation_id}" ${state.compareSlotA === s.simulation_id ? 'selected' : ''}>${escapeHtml(s.label)} [${s.harness.preset_id}, ${s.behavior.mode}]</option>`).join('')}
          </select>
        </div>
        <div class="form-group" style="margin:0;">
          <label class="form-label"><span>Simulation B (Variant)</span></label>
          <select class="select" id="cmp-sel-b">
            <option value="">— Select Simulation B —</option>
            ${completed.map((s) => `<option value="${s.simulation_id}" ${state.compareSlotB === s.simulation_id ? 'selected' : ''}>${escapeHtml(s.label)} [${s.harness.preset_id}, ${s.behavior.mode}]</option>`).join('')}
          </select>
        </div>
        <div style="display:flex;gap:8px;">
          <button class="btn btn-primary" style="flex:1;" id="cmp-run-btn" ${completed.length < 2 ? 'disabled' : ''}>Compare &amp; Save</button>
        </div>
      </div>
    </div>

    ${activeCmp ? renderActiveComparisonHtml(activeCmp) : `
      <div class="panel">
        <p style="margin:0;color:var(--text-secondary);">
          Select two completed simulations above or launch a Quick Condition-Locked Pair to view synchronized side-by-side 3D playback, delta metrics, and overlay graphs.
        </p>
      </div>
    `}

    ${state.comparisons.length ? `
      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">Saved Comparisons (${state.comparisons.length})</h2></div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>ID</th><th>Study Name</th><th>Sim A vs. Sim B</th><th>Baseline Lock</th><th>Actions</th></tr>
            </thead>
            <tbody>
              ${state.comparisons.map((c) => `
                <tr>
                  <td class="mono">${escapeHtml(c.comparison_id)}</td>
                  <td>${escapeHtml(c.name)}</td>
                  <td style="font-size:12px;">${escapeHtml(c.simulation_a_label)} <strong>vs</strong> ${escapeHtml(c.simulation_b_label)}</td>
                  <td>${c.conditions_matched ? '<span class="badge badge-calc">MATCHED</span>' : `<span class="badge badge-est">${c.mismatched_conditions.length} DIFF</span>`}</td>
                  <td style="display:flex;gap:6px;">
                    <button class="btn btn-sm" data-open-cmp="${c.comparison_id}">Open</button>
                    <a class="btn btn-sm" href="${api.getComparisonExportUrl(c.comparison_id, 'csv')}" download>CSV</a>
                    <button class="btn btn-danger btn-sm" data-del-cmp="${c.comparison_id}">Del</button>
                  </td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
    ` : ''}
  `;

  if (activeCmp) {
    mountComparisonInteractiveViews(root, activeCmp, cleanupFns);
  }

  root.querySelector('#cmp-lock-toggle')?.addEventListener('change', (e) => {
    state.conditionLockEnabled = e.target.checked;
  });
  root.querySelector('#cmp-sel-a')?.addEventListener('change', (e) => { state.compareSlotA = e.target.value; });
  root.querySelector('#cmp-sel-b')?.addEventListener('change', (e) => { state.compareSlotB = e.target.value; });

  async function executeCompare(simAId, simBId, name, allowedVaried = ['harness']) {
    const cmp = await api.compareSimulations({
      name,
      simulation_a_id: simAId,
      simulation_b_id: simBId,
      enforce_condition_lock: state.conditionLockEnabled,
      allowed_varied_dimensions: allowedVaried,
    });
    const [resA, frmA, resB, frmB] = await Promise.all([
      api.getSimulationResults(simAId),
      api.getSimulationFrames(simAId),
      api.getSimulationResults(simBId),
      api.getSimulationFrames(simBId),
    ]);
    state.compareSlotA = simAId;
    state.compareSlotB = simBId;
    state.activeComparison = {
      comparison: cmp,
      simA: { simulation: resA.simulation, results: resA.results, frames: frmA.frames },
      simB: { simulation: resB.simulation, results: resB.results, frames: frmB.frames },
    };
    await refreshHistory();
    notify();
  }

  root.querySelector('#cmp-run-btn')?.addEventListener('click', async () => {
    if (!state.compareSlotA || !state.compareSlotB) {
      showToast('Please select both Simulation A and Simulation B.', 'error');
      return;
    }
    try {
      await executeCompare(state.compareSlotA, state.compareSlotB, 'Saved Side-by-Side Comparison', ['harness', 'behavior']);
      showToast('Comparison generated and saved.', 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  async function runMatchedPair(presetAId, presetBId, studyTitle, modePair = null) {
    const hPresets = state.harnessPresets?.presets || [];
    const getHarness = (pid) => {
      const p = hPresets.find((x) => x.id === pid);
      return p
        ? {
            preset_id: p.id, name: p.name, enabled: p.enabled,
            strap_stiffness_n_m: p.strap_stiffness_n_m, strap_damping_n_s_m: p.strap_damping_n_s_m,
            strap_slack_m: p.strap_slack_m, components: structuredClone(p.components),
            attachments: structuredClone(p.attachments),
          }
        : structuredClone(state.harness);
    };

    try {
      showToast(`Running matched baseline pair: ${studyTitle}…`, 'info');
      const reqA = buildSimulationRequest({
        label: modePair ? `${studyTitle} — Passive` : `${studyTitle} — A (${presetAId})`,
        harness: modePair ? structuredClone(state.harness) : getHarness(presetAId),
        behavior: modePair ? { ...state.behavior, mode: 'passive' } : structuredClone(state.behavior),
      });
      const reqB = buildSimulationRequest({
        label: modePair ? `${studyTitle} — Active` : `${studyTitle} — B (${presetBId})`,
        harness: modePair ? structuredClone(state.harness) : getHarness(presetBId),
        behavior: modePair ? { ...state.behavior, mode: 'active', activation_intensity: 0.8 } : structuredClone(state.behavior),
      });
      const recA = await runSimulationAsync(reqA, { navigateToResults: false });
      const recB = await runSimulationAsync(reqB, { navigateToResults: false });
      await executeCompare(recA.simulation_id, recB.simulation_id, studyTitle, modePair ? ['behavior'] : ['harness']);
      showToast(`Condition-locked comparison "${studyTitle}" ready.`, 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  root.querySelector('#cmp-quick-harness')?.addEventListener('click', () =>
    runMatchedPair('no_harness', 'crash_vest_plate', 'No Harness vs. 3-Point Vest')
  );
  root.querySelector('#cmp-quick-ab')?.addEventListener('click', () =>
    runMatchedPair('basic_chest_harness', 'dual_point_tether', 'Basic Tether vs. Dual ISOFIX')
  );
  root.querySelector('#cmp-quick-behavior')?.addEventListener('click', () =>
    runMatchedPair(null, null, 'Passive vs. Active Bracing', true)
  );

  root.querySelectorAll('[data-open-cmp]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        const cmp = await api.getComparison(btn.dataset.openCmp);
        const [resA, frmA, resB, frmB] = await Promise.all([
          api.getSimulationResults(cmp.simulation_a_id),
          api.getSimulationFrames(cmp.simulation_a_id),
          api.getSimulationResults(cmp.simulation_b_id),
          api.getSimulationFrames(cmp.simulation_b_id),
        ]);
        state.activeComparison = {
          comparison: cmp,
          simA: { simulation: resA.simulation, results: resA.results, frames: frmA.frames },
          simB: { simulation: resB.simulation, results: resB.results, frames: frmB.frames },
        };
        notify();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
  });

  root.querySelectorAll('[data-del-cmp]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      await api.deleteComparison(btn.dataset.delCmp);
      if (state.activeComparison?.comparison?.comparison_id === btn.dataset.delCmp) {
        state.activeComparison = null;
      }
      await refreshHistory();
      showToast('Deleted comparison.', 'info');
    });
  });
}

function renderActiveComparisonHtml(activeCmp) {
  const { comparison: cmp } = activeCmp;
  const maxFrames = Math.max(activeCmp.simA.frames.length, activeCmp.simB.frames.length);

  return `
    ${cmp.conditions_matched ? `
      <div class="notice-banner success">
        <strong>Condition Lock Verified:</strong> All baseline dog, vehicle, collision pulse, duration, and solver parameters match identically between Simulation A and Simulation B.
      </div>
    ` : `
      <div class="notice-banner danger">
        <div>
          <strong>Baseline Condition Mismatch Warning (${cmp.mismatched_conditions.length}):</strong>
          <ul style="margin:4px 0 0;padding-left:18px;">
            ${cmp.mismatched_conditions.map((m) => `<li><strong>${escapeHtml(m.label)}:</strong> A = ${escapeHtml(m.value_a)} vs. B = ${escapeHtml(m.value_b)}</li>`).join('')}
          </ul>
        </div>
      </div>
    `}

    <div class="notice-banner">
      <span>${escapeHtml(cmp.disclaimer)}</span>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Synchronized Side-by-Side 3D Playback — ${escapeHtml(cmp.name)}</h2>
        <div style="display:flex;gap:6px;">
          <button class="btn-chip" data-sync-cam="side">Side</button>
          <button class="btn-chip" data-sync-cam="front">Front</button>
          <button class="btn-chip" data-sync-cam="top">Top</button>
          <button class="btn-chip active" data-sync-cam="free">Free</button>
        </div>
      </div>
      <div class="grid-2">
        <div id="cmp-vp-a"></div>
        <div id="cmp-vp-b"></div>
      </div>
      <div class="playback-bar" style="margin-top:12px;">
        <button class="btn btn-primary btn-sm" id="cmp-play-btn">Play Both</button>
        <button class="btn btn-sm" id="cmp-reset-btn">Reset</button>
        <button class="btn btn-sm" id="cmp-prev-btn">◀</button>
        <button class="btn btn-sm" id="cmp-next-btn">▶</button>
        <input type="range" class="range playback-scrubber" id="cmp-scrubber" min="0" max="${Math.max(0, maxFrames - 1)}" value="0" />
        <span class="mono" style="font-size:12px;min-width:120px;text-align:right;" id="cmp-time-lbl">t = 0.000 s</span>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header"><h2 class="panel-title">Quantitative Comparison Table (Simulation B vs. Simulation A)</h2></div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Measurement</th>
              <th>Provenance</th>
              <th>Sim A (${escapeHtml(cmp.simulation_a_label)})</th>
              <th>Sim B (${escapeHtml(cmp.simulation_b_label)})</th>
              <th>Delta (B − A)</th>
              <th>% Diff</th>
            </tr>
          </thead>
          <tbody>
            ${cmp.metrics.map((m) => `
              <tr>
                <td>${escapeHtml(m.label)} <span class="mono" style="color:var(--text-muted);font-size:11px;">(${escapeHtml(m.unit)})</span></td>
                <td>${provenanceBadge(m.provenance)}</td>
                <td class="mono">${fmtNum(m.value_a, 3)}</td>
                <td class="mono">${fmtNum(m.value_b, 3)}</td>
                <td class="mono">${m.delta_b_minus_a !== null ? `${m.delta_b_minus_a >= 0 ? '+' : ''}${fmtNum(m.delta_b_minus_a, 3)}` : '—'}</td>
                <td class="mono">${m.percent_diff !== null ? `${m.percent_diff >= 0 ? '+' : ''}${fmtNum(m.percent_diff, 1)}%` : '—'}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid-2">
      <div id="cmp-chart-disp"></div>
      <div id="cmp-chart-acc"></div>
      <div id="cmp-chart-force"></div>
      <div id="cmp-chart-neck"></div>
    </div>
  `;
}

function mountComparisonInteractiveViews(root, activeCmp, cleanupFns) {
  const { simA, simB } = activeCmp;
  const maxFrames = Math.max(simA.frames.length, simB.frames.length);
  let idx = 0;
  let playing = false;
  let rafId = null;
  let lastTs = 0;

  const sfA = simA.results.dog_scaling.scale_factors;
  const sfB = simB.results.dog_scaling.scale_factors;

  const wA = mount3DViewportWidget(root.querySelector('#cmp-vp-a'), {
    frames: simA.frames,
    vehicleSpec: simA.results.vehicle_spec,
    harnessConfig: simA.simulation.harness,
    dogScale: [sfA.length_x, sfA.width_y, sfA.height_z],
    boneMeshes: state.boneMeshes,
    compact: true,
    showPlayback: false,
    showLayers: false,
    titleBadge: `SIM A: ${simA.simulation.harness.preset_id}`,
  });
  const wB = mount3DViewportWidget(root.querySelector('#cmp-vp-b'), {
    frames: simB.frames,
    vehicleSpec: simB.results.vehicle_spec,
    harnessConfig: simB.simulation.harness,
    dogScale: [sfB.length_x, sfB.width_y, sfB.height_z],
    boneMeshes: state.boneMeshes,
    compact: true,
    showPlayback: false,
    showLayers: false,
    titleBadge: `SIM B: ${simB.simulation.harness.preset_id}`,
  });

  const scrubber = root.querySelector('#cmp-scrubber');
  const timeLbl = root.querySelector('#cmp-time-lbl');
  const playBtn = root.querySelector('#cmp-play-btn');

  function drawCharts() {
    const tsA = simA.results.timeseries;
    const tsB = simB.results.timeseries;
    const times = tsA.time_s.length >= tsB.time_s.length ? tsA.time_s : tsB.time_s;
    const onSelect = (newIdx) => { stop(); setSyncFrame(newIdx); };

    renderTelemetryChart(root.querySelector('#cmp-chart-disp'), {
      title: 'COM Displacement Comparison',
      yUnit: 'm',
      times,
      currentFrameIndex: idx,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('directly_simulated'),
      series: [
        { label: 'Sim A COM Δ', values: tsA.com_disp_mag_m, color: '#38bdf8' },
        { label: 'Sim B COM Δ', values: tsB.com_disp_mag_m, color: '#10b981' },
      ],
    });
    renderTelemetryChart(root.querySelector('#cmp-chart-acc'), {
      title: 'COM Acceleration Comparison',
      yUnit: 'g',
      times,
      currentFrameIndex: idx,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('calculated'),
      series: [
        { label: 'Sim A Acc (g)', values: tsA.com_acc_g, color: '#38bdf8' },
        { label: 'Sim B Acc (g)', values: tsB.com_acc_g, color: '#f59e0b' },
      ],
    });
    renderTelemetryChart(root.querySelector('#cmp-chart-force'), {
      title: 'Restraint & Contact Force Comparison',
      yUnit: 'N',
      times,
      currentFrameIndex: idx,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('directly_simulated'),
      series: [
        { label: 'Sim A Restraint', values: tsA.harness_force_n, color: '#38bdf8' },
        { label: 'Sim B Restraint', values: tsB.harness_force_n, color: '#10b981' },
        { label: 'Sim A Contact', values: tsA.contact_force_n, color: '#ef4444', dashed: true },
        { label: 'Sim B Contact', values: tsB.contact_force_n, color: '#f59e0b', dashed: true },
      ],
    });
    renderTelemetryChart(root.querySelector('#cmp-chart-neck'), {
      title: 'Cervical Spine Pitch Angle Comparison',
      yUnit: 'deg',
      times,
      currentFrameIndex: idx,
      onSelectFrame: onSelect,
      provenanceBadge: provenanceBadge('directly_simulated'),
      series: [
        { label: 'Sim A Cervical', values: tsA.cervical_pitch_deg, color: '#38bdf8' },
        { label: 'Sim B Cervical', values: tsB.cervical_pitch_deg, color: '#10b981' },
      ],
    });
  }

  function setSyncFrame(newIdx) {
    idx = Math.max(0, Math.min(maxFrames - 1, newIdx));
    wA.setFrame(Math.min(idx, simA.frames.length - 1));
    wB.setFrame(Math.min(idx, simB.frames.length - 1));
    if (scrubber) scrubber.value = String(idx);
    const tVal = (simA.frames[Math.min(idx, simA.frames.length - 1)]?.time_s || 0);
    if (timeLbl) timeLbl.textContent = `t = ${tVal.toFixed(3)} s (${idx}/${maxFrames - 1})`;
    drawCharts();
  }

  function stop() {
    playing = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = null;
    if (playBtn) playBtn.textContent = 'Play Both';
  }

  function tick(ts) {
    if (!playing) return;
    if (!lastTs) lastTs = ts;
    if ((ts - lastTs) >= 32) {
      lastTs = ts;
      setSyncFrame(idx + 1 >= maxFrames ? 0 : idx + 1);
    }
    rafId = requestAnimationFrame(tick);
  }

  playBtn?.addEventListener('click', () => {
    if (playing) stop();
    else { playing = true; lastTs = 0; playBtn.textContent = 'Pause'; rafId = requestAnimationFrame(tick); }
  });
  root.querySelector('#cmp-reset-btn')?.addEventListener('click', () => { stop(); setSyncFrame(0); });
  root.querySelector('#cmp-prev-btn')?.addEventListener('click', () => { stop(); setSyncFrame(idx - 1); });
  root.querySelector('#cmp-next-btn')?.addEventListener('click', () => { stop(); setSyncFrame(idx + 1); });
  scrubber?.addEventListener('input', (e) => { stop(); setSyncFrame(Number(e.target.value)); });

  root.querySelectorAll('[data-sync-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      root.querySelectorAll('[data-sync-cam]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      wA.setCameraPreset(btn.dataset.syncCam);
      wB.setCameraPreset(btn.dataset.syncCam);
    });
  });

  setSyncFrame(0);
  cleanupFns.push(() => { stop(); wA.destroy(); wB.destroy(); });
}
