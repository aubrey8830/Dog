/**
 * Page 7: Simulation History — Traceable archive of saved simulations with reopen, compare, export, and delete.
 */
import { api } from '../services/api.js';
import { escapeHtml, fmtNum, kgToLbs, kmhToMph } from '../components/ui.js';
import {
  applyConfigFromSimulation,
  loadSimulationById,
  notify,
  refreshHistory,
  showToast,
  state,
} from '../hooks/store.js';

export function renderHistoryPage(root) {
  let filterText = '';

  function renderTable() {
    const filtered = state.history.filter((s) => {
      if (!filterText) return true;
      const hay = `${s.simulation_id} ${s.label} ${s.collision.collision_type} ${s.harness.preset_id} ${s.behavior.mode} ${s.status}`.toLowerCase();
      return hay.includes(filterText.toLowerCase());
    });

    const tbody = root.querySelector('#hist-tbody');
    if (!tbody) return;
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--text-muted);padding:24px;">No simulations match the current filter.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered.map((s) => {
      const qm = s.quick_metrics || {};
      const statusBadge = s.status === 'completed'
        ? '<span class="badge badge-calc">COMPLETED</span>'
        : s.status === 'failed'
        ? '<span class="badge badge-err">FAILED</span>'
        : '<span class="badge badge-sim">RUNNING</span>';

      return `
        <tr>
          <td class="mono" style="font-size:11.5px;">${escapeHtml(s.simulation_id)}<div style="color:var(--text-muted);font-size:10px;">${escapeHtml(s.created_at.slice(0, 19).replace('T', ' '))}</div></td>
          <td><strong>${escapeHtml(s.label)}</strong><div style="font-size:11px;color:var(--text-muted);">${escapeHtml(s.physics_engine)} · ${escapeHtml(s.dog.model_variant)}</div></td>
          <td class="mono" style="font-size:12px;">${fmtNum(kgToLbs(s.dog.weight_kg), 1)} lbs · ${escapeHtml(s.dog.posture)}</td>
          <td class="mono" style="font-size:12px;">${escapeHtml(s.collision.collision_type)} · ${fmtNum(kmhToMph(s.collision.initial_speed_kmh), 0)} mph / ${fmtNum(s.collision.peak_deceleration_g, 1)}g</td>
          <td style="font-size:12px;">${escapeHtml(s.harness.preset_id)}</td>
          <td style="font-size:12px;">${escapeHtml(s.behavior.mode)}</td>
          <td>${statusBadge}</td>
          <td class="mono" style="font-size:11.5px;">
            ${s.status === 'completed'
              ? `Δ ${fmtNum(qm.max_com_displacement_m, 3)}m · ${fmtNum(qm.peak_acceleration_g, 1)}g · ${fmtNum(qm.peak_restraint_force_n, 0)}N`
              : escapeHtml(s.error_message || 'In progress')}
          </td>
          <td style="min-width:255px;white-space:nowrap;">
            <div style="display:flex;gap:4px;flex-wrap:nowrap;align-items:center;">
              ${s.status === 'completed' ? `<button class="btn btn-primary btn-sm" data-view="${s.simulation_id}">View</button>` : ''}
              <button class="btn btn-sm" data-reopen="${s.simulation_id}" title="Load these exact settings into configurator">Reopen</button>
              ${s.status === 'completed' ? `<button class="btn btn-sm" data-cmp-a="${s.simulation_id}" title="Assign to Compare Slot A">→A</button>` : ''}
              ${s.status === 'completed' ? `<button class="btn btn-sm" data-cmp-b="${s.simulation_id}" title="Assign to Compare Slot B">→B</button>` : ''}
              ${s.status === 'completed' ? `<a class="btn btn-sm" href="${api.getExportUrl(s.simulation_id, 'csv')}" download>CSV</a>` : ''}
              <button class="btn btn-danger btn-sm" data-del="${s.simulation_id}">Del</button>
            </div>
          </td>
        </tr>
      `;
    }).join('');

    tbody.querySelectorAll('[data-view]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        await loadSimulationById(btn.dataset.view);
        state.route = 'results';
        notify();
      });
    });

    tbody.querySelectorAll('[data-reopen]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sim = state.history.find((x) => x.simulation_id === btn.dataset.reopen);
        if (!sim) return;
        applyConfigFromSimulation(sim);
        state.route = 'collision';
        showToast(`Reopened configuration from ${sim.simulation_id}.`, 'success');
        notify();
      });
    });

    tbody.querySelectorAll('[data-cmp-a]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.compareSlotA = btn.dataset.cmpA;
        showToast(`Assigned ${btn.dataset.cmpA} to Compare Slot A.`, 'info');
      });
    });

    tbody.querySelectorAll('[data-cmp-b]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.compareSlotB = btn.dataset.cmpB;
        state.route = 'compare';
        showToast(`Assigned ${btn.dataset.cmpB} to Compare Slot B.`, 'info');
        notify();
      });
    });

    tbody.querySelectorAll('[data-del]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.dataset.del;
        await api.deleteSimulation(id);
        if (state.activeSimId === id) {
          state.activeSimId = null;
          state.activeSimData = null;
        }
        await refreshHistory();
        showToast(`Deleted simulation ${id}.`, 'info');
      });
    });
  }

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h1>Simulation History &amp; Traceability</h1>
        <p class="page-subtitle">
          Every run is persisted in SQLite with full dog configuration, model hash, physics engine version, solver settings, and trajectory outputs.
        </p>
      </div>
      <div class="header-actions">
        <input class="input" id="hist-search" placeholder="Filter by ID, label, harness, type…" style="width:250px;" />
        <button class="btn" id="hist-refresh">Refresh</button>
      </div>
    </div>

    <div class="panel">
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>ID / Timestamp</th>
              <th>Study Label / Engine</th>
              <th>Dog</th>
              <th>Collision</th>
              <th>Harness</th>
              <th>Behavior</th>
              <th>Status</th>
              <th>Key Outputs</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody id="hist-tbody"></tbody>
        </table>
      </div>
    </div>
  `;

  root.querySelector('#hist-search')?.addEventListener('input', (e) => {
    filterText = e.target.value;
    renderTable();
  });
  root.querySelector('#hist-refresh')?.addEventListener('click', () => refreshHistory());
  renderTable();
}
