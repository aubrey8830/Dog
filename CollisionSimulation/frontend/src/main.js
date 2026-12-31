/**
 * Main application shell: Topbar with Standard/Engineering Mode toggle, 8-page Sidebar Navigation,
 * backend bootstrap, and lifecycle cleanup for WebGL viewports.
 */
import {
  bootstrapData,
  buildSimulationRequest,
  notify,
  runSimulationAsync,
  showToast,
  state,
  subscribe,
} from './hooks/store.js';
import { escapeHtml } from './components/ui.js';
import { renderDashboardPage } from './pages/DashboardPage.js';
import { renderDogConfigPage } from './pages/DogConfigPage.js';
import { renderCollisionSetupPage } from './pages/CollisionSetupPage.js';
import { renderHarnessDesignerPage } from './pages/HarnessDesignerPage.js';
import { renderComparePage } from './pages/ComparePage.js';
import { renderResultsPage } from './pages/ResultsPage.js';
import { renderHistoryPage } from './pages/HistoryPage.js';
import { renderEngineeringSettingsPage } from './pages/EngineeringSettingsPage.js';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', tag: 'HOME' },
  { id: 'dog', label: 'Dog Configuration', tag: 'MODEL' },
  { id: 'collision', label: 'Collision Setup', tag: 'PULSE' },
  { id: 'harness', label: 'Harness Designer', tag: 'RESTR' },
  { id: 'compare', label: 'Compare Simulations', tag: 'A / B' },
  { id: 'results', label: 'Results and Analysis', tag: 'DATA' },
  { id: 'history', label: 'Simulation History', tag: 'LOG' },
  { id: 'settings', label: 'Engineering Settings', tag: 'SOLVER' },
];

let activeCleanups = [];
let lastRenderedSignature = '';

function runCleanups() {
  for (const fn of activeCleanups) {
    try { fn(); } catch { /* ignore */ }
  }
  activeCleanups = [];
}

function renderApp() {
  const appEl = document.getElementById('app');
  if (!appEl) return;

  const engineName = state.health?.engine_diagnostics?.active_default_engine || 'connecting…';
  const mujocoOk = Boolean(state.health?.engine_diagnostics?.mujoco_available);

  // Build shell once if needed, otherwise update header/nav & page cleanly
  if (!appEl.querySelector('.app-shell')) {
    appEl.innerHTML = `
      <div class="app-shell">
        <header class="topbar">
          <div class="brand">
            <div class="brand-mark">CS</div>
            <div>
              <div class="brand-title">Canine Collision Simulation</div>
              <div class="brand-sub">MusculoskeletalDog · Biomechanics R&amp;D Beta</div>
            </div>
          </div>
          <div class="topbar-controls">
            <div class="engine-pill" id="top-engine-pill">
              <span class="status-dot ${mujocoOk ? '' : 'warn'}"></span>
              <span id="top-engine-text">${escapeHtml(engineName)}</span>
            </div>
            <div class="mode-toggle" role="group" aria-label="Operating Mode">
              <button class="mode-btn ${state.uiMode === 'standard' ? 'active' : ''}" id="mode-standard">Standard Mode</button>
              <button class="mode-btn ${state.uiMode === 'engineering' ? 'active' : ''}" id="mode-engineering">Engineering Mode</button>
            </div>
            <button class="btn btn-primary btn-sm" id="top-run-btn">Run Simulation</button>
          </div>
        </header>

        <aside class="sidebar">
          <div>
            <div class="nav-section-label">Simulation Workbench</div>
            <nav class="nav-list" id="sidebar-nav"></nav>
          </div>
          <div class="sidebar-footer">
            <strong>R&amp;D Prototype — Unvalidated</strong>
            Simulation outputs are for engineering research only and do not predict canine injury or certify restraint safety.
          </div>
        </aside>

        <main class="main-content" id="page-root"></main>
      </div>
    `;

    appEl.querySelector('#mode-standard').addEventListener('click', () => {
      if (state.uiMode !== 'standard') {
        state.uiMode = 'standard';
        showToast('Switched to Standard Mode. All configuration & physics settings preserved.', 'info');
        notify();
      }
    });
    appEl.querySelector('#mode-engineering').addEventListener('click', () => {
      if (state.uiMode !== 'engineering') {
        state.uiMode = 'engineering';
        showToast('Switched to Engineering Mode. Advanced controls & segment inspector unlocked.', 'info');
        notify();
      }
    });
    appEl.querySelector('#top-run-btn').addEventListener('click', async () => {
      try {
        await runSimulationAsync(buildSimulationRequest(), { navigateToResults: true });
      } catch { /* toasted */ }
    });
  }

  // Update topbar indicators
  const engText = appEl.querySelector('#top-engine-text');
  if (engText) engText.textContent = engineName;
  const engDot = appEl.querySelector('#top-engine-pill .status-dot');
  if (engDot) engDot.className = `status-dot ${state.health ? (mujocoOk ? '' : 'warn') : 'err'}`;
  appEl.querySelector('#mode-standard')?.classList.toggle('active', state.uiMode === 'standard');
  appEl.querySelector('#mode-engineering')?.classList.toggle('active', state.uiMode === 'engineering');

  const topRunBtn = appEl.querySelector('#top-run-btn');
  if (topRunBtn) {
    topRunBtn.disabled = Boolean(state.runningSim);
    topRunBtn.textContent = state.runningSim
      ? `Running (${Math.round((state.runningSim.progress || 0) * 100)}%)`
      : 'Run Simulation';
  }

  // Update sidebar navigation
  const navEl = appEl.querySelector('#sidebar-nav');
  navEl.innerHTML = NAV_ITEMS.map((item) => `
    <button class="nav-item ${state.route === item.id ? 'active' : ''}" data-route="${item.id}" id="nav-${item.id}">
      <span>${item.label}</span>
      <span class="nav-tag">${item.tag}</span>
    </button>
  `).join('');

  navEl.querySelectorAll('[data-route]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.route = btn.dataset.route;
      notify();
    });
  });

  // Render active page
  const pageRoot = appEl.querySelector('#page-root');
  if (!state.health) {
    pageRoot.innerHTML = `
      <div class="panel" style="margin-top:24px;">
        <h2 class="panel-title">Connecting to FastAPI Simulation Backend…</h2>
        <p class="page-subtitle">Loading MusculoskeletalDog baseline, presets, and simulation history.</p>
      </div>
    `;
    return;
  }

  runCleanups();
  switch (state.route) {
    case 'dashboard':
      renderDashboardPage(pageRoot, activeCleanups);
      break;
    case 'dog':
      renderDogConfigPage(pageRoot, activeCleanups);
      break;
    case 'collision':
      renderCollisionSetupPage(pageRoot, activeCleanups);
      break;
    case 'harness':
      renderHarnessDesignerPage(pageRoot, activeCleanups);
      break;
    case 'compare':
      renderComparePage(pageRoot, activeCleanups);
      break;
    case 'results':
      renderResultsPage(pageRoot, activeCleanups);
      break;
    case 'history':
      renderHistoryPage(pageRoot, activeCleanups);
      break;
    case 'settings':
      renderEngineeringSettingsPage(pageRoot, activeCleanups);
      break;
    default:
      renderDashboardPage(pageRoot, activeCleanups);
  }
}

subscribe(renderApp);

(async () => {
  renderApp();
  try {
    await bootstrapData();
  } catch (err) {
    const pageRoot = document.getElementById('page-root');
    if (pageRoot) {
      pageRoot.innerHTML = `
        <div class="notice-banner danger">
          <div>
            <strong>Backend Connection Error:</strong> ${escapeHtml(err.message)}<br/>
            Verify the FastAPI server is running on port 8000 (<code>uvicorn app.main:app --port 8000</code>).
          </div>
        </div>
      `;
    }
  }
})();
