/**
 * REST API client for the Canine Automotive Collision Simulation FastAPI backend.
 */
const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  const ct = res.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    return res.json();
  }
  return res.text();
}

export const api = {
  getHealth: () => request('/health'),
  getDogModels: () => request('/dogs/models'),
  getDogPresets: () => request('/dogs/presets'),
  getDogMeshes: () => request('/dogs/meshes'),
  configureDog: (payload, save = true) =>
    request(`/dogs/configure?save=${save}`, { method: 'POST', body: JSON.stringify(payload) }),
  listDogConfigs: () => request('/dogs/configs'),
  getVehiclePresets: () => request('/vehicles/presets'),
  getHarnessPresets: () => request('/harnesses/presets'),
  createSimulation: (payload, sync = false) =>
    request(`/simulations?sync=${sync}`, { method: 'POST', body: JSON.stringify(payload) }),
  getSimulation: (id) => request(`/simulations/${id}`),
  getSimulationResults: (id) => request(`/simulations/${id}/results`),
  getSimulationFrames: (id) => request(`/simulations/${id}/frames`),
  getExportUrl: (id, format = 'csv') => `${API_BASE}/simulations/${id}/export?format=${format}`,
  compareSimulations: (payload) =>
    request('/simulations/compare', { method: 'POST', body: JSON.stringify(payload) }),
  listComparisons: () => request('/comparisons'),
  getComparison: (id) => request(`/comparisons/${id}`),
  getComparisonExportUrl: (id, format = 'csv') => `${API_BASE}/comparisons/${id}/export?format=${format}`,
  deleteComparison: (id) => request(`/comparisons/${id}`, { method: 'DELETE' }),
  getHistory: () => request('/history'),
  deleteSimulation: (id) => request(`/simulations/${id}`, { method: 'DELETE' }),
};
