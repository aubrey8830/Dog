/**
 * Centralized reactive application store.
 * Preserves all dog, behavior, collision, harness, and solver configurations seamlessly
 * when toggling between Standard Mode and Engineering Mode.
 */
import { api } from '../services/api.js';

export const state = {
  route: 'dashboard',
  uiMode: 'standard', // 'standard' | 'engineering'
  health: null,
  dogModels: null,
  dogPresets: null,
  vehiclePresets: null,
  harnessPresets: null,
  boneMeshes: null,
  savedDogConfigs: [],
  history: [],
  comparisons: [],

  // Active working configuration (shared across Standard & Engineering modes)
  simLabel: 'Frontal 30 mph — Medium Dog Study',
  dog: {
    name: 'Medium Reference Dog',
    preset_id: 'medium',
    model_variant: 'dog.xml',
    weight_kg: 20.0,
    body_length_m: 0.68,
    shoulder_height_m: 0.54,
    chest_circumference_m: 0.65,
    neck_circumference_m: 0.38,
    body_proportion: 'balanced',
    posture: 'standing',
    vehicle_position: 'rear_center',
    yaw_deg: 0.0,
  },
  dogValidation: null,

  behavior: {
    mode: 'passive',
    initial_activation: 0.0,
    activation_timing_s: 0.04,
    activation_intensity: 0.65,
    activation_profile: 'reflex_bracing',
  },

  collision: {
    scenario_id: 'frontal_urban_48',
    collision_type: 'frontal',
    initial_speed_kmh: 48.2803,
    peak_deceleration_g: 22.0,
    pulse_duration_s: 0.11,
    simulation_duration_s: 0.45,
    pulse_shape: 'half_sine',
    vehicle_id: 'sedan_rear_seat',
    dog_orientation_deg: 0.0,
  },

  harness: {
    preset_id: 'no_harness',
    name: 'No Harness (Unrestrained Baseline)',
    enabled: false,
    strap_stiffness_n_m: 28000.0,
    strap_damping_n_s_m: 450.0,
    strap_slack_m: 0.05,
    components: {
      chest_plate: false,
      belly_plate: false,
      back_plate: false,
      shoulder_support: false,
    },
    attachments: [],
  },

  solver: {
    engine: 'auto',
    timestep_s: 0.002,
    integrator: 'semi_implicit_euler',
    record_fps: 120,
    contact_stiffness_scale: 1.0,
    contact_damping_scale: 1.0,
    max_body_speed_m_s: 60.0,
  },

  // Active simulation execution & loaded results
  runningSim: null, // { simulation_id, status, progress, label }
  activeSimId: null,
  activeSimData: null, // { simulation, results, frames }

  // Comparison selections
  compareSlotA: null,
  compareSlotB: null,
  activeComparison: null, // { comparison, simA, simB }
  conditionLockEnabled: true,
};

const listeners = new Set();

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function notify() {
  for (const fn of listeners) fn(state);
}

export function showToast(message, type = 'info') {
  let stack = document.getElementById('toast-stack');
  if (!stack) {
    stack = document.createElement('div');
    stack.id = 'toast-stack';
    stack.className = 'toast-stack';
    document.body.appendChild(stack);
  }
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

export async function bootstrapData() {
  const [health, dogModels, dogPresets, vehiclePresets, harnessPresets, history, comparisons, savedConfigs] =
    await Promise.all([
      api.getHealth(),
      api.getDogModels(),
      api.getDogPresets(),
      api.getVehiclePresets(),
      api.getHarnessPresets(),
      api.getHistory(),
      api.listComparisons(),
      api.listDogConfigs(),
    ]);

  state.health = health;
  state.dogModels = dogModels;
  state.dogPresets = dogPresets;
  state.vehiclePresets = vehiclePresets;
  state.harnessPresets = harnessPresets;
  state.history = history;
  state.comparisons = comparisons;
  state.savedDogConfigs = savedConfigs;

  // Validate initial dog configuration without cluttering DB
  state.dogValidation = await api.configureDog(state.dog, false);

  // Load real canine STL bone meshes asynchronously in background
  api.getDogMeshes().then((meshes) => {
    state.boneMeshes = meshes;
    notify();
  }).catch(() => {});

  // If completed simulations already exist, preload the latest one for Dashboard/Results
  const completed = history.filter((s) => s.status === 'completed');
  if (completed.length > 0 && !state.activeSimId) {
    await loadSimulationById(completed[0].simulation_id);
  }
  if (completed.length >= 2) {
    state.compareSlotA = completed[1].simulation_id;
    state.compareSlotB = completed[0].simulation_id;
  } else if (completed.length === 1) {
    state.compareSlotA = completed[0].simulation_id;
  }
  notify();
}

export async function refreshHistory() {
  state.history = await api.getHistory();
  state.comparisons = await api.listComparisons();
  notify();
}

export async function loadSimulationById(simId) {
  const [resPayload, framesPayload] = await Promise.all([
    api.getSimulationResults(simId),
    api.getSimulationFrames(simId),
  ]);
  state.activeSimId = simId;
  state.activeSimData = {
    simulation: resPayload.simulation,
    results: resPayload.results,
    frames: framesPayload.frames,
  };
  notify();
  return state.activeSimData;
}

export function buildSimulationRequest(overrides = {}) {
  return {
    label: overrides.label || state.simLabel,
    dog: structuredClone(overrides.dog || state.dog),
    behavior: structuredClone(overrides.behavior || state.behavior),
    collision: structuredClone(overrides.collision || state.collision),
    harness: structuredClone(overrides.harness || state.harness),
    solver: structuredClone(overrides.solver || state.solver),
    notes: overrides.notes || '',
  };
}

export async function runSimulationAsync(requestPayload, { navigateToResults = true } = {}) {
  const created = await api.createSimulation(requestPayload, false);
  state.runningSim = created;
  notify();

  // Poll non-blocking until completed or failed
  while (true) {
    await new Promise((r) => setTimeout(r, 180));
    const statusRec = await api.getSimulation(created.simulation_id);
    state.runningSim = statusRec;
    notify();
    if (statusRec.status === 'completed') {
      state.runningSim = null;
      await refreshHistory();
      await loadSimulationById(statusRec.simulation_id);
      showToast(`Simulation "${statusRec.label}" completed (${statusRec.quick_metrics?.frame_count || 0} frames).`, 'success');
      if (navigateToResults) {
        state.route = 'results';
      }
      notify();
      return statusRec;
    }
    if (statusRec.status === 'failed') {
      state.runningSim = null;
      await refreshHistory();
      showToast(`Simulation failed: ${statusRec.error_message || 'Unknown solver error'}`, 'error');
      notify();
      throw new Error(statusRec.error_message || 'Simulation failed');
    }
  }
}

export function applyConfigFromSimulation(sim) {
  state.simLabel = `${sim.label} (Reopened)`;
  state.dog = structuredClone(sim.dog);
  state.behavior = structuredClone(sim.behavior);
  state.collision = structuredClone(sim.collision);
  state.harness = structuredClone(sim.harness);
  state.solver = structuredClone(sim.solver);
  api.configureDog(state.dog, false).then((v) => {
    state.dogValidation = v;
    notify();
  });
  notify();
}
