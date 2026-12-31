/**
 * Custom WebGL 3D Engineering Viewport for Canine Automotive Collision Simulation.
 *
 * Displays backend-recorded 3D simulation states ONLY (never invents or modifies physics).
 * Renders real canine STL bone meshes fetched from /api/dogs/meshes, anatomical soft-tissue
 * segments, 64 spatial muscle tendon lines, vehicle cabin geometry, harness straps & vest plates,
 * COM trajectory, joints, force/acceleration vectors, and contact bursts.
 */

// --- Lightweight 4x4 Column-Major Matrix & Quaternion Math ---
function mat4Identity() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(eye, center, up) {
  let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[4] = xy; out[8] = xz; out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[1] = yx; out[5] = yy; out[9] = yz; out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[2] = zx; out[6] = zy; out[10] = zz; out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[3] = 0;  out[7] = 0;  out[11] = 0;  out[15] = 1;
  return out;
}

function mat4FromPosQuatScale(pos, quat, scale) {
  const [w, x, y, z] = quat || [1, 0, 0, 0];
  const [sx, sy, sz] = scale || [1, 1, 1];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;

  const out = new Float32Array(16);
  out[0] = (1 - (yy + zz)) * sx;
  out[1] = (xy + wz) * sx;
  out[2] = (xz - wy) * sx;
  out[3] = 0;
  out[4] = (xy - wz) * sy;
  out[5] = (1 - (xx + zz)) * sy;
  out[6] = (yz + wx) * sy;
  out[7] = 0;
  out[8] = (xz + wy) * sz;
  out[9] = (yz - wx) * sz;
  out[10] = (1 - (xx + yy)) * sz;
  out[11] = 0;
  out[12] = pos[0];
  out[13] = pos[1];
  out[14] = pos[2];
  out[15] = 1;
  return out;
}

function quatRotateVec(q, v) {
  const [w, x, y, z] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  return [
    vx + w * tx + (y * tz - z * ty),
    vy + w * ty + (z * tx - x * tz),
    vz + w * tz + (x * ty - y * tx),
  ];
}

function projectPoint(p, vpMat, width, height) {
  const x = vpMat[0] * p[0] + vpMat[4] * p[1] + vpMat[8] * p[2] + vpMat[12];
  const y = vpMat[1] * p[0] + vpMat[5] * p[1] + vpMat[9] * p[2] + vpMat[13];
  const z = vpMat[2] * p[0] + vpMat[6] * p[1] + vpMat[10] * p[2] + vpMat[14];
  const w = vpMat[3] * p[0] + vpMat[7] * p[1] + vpMat[11] * p[2] + vpMat[15];
  if (w <= 0.001) return null;
  return {
    sx: ((x / w) * 0.5 + 0.5) * width,
    sy: (1 - ((y / w) * 0.5 + 0.5)) * height,
    depth: z / w,
  };
}

// --- Procedural Unit Primitives (Sphere & Box) ---
function createUnitSphere(latBands = 10, lonBands = 14) {
  const pos = [];
  const norm = [];
  for (let lat = 0; lat < latBands; lat++) {
    const t0 = (lat * Math.PI) / latBands;
    const t1 = ((lat + 1) * Math.PI) / latBands;
    for (let lon = 0; lon < lonBands; lon++) {
      const p0 = (lon * 2 * Math.PI) / lonBands;
      const p1 = ((lon + 1) * 2 * Math.PI) / lonBands;
      const v = (t, p) => [Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)];
      const a = v(t0, p0), b = v(t1, p0), c = v(t1, p1), d = v(t0, p1);
      for (const pt of [a, b, c, a, c, d]) {
        pos.push(...pt);
        norm.push(...pt);
      }
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(norm), count: pos.length / 3 };
}

function createUnitBox() {
  const faces = [
    { n: [1, 0, 0],  v: [[1,-1,-1],[1,1,-1],[1,1,1],[1,-1,1]] },
    { n: [-1, 0, 0], v: [[-1,-1,1],[-1,1,1],[-1,1,-1],[-1,-1,-1]] },
    { n: [0, 1, 0],  v: [[-1,1,-1],[-1,1,1],[1,1,1],[1,1,-1]] },
    { n: [0, -1, 0], v: [[1,-1,-1],[1,-1,1],[-1,-1,1],[-1,-1,-1]] },
    { n: [0, 0, 1],  v: [[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]] },
    { n: [0, 0, -1], v: [[-1,1,-1],[1,1,-1],[1,-1,-1],[-1,-1,-1]] },
  ];
  const pos = [];
  const norm = [];
  for (const f of faces) {
    const [a, b, c, d] = f.v;
    for (const pt of [a, b, c, a, c, d]) {
      pos.push(pt[0] * 0.5, pt[1] * 0.5, pt[2] * 0.5);
      norm.push(...f.n);
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(norm), count: pos.length / 3 };
}

// Segment soft-tissue display dimensions (local semi-axes)
const BODY_ENVELOPE_SPECS = {
  torso:       { scale: [0.21, 0.10, 0.115], color: [0.64, 0.53, 0.42, 0.82] },
  pelvis:      { scale: [0.11, 0.088, 0.085], color: [0.60, 0.49, 0.39, 0.82] },
  skull:       { scale: [0.095, 0.058, 0.055], color: [0.68, 0.57, 0.45, 0.86] },
  jaw:         { scale: [0.06, 0.032, 0.025], color: [0.58, 0.48, 0.38, 0.86] },
  C_7:         { scale: [0.055, 0.058, 0.058], color: [0.62, 0.51, 0.41, 0.80] },
  C_5:         { scale: [0.048, 0.050, 0.050], color: [0.62, 0.51, 0.41, 0.80] },
  C_3:         { scale: [0.045, 0.045, 0.045], color: [0.62, 0.51, 0.41, 0.80] },
  C_1:         { scale: [0.042, 0.042, 0.042], color: [0.62, 0.51, 0.41, 0.80] },
  L_1:         { scale: [0.06, 0.078, 0.082], color: [0.61, 0.50, 0.40, 0.80] },
  L_3:         { scale: [0.06, 0.074, 0.078], color: [0.61, 0.50, 0.40, 0.80] },
  L_5:         { scale: [0.06, 0.072, 0.075], color: [0.61, 0.50, 0.40, 0.80] },
  L_7:         { scale: [0.06, 0.076, 0.076], color: [0.61, 0.50, 0.40, 0.80] },
  scapula_L:   { scale: [0.045, 0.028, 0.072], color: [0.57, 0.47, 0.38, 0.82] },
  scapula_R:   { scale: [0.045, 0.028, 0.072], color: [0.57, 0.47, 0.38, 0.82] },
  upper_arm_L: { scale: [0.036, 0.032, 0.082], color: [0.58, 0.48, 0.39, 0.82] },
  upper_arm_R: { scale: [0.036, 0.032, 0.082], color: [0.58, 0.48, 0.39, 0.82] },
  lower_arm_L: { scale: [0.028, 0.026, 0.095], color: [0.55, 0.45, 0.36, 0.84] },
  lower_arm_R: { scale: [0.028, 0.026, 0.095], color: [0.55, 0.45, 0.36, 0.84] },
  hand_L:      { scale: [0.036, 0.024, 0.032], color: [0.50, 0.41, 0.33, 0.88] },
  hand_R:      { scale: [0.036, 0.024, 0.032], color: [0.50, 0.41, 0.33, 0.88] },
  upper_leg_L: { scale: [0.048, 0.040, 0.092], color: [0.58, 0.48, 0.39, 0.82] },
  upper_leg_R: { scale: [0.048, 0.040, 0.092], color: [0.58, 0.48, 0.39, 0.82] },
  lower_leg_L: { scale: [0.032, 0.028, 0.095], color: [0.55, 0.45, 0.36, 0.84] },
  lower_leg_R: { scale: [0.032, 0.028, 0.095], color: [0.55, 0.45, 0.36, 0.84] },
  foot_L:      { scale: [0.038, 0.024, 0.036], color: [0.50, 0.41, 0.33, 0.88] },
  foot_R:      { scale: [0.038, 0.024, 0.036], color: [0.50, 0.41, 0.33, 0.88] },
  Ca_1:        { scale: [0.035, 0.022, 0.022], color: [0.54, 0.44, 0.36, 0.84] },
  Ca_5:        { scale: [0.042, 0.018, 0.018], color: [0.54, 0.44, 0.36, 0.84] },
  Ca_10:       { scale: [0.048, 0.014, 0.014], color: [0.54, 0.44, 0.36, 0.84] },
  Ca_15:       { scale: [0.045, 0.012, 0.012], color: [0.54, 0.44, 0.36, 0.84] },
};

const BONE_LINKS = [
  ['torso', 'L_1'], ['L_1', 'L_3'], ['L_3', 'L_5'], ['L_5', 'L_7'], ['L_7', 'pelvis'],
  ['torso', 'C_7'], ['C_7', 'C_5'], ['C_5', 'C_3'], ['C_3', 'C_1'], ['C_1', 'skull'], ['skull', 'jaw'],
  ['torso', 'scapula_L'], ['scapula_L', 'upper_arm_L'], ['upper_arm_L', 'lower_arm_L'], ['lower_arm_L', 'hand_L'], ['hand_L', 'finger_L'],
  ['torso', 'scapula_R'], ['scapula_R', 'upper_arm_R'], ['upper_arm_R', 'lower_arm_R'], ['lower_arm_R', 'hand_R'], ['hand_R', 'finger_R'],
  ['pelvis', 'upper_leg_L'], ['upper_leg_L', 'lower_leg_L'], ['lower_leg_L', 'foot_L'], ['foot_L', 'toe_L'],
  ['pelvis', 'upper_leg_R'], ['upper_leg_R', 'lower_leg_R'], ['lower_leg_R', 'foot_R'], ['foot_R', 'toe_R'],
  ['pelvis', 'Ca_1'], ['Ca_1', 'Ca_5'], ['Ca_5', 'Ca_10'], ['Ca_10', 'Ca_15'], ['Ca_15', 'Ca_21'],
];

const CAMERA_PRESETS = {
  side:  { yaw: -Math.PI / 2, pitch: 0.18, dist: 2.15, target: [0.0, 0.0, 0.62] },
  front: { yaw: 0.0,          pitch: 0.20, dist: 2.25, target: [0.0, 0.0, 0.62] },
  rear:  { yaw: Math.PI,      pitch: 0.22, dist: 2.25, target: [0.0, 0.0, 0.62] },
  top:   { yaw: -Math.PI / 2, pitch: 1.48, dist: 2.35, target: [0.0, 0.0, 0.55] },
  free:  { yaw: -0.78,        pitch: 0.34, dist: 2.25, target: [0.0, 0.0, 0.60] },
};

export const DEFAULT_LAYERS = {
  dogModel: true,
  skeleton: true,
  muscles: false,
  centerOfMass: true,
  joints: false,
  forceVectors: true,
  accelerationVectors: false,
  harnessGeometry: true,
  harnessAttachments: true,
  contacts: true,
  vehicleInterior: true,
};

export class WebGL3DViewer {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.onSelectSegment = options.onSelectSegment || null;
    this.selectedSegment = null;
    this.layers = { ...DEFAULT_LAYERS, ...(options.layers || {}) };

    // Camera spherical orbit state (Z-up)
    this.cam = { ...CAMERA_PRESETS.free, target: [...CAMERA_PRESETS.free.target] };
    this.frames = [];
    this.frameIndex = 0;
    this.vehicleSpec = null;
    this.harnessConfig = null;
    this.dogScale = [1, 1, 1];
    this.boneMeshes = null;
    this.musclePaths = [];
    this._gpuMeshes = {};
    this._vpMatrix = mat4Identity();

    this.gl = canvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: true });
    if (this.gl) {
      this._initGL();
    }
    this._bindPointerControls();
    this._resizeObserver = new ResizeObserver(() => this.render());
    this._resizeObserver.observe(canvas);
  }

  destroy() {
    this._resizeObserver?.disconnect();
  }

  _initGL() {
    const gl = this.gl;

    // Lit mesh shader
    const meshVS = `
      attribute vec3 aPos;
      attribute vec3 aNorm;
      uniform mat4 uVP;
      uniform mat4 uModel;
      varying vec3 vNorm;
      void main() {
        gl_Position = uVP * uModel * vec4(aPos, 1.0);
        vNorm = normalize(mat3(uModel) * aNorm);
      }
    `;
    const meshFS = `
      precision mediump float;
      varying vec3 vNorm;
      uniform vec4 uColor;
      void main() {
        vec3 n = normalize(vNorm);
        vec3 l1 = normalize(vec3(0.55, 0.45, 0.85));
        vec3 l2 = normalize(vec3(-0.6, -0.4, 0.4));
        float d1 = max(dot(n, l1), 0.0);
        float d2 = max(dot(n, l2), 0.0) * 0.35;
        float hemi = 0.28 + 0.14 * (n.z * 0.5 + 0.5);
        vec3 lit = uColor.rgb * (hemi + d1 * 0.65 + d2);
        gl_FragColor = vec4(lit, uColor.a);
      }
    `;

    // Line shader
    const lineVS = `
      attribute vec3 aPos;
      uniform mat4 uVP;
      void main() {
        gl_Position = uVP * vec4(aPos, 1.0);
        gl_PointSize = 6.0;
      }
    `;
    const lineFS = `
      precision mediump float;
      uniform vec4 uColor;
      void main() {
        gl_FragColor = uColor;
      }
    `;

    this._meshProg = this._compileProgram(meshVS, meshFS);
    this._lineProg = this._compileProgram(lineVS, lineFS);

    this._sphere = this._uploadMesh(createUnitSphere(10, 14));
    this._box = this._uploadMesh(createUnitBox());
    this._lineBuf = gl.createBuffer();

    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  _compileProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = gl.createShader(gl.VERTEX_SHADER);
    gl.shaderSource(vs, vsSrc);
    gl.compileShader(vs);
    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(fs, fsSrc);
    gl.compileShader(fs);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    return prog;
  }

  _uploadMesh(geom) {
    const gl = this.gl;
    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geom.positions, gl.STATIC_DRAW);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geom.normals, gl.STATIC_DRAW);

    return { posBuf, normBuf, count: geom.count };
  }

  setSkeletonAssets(meshPayload) {
    if (!meshPayload) return;
    this.boneMeshes = meshPayload.body_meshes || {};
    this.musclePaths = meshPayload.muscle_paths || [];
    if (this.gl) {
      this._gpuMeshes = {};
      for (const [bname, data] of Object.entries(this.boneMeshes)) {
        this._gpuMeshes[bname] = this._uploadMesh({
          positions: new Float32Array(data.positions),
          normals: new Float32Array(data.normals),
          count: data.positions.length / 3,
        });
      }
    }
    this.render();
  }

  setSimulationData({ frames, vehicleSpec, harnessConfig, dogScale }) {
    this.frames = frames || [];
    this.frameIndex = Math.min(this.frameIndex, Math.max(0, this.frames.length - 1));
    this.vehicleSpec = vehicleSpec || this.vehicleSpec;
    this.harnessConfig = harnessConfig || null;
    this.dogScale = dogScale || [1, 1, 1];
    this.render();
  }

  setFrameIndex(idx) {
    if (!this.frames.length) return;
    this.frameIndex = Math.max(0, Math.min(this.frames.length - 1, idx));
    this.render();
  }

  setLayer(name, enabled) {
    this.layers[name] = Boolean(enabled);
    this.render();
  }

  setCameraPreset(presetName) {
    const p = CAMERA_PRESETS[presetName] || CAMERA_PRESETS.free;
    this.cam = { ...p, target: [...p.target] };
    this.render();
  }

  setSelectedSegment(bodyName) {
    this.selectedSegment = bodyName;
    this.render();
  }

  _bindPointerControls() {
    let dragging = false;
    let mode = 'orbit';
    let lastX = 0, lastY = 0;
    let movedDist = 0;

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    this.canvas.addEventListener('mousedown', (e) => {
      dragging = true;
      mode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
      lastX = e.clientX;
      lastY = e.clientY;
      movedDist = 0;
    });

    window.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      movedDist += Math.hypot(dx, dy);
      lastX = e.clientX;
      lastY = e.clientY;

      if (mode === 'orbit') {
        this.cam.yaw -= dx * 0.007;
        this.cam.pitch = Math.max(-1.45, Math.min(1.52, this.cam.pitch + dy * 0.007));
      } else {
        const panScale = this.cam.dist * 0.0018;
        const rightX = -Math.sin(this.cam.yaw);
        const rightY = Math.cos(this.cam.yaw);
        this.cam.target[0] -= dx * panScale * rightX;
        this.cam.target[1] -= dx * panScale * rightY;
        this.cam.target[2] += dy * panScale;
      }
      this.render();
    });

    window.addEventListener('mouseup', (e) => {
      if (!dragging) return;
      dragging = false;
      if (movedDist < 5 && this.onSelectSegment && this.frames.length) {
        this._handlePick(e.clientX, e.clientY);
      }
    });

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.cam.dist = Math.max(0.65, Math.min(6.0, this.cam.dist * (1 + e.deltaY * 0.0012)));
      this.render();
    }, { passive: false });
  }

  _handlePick(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const frame = this.frames[this.frameIndex];
    if (!frame || !frame.bodies) return;

    let best = null;
    let bestDist = 28; // px threshold
    for (const [bname, bdata] of Object.entries(frame.bodies)) {
      const proj = projectPoint(bdata.pos, this._vpMatrix, rect.width, rect.height);
      if (!proj) continue;
      const d = Math.hypot(proj.sx - px, proj.sy - py);
      if (d < bestDist) {
        bestDist = d;
        best = bname;
      }
    }
    if (best) {
      this.selectedSegment = best;
      this.render();
      this.onSelectSegment(best);
    }
  }

  _drawMesh(gpuObj, modelMat, color) {
    const gl = this.gl;
    gl.useProgram(this._meshProg);

    const aPos = gl.getAttribLocation(this._meshProg, 'aPos');
    gl.bindBuffer(gl.ARRAY_BUFFER, gpuObj.posBuf);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

    const aNorm = gl.getAttribLocation(this._meshProg, 'aNorm');
    gl.bindBuffer(gl.ARRAY_BUFFER, gpuObj.normBuf);
    gl.enableVertexAttribArray(aNorm);
    gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, 0, 0);

    gl.uniformMatrix4fv(gl.getUniformLocation(this._meshProg, 'uVP'), false, this._vpMatrix);
    gl.uniformMatrix4fv(gl.getUniformLocation(this._meshProg, 'uModel'), false, modelMat);
    gl.uniform4fv(gl.getUniformLocation(this._meshProg, 'uColor'), color);

    gl.drawArrays(gl.TRIANGLES, 0, gpuObj.count);
  }

  _drawLines(vertsArray, color, mode = null) {
    if (!vertsArray.length) return;
    const gl = this.gl;
    gl.useProgram(this._lineProg);
    const aPos = gl.getAttribLocation(this._lineProg, 'aPos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this._lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertsArray), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(this._lineProg, 'uVP'), false, this._vpMatrix);
    gl.uniform4fv(gl.getUniformLocation(this._lineProg, 'uColor'), color);
    gl.drawArrays(mode ?? gl.LINES, 0, vertsArray.length / 3);
  }

  _drawArrow(start, vec, scale, color) {
    const mag = Math.hypot(vec[0], vec[1], vec[2]);
    if (mag < 1e-4) return;
    const len = Math.min(0.65, mag * scale);
    const ux = vec[0] / mag, uy = vec[1] / mag, uz = vec[2] / mag;
    const end = [start[0] + ux * len, start[1] + uy * len, start[2] + uz * len];
    this._drawLines([...start, ...end], color);
    this._drawMesh(this._sphere, mat4FromPosQuatScale(end, [1, 0, 0, 0], [0.016, 0.016, 0.016]), color);
  }

  render() {
    const gl = this.gl;
    if (!gl) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.clearColor(0.035, 0.051, 0.075, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // Camera view-projection
    const { yaw, pitch, dist, target } = this.cam;
    const eye = [
      target[0] + dist * Math.cos(pitch) * Math.cos(yaw),
      target[1] + dist * Math.cos(pitch) * Math.sin(yaw),
      target[2] + dist * Math.sin(pitch),
    ];
    const proj = mat4Perspective((46 * Math.PI) / 180, w / h, 0.05, 30.0);
    const view = mat4LookAt(eye, target, [0, 0, 1]);
    this._vpMatrix = mat4Multiply(proj, view);

    // 1. Metric reference floor grid + axes
    const gridVerts = [];
    for (let g = -1.2; g <= 1.201; g += 0.2) {
      gridVerts.push(g, -1.0, 0.001, g, 1.0, 0.001);
      gridVerts.push(-1.2, g * 0.83, 0.001, 1.2, g * 0.83, 0.001);
    }
    this._drawLines(gridVerts, [0.14, 0.20, 0.28, 0.75]);
    // Forward +X (red), Left +Y (green), Up +Z (blue) origin triad
    this._drawLines([-1.15, -0.92, 0.01, -0.90, -0.92, 0.01], [0.94, 0.27, 0.27, 0.9]);
    this._drawLines([-1.15, -0.92, 0.01, -1.15, -0.67, 0.01], [0.06, 0.73, 0.51, 0.9]);
    this._drawLines([-1.15, -0.92, 0.01, -1.15, -0.92, 0.26], [0.22, 0.74, 0.97, 0.9]);

    const frame = this.frames[this.frameIndex];

    // 2. Vehicle Interior Layer (opaque floor/seat + semi-transparent barrier)
    if (this.layers.vehicleInterior && this.vehicleSpec) {
      this._renderVehicleInterior(this.vehicleSpec);
    }

    if (!frame || !frame.bodies) return;
    const bodies = frame.bodies;
    const [sx, sy, sz] = this.dogScale;

    // 3. Skeleton Layer (real canine STL meshes + kinematic bone links)
    if (this.layers.skeleton) {
      const linkVerts = [];
      for (const [a, b] of BONE_LINKS) {
        if (bodies[a] && bodies[b]) {
          linkVerts.push(...bodies[a].pos, ...bodies[b].pos);
        }
      }
      this._drawLines(linkVerts, [0.85, 0.80, 0.68, 0.85]);

      for (const [bname, gpuObj] of Object.entries(this._gpuMeshes)) {
        const b = bodies[bname];
        if (!b) continue;
        const isSel = bname === this.selectedSegment;
        const col = isSel ? [0.22, 0.75, 0.98, 1.0] : [0.82, 0.78, 0.70, 1.0];
        this._drawMesh(gpuObj, mat4FromPosQuatScale(b.pos, b.quat, [sx, sy, sz]), col);
      }
    }

    // 4. Muscles Layer (64 real anatomical spatial tendons from dog_muscles_Sigmoid.xml)
    if (this.layers.muscles && this.musclePaths.length) {
      const act = frame.behavior?.activation || 0;
      const mColor = [0.72 + 0.26 * act, 0.16 + 0.25 * act, 0.18, 0.78];
      const mVerts = [];
      for (const mp of this.musclePaths) {
        let prevPt = null;
        for (const site of mp.sites) {
          const b = bodies[site.body];
          if (!b) continue;
          const scaledLocal = [site.pos[0] * sx, site.pos[1] * sy, site.pos[2] * sz];
          const rot = quatRotateVec(b.quat, scaledLocal);
          const wpt = [b.pos[0] + rot[0], b.pos[1] + rot[1], b.pos[2] + rot[2]];
          if (prevPt) {
            mVerts.push(...prevPt, ...wpt);
          }
          prevPt = wpt;
        }
      }
      this._drawLines(mVerts, mColor);
    }

    // 5. Joint Locations Layer
    if (this.layers.joints) {
      for (const [bname, b] of Object.entries(bodies)) {
        const isSel = bname === this.selectedSegment;
        const col = isSel ? [0.22, 0.75, 0.98, 1.0] : [0.96, 0.62, 0.04, 0.95];
        const r = isSel ? 0.022 : 0.013;
        this._drawMesh(this._sphere, mat4FromPosQuatScale(b.pos, [1, 0, 0, 0], [r, r, r]), col);
      }
    }

    // 6. Center of Mass Layer (sphere + full recorded COM trajectory trail)
    if (this.layers.centerOfMass && frame.com_pos_m) {
      const com = frame.com_pos_m;
      this._drawMesh(this._sphere, mat4FromPosQuatScale(com, [1, 0, 0, 0], [0.028, 0.028, 0.028]), [0.22, 0.74, 0.97, 1.0]);
      // Crosshair axes at COM
      const ch = 0.065;
      this._drawLines([
        com[0] - ch, com[1], com[2], com[0] + ch, com[1], com[2],
        com[0], com[1] - ch, com[2], com[0], com[1] + ch, com[2],
        com[0], com[1], com[2] - ch, com[0], com[1], com[2] + ch,
      ], [0.22, 0.74, 0.97, 0.95]);

      if (this.frames.length > 1) {
        const trail = [];
        for (let i = 0; i < this.frames.length; i++) {
          if (this.frames[i].com_pos_m) trail.push(...this.frames[i].com_pos_m);
        }
        this._drawLines(trail, [0.22, 0.74, 0.97, 0.65], gl.LINE_STRIP);
      }
    }

    // 7. Harness Geometry & Attachment Points Layers
    if ((this.layers.harnessGeometry || this.layers.harnessAttachments) && frame.harness_straps) {
      const torso = bodies.torso;
      if (this.layers.harnessGeometry && torso && this.harnessConfig?.enabled) {
        const comps = this.harnessConfig.components || {};
        if (comps.chest_plate) {
          const off = quatRotateVec(torso.quat, [0.11 * sx, 0, -0.02 * sz]);
          const p = [torso.pos[0] + off[0], torso.pos[1] + off[1], torso.pos[2] + off[2]];
          this._drawMesh(this._box, mat4FromPosQuatScale(p, torso.quat, [0.06 * sx, 0.16 * sy, 0.15 * sz]), [0.07, 0.56, 0.44, 0.85]);
        }
        if (comps.belly_plate) {
          const off = quatRotateVec(torso.quat, [0.0, 0, -0.10 * sz]);
          const p = [torso.pos[0] + off[0], torso.pos[1] + off[1], torso.pos[2] + off[2]];
          this._drawMesh(this._box, mat4FromPosQuatScale(p, torso.quat, [0.24 * sx, 0.13 * sy, 0.03 * sz]), [0.07, 0.56, 0.44, 0.85]);
        }
        if (comps.back_plate) {
          const off = quatRotateVec(torso.quat, [-0.01 * sx, 0, 0.105 * sz]);
          const p = [torso.pos[0] + off[0], torso.pos[1] + off[1], torso.pos[2] + off[2]];
          this._drawMesh(this._box, mat4FromPosQuatScale(p, torso.quat, [0.22 * sx, 0.14 * sy, 0.03 * sz]), [0.08, 0.66, 0.52, 0.88]);
        }
      }

      for (const s of frame.harness_straps) {
        const loadRatio = Math.min(1, (s.tension_n || 0) / 3500);
        const strapColor = loadRatio > 0.05
          ? [0.1 + 0.88 * loadRatio, 0.82 - 0.55 * loadRatio, 0.45 - 0.35 * loadRatio, 1.0]
          : [0.48, 0.58, 0.68, 0.9];

        if (this.layers.harnessGeometry) {
          this._drawLines([...s.dog_pt, ...s.anchor_pt], strapColor);
          // Slightly offset parallel line to emphasize webbing thickness
          const d2 = [s.dog_pt[0], s.dog_pt[1], s.dog_pt[2] + 0.008];
          const a2 = [s.anchor_pt[0], s.anchor_pt[1], s.anchor_pt[2] + 0.008];
          this._drawLines([...d2, ...a2], strapColor);
        }
        if (this.layers.harnessAttachments) {
          this._drawMesh(this._sphere, mat4FromPosQuatScale(s.dog_pt, [1, 0, 0, 0], [0.02, 0.02, 0.02]), [0.06, 0.82, 0.56, 1.0]);
          this._drawMesh(this._box, mat4FromPosQuatScale(s.anchor_pt, [1, 0, 0, 0], [0.04, 0.04, 0.04]), [0.96, 0.62, 0.04, 1.0]);
        }
      }
    }

    // 8. Contact Locations Layer
    if (this.layers.contacts && frame.contacts?.length) {
      for (const c of frame.contacts) {
        const r = Math.min(0.05, 0.018 + (c.total_force_n / 12000) * 0.032);
        this._drawMesh(this._sphere, mat4FromPosQuatScale(c.pos, [1, 0, 0, 0], [r, r, r]), [0.95, 0.25, 0.25, 0.92]);
      }
    }

    // 9. Force & Acceleration Vectors Layers
    if (this.layers.forceVectors && frame.com_pos_m) {
      if (frame.net_force_n) {
        this._drawArrow(frame.com_pos_m, frame.net_force_n, 0.00012, [0.22, 0.74, 0.97, 1.0]);
      }
      if (frame.harness_force_vec_n && frame.harness_force_n > 10) {
        this._drawArrow(frame.com_pos_m, frame.harness_force_vec_n, 0.00014, [0.06, 0.85, 0.54, 1.0]);
      }
    }
    if (this.layers.accelerationVectors && frame.com_pos_m && frame.com_acc_m_s2) {
      this._drawArrow(frame.com_pos_m, frame.com_acc_m_s2, 0.0022, [0.96, 0.62, 0.04, 1.0]);
    }

    // 10. Dog Soft-Tissue Envelope Layer (drawn last with transparency so skeleton shines through if both active)
    if (this.layers.dogModel) {
      const alphaScale = this.layers.skeleton ? 0.36 : 0.90;
      gl.depthMask(alphaScale > 0.85);
      for (const [bname, spec] of Object.entries(BODY_ENVELOPE_SPECS)) {
        const b = bodies[bname];
        if (!b) continue;
        const isSel = bname === this.selectedSegment;
        const sc = [spec.scale[0] * sx, spec.scale[1] * sy, spec.scale[2] * sz];
        const col = isSel
          ? [0.22, 0.74, 0.97, 0.85]
          : [spec.color[0], spec.color[1], spec.color[2], spec.color[3] * alphaScale];
        this._drawMesh(this._sphere, mat4FromPosQuatScale(b.pos, b.quat, sc), col);
      }
      gl.depthMask(true);
    }
  }

  _renderVehicleInterior(vspec) {
    const gl = this.gl;
    const b = vspec.cabin_bounds_m;
    const [sx0, sx1] = vspec.seat_surface_x;
    const width = b.y_max - b.y_min;
    const seatCx = 0.5 * (sx0 + sx1);
    const seatLen = sx1 - sx0;

    // Seat cushion
    if (b.z_seat > 0.05) {
      this._drawMesh(
        this._box,
        mat4FromPosQuatScale([seatCx, 0, b.z_seat - 0.045], [1, 0, 0, 0], [seatLen, width, 0.09]),
        [0.14, 0.19, 0.26, 0.94]
      );
      // Seat base pedestal
      this._drawMesh(
        this._box,
        mat4FromPosQuatScale([seatCx, 0, (b.z_seat - 0.09) * 0.5], [1, 0, 0, 0], [seatLen * 0.92, width * 0.96, b.z_seat - 0.09]),
        [0.09, 0.13, 0.18, 0.92]
      );
    } else {
      // Flat cargo floor pad
      this._drawMesh(
        this._box,
        mat4FromPosQuatScale([seatCx, 0, 0.01], [1, 0, 0, 0], [seatLen, width, 0.02]),
        [0.13, 0.17, 0.23, 0.94]
      );
    }

    // Rear seatback
    this._drawMesh(
      this._box,
      mat4FromPosQuatScale([vspec.seatback_x - 0.045, 0, b.z_seat + 0.34], [1, 0, 0, 0], [0.09, width, 0.70]),
      [0.16, 0.21, 0.29, 0.92]
    );

    // Front barrier / dashboard (translucent so camera from front can see through)
    gl.depthMask(false);
    this._drawMesh(
      this._box,
      mat4FromPosQuatScale([vspec.front_barrier_x + 0.03, 0, b.z_seat + 0.26], [1, 0, 0, 0], [0.06, width, 0.78]),
      [0.24, 0.32, 0.42, 0.34]
    );
    gl.depthMask(true);

    // Cabin bounding wireframe
    const x0 = b.x_min, x1 = b.x_max, y0 = b.y_min, y1 = b.y_max, z0 = b.z_floor, z1 = b.z_roof;
    const wire = [
      x0,y0,z0, x1,y0,z0,  x1,y0,z0, x1,y1,z0,  x1,y1,z0, x0,y1,z0,  x0,y1,z0, x0,y0,z0,
      x0,y0,z1, x1,y0,z1,  x1,y0,z1, x1,y1,z1,  x1,y1,z1, x0,y1,z1,  x0,y1,z1, x0,y0,z1,
      x0,y0,z0, x0,y0,z1,  x1,y0,z0, x1,y0,z1,  x1,y1,z0, x1,y1,z1,  x0,y1,z0, x0,y1,z1,
    ];
    this._drawLines(wire, [0.22, 0.31, 0.43, 0.55]);
  }
}
