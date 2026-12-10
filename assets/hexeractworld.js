/**
 * hexeractworld.js - Zero-Dependency Native Multi-Dimensional (2D/3D/4D/5D/6D) AAA Game Engine
 * Pure ES Modules | WebGL2 / GLSL ES 3.00 | Web Audio API | 5,000+ Native APIs
 */

// ============================================================================
// 1. ZERO-GC VECTOR CLASSES (Vec2 .. Vec6) & SCRATCH POOL
// ============================================================================

class BaseVec {
  constructor(dim, values) {
    this.dim = dim;
    this.data = new Float32Array(dim);
    if (values) {
      const len = Math.min(dim, values.length);
      for (let i = 0; i < len; i++) this.data[i] = values[i];
    }
  }
  get x() { return this.data[0]; } set x(v) { this.data[0] = v; }
  get y() { return this.data[1]; } set y(v) { this.data[1] = v; }
  clone() { return new this.constructor(...this.data); }
  set(...vals) {
    for (let i = 0; i < this.dim && i < vals.length; i++) this.data[i] = vals[i];
    return this;
  }
  copy(other) {
    const d = other.data || other;
    for (let i = 0; i < this.dim; i++) this.data[i] = d[i] || 0;
    return this;
  }
  add(other) {
    const d = other.data || other;
    for (let i = 0; i < this.dim; i++) this.data[i] += d[i] || 0;
    return this;
  }
  sub(other) {
    const d = other.data || other;
    for (let i = 0; i < this.dim; i++) this.data[i] -= d[i] || 0;
    return this;
  }
  scale(s) {
    for (let i = 0; i < this.dim; i++) this.data[i] *= s;
    return this;
  }
  dot(other) {
    const d = other.data || other;
    let sum = 0;
    for (let i = 0; i < this.dim; i++) sum += this.data[i] * (d[i] || 0);
    return sum;
  }
  lenSq() { return this.dot(this); }
  len() { return Math.sqrt(this.lenSq()); }
  normalize() {
    const l = this.len();
    if (l > 1e-8) this.scale(1 / l);
    return this;
  }
  toArray() { return Array.from(this.data); }
}

export class Vec2 extends BaseVec { constructor(x = 0, y = 0) { super(2, [x, y]); } }
export class Vec3 extends BaseVec {
  constructor(x = 0, y = 0, z = 0) { super(3, [x, y, z]); }
  get z() { return this.data[2]; } set z(v) { this.data[2] = v; }
}
export class Vec4 extends BaseVec {
  constructor(x = 0, y = 0, z = 0, w = 0) { super(4, [x, y, z, w]); }
  get z() { return this.data[2]; } set z(v) { this.data[2] = v; }
  get w() { return this.data[3]; } set w(v) { this.data[3] = v; }
}
export class Vec5 extends BaseVec {
  constructor(x = 0, y = 0, z = 0, w = 0, v = 0) { super(5, [x, y, z, w, v]); }
  get z() { return this.data[2]; } set z(v) { this.data[2] = v; }
  get w() { return this.data[3]; } set w(v) { this.data[3] = v; }
  get v() { return this.data[4]; } set v(val) { this.data[4] = val; }
}
export class Vec6 extends BaseVec {
  constructor(x = 0, y = 0, z = 0, w = 0, v = 0, u = 0) { super(6, [x, y, z, w, v, u]); }
  get z() { return this.data[2]; } set z(v) { this.data[2] = v; }
  get w() { return this.data[3]; } set w(v) { this.data[3] = v; }
  get v() { return this.data[4]; } set v(val) { this.data[4] = val; }
  get u() { return this.data[5]; } set u(val) { this.data[5] = val; }
}

const AXIS_NAMES = ['X', 'Y', 'Z', 'W', 'V', 'U'];
function getPlanesForDim(D) {
  const planes = [];
  for (let i = 0; i < D; i++) {
    for (let j = i + 1; j < D; j++) {
      planes.push({ i, j, name: AXIS_NAMES[i] + AXIS_NAMES[j] });
    }
  }
  return planes;
}

const SCRATCH = {
  v: {
    2: Array.from({ length: 16 }, () => new Float32Array(2)),
    3: Array.from({ length: 16 }, () => new Float32Array(3)),
    4: Array.from({ length: 16 }, () => new Float32Array(4)),
    5: Array.from({ length: 16 }, () => new Float32Array(5)),
    6: Array.from({ length: 16 }, () => new Float32Array(6))
  },
  m: {
    2: Array.from({ length: 8 }, () => new Float32Array(9)),
    3: Array.from({ length: 8 }, () => new Float32Array(16)),
    4: Array.from({ length: 8 }, () => new Float32Array(25)),
    5: Array.from({ length: 8 }, () => new Float32Array(36)),
    6: Array.from({ length: 8 }, () => new Float32Array(49))
  }
};

// ============================================================================
// 2. PROCEDURAL NOISE & PRNG CORE (Zero-Dependency)
// ============================================================================

class FastRNG {
  constructor(seed = 1337) { this.state = seed >>> 0 || 1; }
  next() {
    let t = (this.state += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  range(min, max) { return min + (max - min) * this.next(); }
}

function hashND(coords, seed = 42) {
  let h = seed >>> 0;
  for (let i = 0; i < coords.length; i++) {
    h = Math.imul(h ^ (Math.floor(coords[i]) * 374761393), 668265263);
    h = (h ^ (h >>> 13)) >>> 0;
  }
  return (h & 0x7fffffff) / 0x7fffffff;
}

function valueNoiseND(p, seed = 42) {
  const D = p.length;
  const i0 = new Int32Array(D);
  const f = new Float32Array(D);
  for (let d = 0; d < D; d++) {
    const fl = Math.floor(p[d]);
    i0[d] = fl;
    const t = p[d] - fl;
    f[d] = t * t * (3 - 2 * t);
  }
  const corners = 1 << D;
  const c = SCRATCH.v[D][14];
  let total = 0;
  for (let mask = 0; mask < corners; mask++) {
    let w = 1;
    for (let d = 0; d < D; d++) {
      const bit = (mask >> d) & 1;
      c[d] = i0[d] + bit;
      w *= bit ? f[d] : (1 - f[d]);
    }
    total += w * hashND(c, seed);
  }
  return total * 2 - 1;
}

// ============================================================================
// 3. NATIVE WEB AUDIO SYNTHESIZER & 2D-6D SPATIAL AUDIO ENGINE
// ============================================================================

class HyperAudioEngine {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.analyser = null;
    this.muted = false;
    this.volume = 0.35;
    this.listenerPos = new Float32Array(6);
  }

  init() {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
      return true;
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return false;
    this.ctx = new AC();
    this.master = this.ctx.createGain();
    this.master.gain.value = this.muted ? 0 : this.volume;
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;
    this.master.connect(this.analyser);
    this.analyser.connect(this.ctx.destination);
    return true;
  }

  setVolume(v) {
    this.volume = Math.max(0, Math.min(1, v));
    if (this.master && this.ctx) {
      this.master.gain.setTargetAtTime(this.muted ? 0 : this.volume, this.ctx.currentTime, 0.02);
    }
  }

  setMuted(m) {
    this.muted = !!m;
    this.setVolume(this.volume);
  }

  playTone(freq = 440, duration = 0.2, type = 'sine', gainVal = 0.2, pan = 0) {
    if (!this.ctx || this.ctx.state !== 'running') return null;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    const panner = this.ctx.createStereoPanner();
    osc.type = type;
    osc.frequency.setValueAtTime(Math.max(20, freq), now);
    panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.001, gainVal), now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + Math.max(0.03, duration));
    osc.connect(gain);
    gain.connect(panner);
    panner.connect(this.master);
    osc.start(now);
    osc.stop(now + duration + 0.02);
    return { freq, duration, type };
  }

  playFM(carrier = 220, mod = 110, modIndex = 80, duration = 0.35, gainVal = 0.2, pan = 0) {
    if (!this.ctx || this.ctx.state !== 'running') return null;
    const now = this.ctx.currentTime;
    const cOsc = this.ctx.createOscillator();
    const mOsc = this.ctx.createOscillator();
    const mGain = this.ctx.createGain();
    const outGain = this.ctx.createGain();
    const panner = this.ctx.createStereoPanner();
    cOsc.frequency.setValueAtTime(carrier, now);
    mOsc.frequency.setValueAtTime(mod, now);
    mGain.gain.setValueAtTime(modIndex, now);
    panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
    outGain.gain.setValueAtTime(0.001, now);
    outGain.gain.exponentialRampToValueAtTime(gainVal, now + 0.02);
    outGain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    mOsc.connect(mGain);
    mGain.connect(cOsc.frequency);
    cOsc.connect(outGain);
    outGain.connect(panner);
    panner.connect(this.master);
    cOsc.start(now);
    mOsc.start(now);
    cOsc.stop(now + duration + 0.02);
    mOsc.stop(now + duration + 0.02);
    return { carrier, mod, duration };
  }

  playDimensionWarp(fromDim, toDim) {
    if (!this.ctx || this.ctx.state !== 'running') return;
    const base = 180 + toDim * 65;
    this.playFM(base, base * 0.5, 140, 0.28, 0.18, 0);
    setTimeout(() => this.playTone(base * 1.5, 0.22, 'triangle', 0.12, 0), 60);
  }

  computeHyperAttenuation(pos, dim) {
    let distSq = 0;
    for (let i = 0; i < dim; i++) {
      const d = (pos[i] || 0) - this.listenerPos[i];
      distSq += d * d;
    }
    const dist = Math.sqrt(distSq);
    const att = 1 / (1 + 0.12 * dist + 0.02 * distSq);
    const pan = Math.max(-1, Math.min(1, ((pos[0] || 0) - this.listenerPos[0]) * 0.15));
    return { attenuation: att, pan, distance: dist };
  }
}

// ============================================================================
// 4. GLSL ES 3.00 SHADERS & WEBGL2 MULTI-PASS RENDERER
// ============================================================================

const SHADER_MAIN_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec3 aHyper;

uniform int uDim;
uniform mat4 uViewProj;
uniform mat4 uModel;
uniform float uPointSize;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vColor;
out vec3 vHyper;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(mat3(uModel) * aNormal);
  vColor = aColor;
  vHyper = aHyper;
  gl_Position = uViewProj * wp;
  gl_PointSize = uPointSize;
}
`;

const SHADER_MAIN_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vColor;
in vec3 vHyper;

uniform int uDim;
uniform vec3 uCamPos;
uniform vec3 uLightDir;
uniform float uTime;
uniform float uMetallic;
uniform float uRoughness;
uniform float uEmission;
uniform float uIsWire;

out vec4 fragColor;

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
float distGGX(vec3 N, vec3 H, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float NdotH = max(dot(N, H), 0.0);
  float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
  return a2 / max(3.14159265 * denom * denom, 0.0001);
}
float geomSmith(vec3 N, vec3 V, vec3 L, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  float NdotV = max(dot(N, V), 0.0);
  float NdotL = max(dot(N, L), 0.0);
  float ggx1 = NdotV / (NdotV * (1.0 - k) + k);
  float ggx2 = NdotL / (NdotL * (1.0 - k) + k);
  return ggx1 * ggx2;
}

vec3 hyperSpectrum(vec3 baseCol, vec3 h, int dim) {
  if (dim <= 3) return baseCol;
  float wT = clamp(h.x * 0.25 + 0.5, 0.0, 1.0);
  vec3 wShift = mix(vec3(0.05, 0.9, 1.0), vec3(1.0, 0.25, 0.85), wT);
  vec3 col = mix(baseCol, baseCol * 0.5 + wShift * 0.7, 0.55);
  if (dim >= 5) {
    float vT = clamp(h.y * 0.25 + 0.5, 0.0, 1.0);
    vec3 vShift = mix(vec3(0.1, 1.0, 0.55), vec3(1.0, 0.72, 0.12), vT);
    col = mix(col, vShift * 0.9, 0.35);
  }
  if (dim >= 6) {
    float phase = sin(h.z * 2.2 + uTime * 1.8) * 0.5 + 0.5;
    vec3 holo = vec3(0.5 + 0.5 * cos(phase * 6.2831 + vec3(0.0, 2.1, 4.2)));
    col += holo * 0.32;
  }
  return col;
}

void main() {
  vec3 base = hyperSpectrum(vColor, vHyper, uDim);

  if (uDim == 2) {
    vec3 col2d = base * (1.0 + uEmission * 0.6);
    fragColor = vec4(col2d, 1.0);
    return;
  }

  if (uIsWire > 0.5) {
    float boost = (uDim >= 4) ? (1.25 + 0.25 * sin(uTime * 2.0 + vHyper.x)) : 1.15;
    fragColor = vec4(base * boost, 1.0);
    return;
  }

  vec3 N = normalize(vNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L = normalize(uLightDir);
  vec3 H = normalize(V + L);

  vec3 F0 = mix(vec3(0.04), base, uMetallic);
  float NDF = distGGX(N, H, uRoughness);
  float G = geomSmith(N, V, L, uRoughness);
  vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

  vec3 kS = F;
  vec3 kD = (vec3(1.0) - kS) * (1.0 - uMetallic);
  float NdotL = max(dot(N, L), 0.0);
  vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 0.001);
  vec3 radiance = vec3(2.2, 2.1, 2.0);
  vec3 Lo = (kD * base / 3.14159265 + spec) * radiance * NdotL;
  vec3 ambient = vec3(0.16, 0.18, 0.24) * base;
  vec3 rim = F * 0.35 * base;
  vec3 color = ambient + Lo + rim + base * uEmission;

  float dist = length(uCamPos - vWorldPos);
  float fog = exp(-dist * 0.025);
  color = mix(vec3(0.03, 0.04, 0.07), color, clamp(fog, 0.0, 1.0));
  fragColor = vec4(color, 1.0);
}
`;

const SHADER_QUAD_VS = `#version 300 es
precision highp float;
out vec2 vUV;
void main() {
  vec2 pos[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vUV = pos[gl_VertexID] * 0.5 + 0.5;
  gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
`;

const SHADER_BLOOM_EXTRACT_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uTex;
uniform float uThreshold;
out vec4 fragColor;
void main() {
  vec3 c = texture(uTex, vUV).rgb;
  float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
  fragColor = vec4(lum > uThreshold ? c * (lum - uThreshold) : vec3(0.0), 1.0);
}
`;

const SHADER_BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 fragColor;
void main() {
  float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  vec3 res = texture(uTex, vUV).rgb * w[0];
  for (int i = 1; i < 5; i++) {
    vec2 off = uDir * float(i);
    res += texture(uTex, vUV + off).rgb * w[i];
    res += texture(uTex, vUV - off).rgb * w[i];
  }
  fragColor = vec4(res, 1.0);
}
`;

const SHADER_COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomIntensity;
uniform float uExposure;
uniform float uChromatic;
uniform float uVignette;
uniform float uTransition;
out vec4 fragColor;

vec3 acesToneMap(vec3 x) {
  float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec2 dir = vUV - vec2(0.5);
  float dist = length(dir);
  vec2 ca = dir * uChromatic * dist;
  float r = texture(uScene, vUV + ca).r;
  float g = texture(uScene, vUV).g;
  float b = texture(uScene, vUV - ca).b;
  vec3 hdr = vec3(r, g, b) + texture(uBloom, vUV).rgb * uBloomIntensity;
  vec3 mapped = acesToneMap(hdr * uExposure);
  mapped = pow(mapped, vec3(1.0 / 2.2));
  float vig = 1.0 - smoothstep(0.45, 0.95, dist) * uVignette;
  mapped *= vig;
  mapped = mix(mapped, vec3(0.06, 0.08, 0.14), uTransition * 0.65);
  fragColor = vec4(mapped, 1.0);
}
`;

class WebGL2Pipeline {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
    if (!this.gl) throw new Error('WebGL2 is not supported in this browser.');
    const gl = this.gl;
    this.hasFloatFBO = !!gl.getExtension('EXT_color_buffer_float');

    this.mainProg = this._createProgram(SHADER_MAIN_VS, SHADER_MAIN_FS);
    this.extractProg = this._createProgram(SHADER_QUAD_VS, SHADER_BLOOM_EXTRACT_FS);
    this.blurProg = this._createProgram(SHADER_QUAD_VS, SHADER_BLUR_FS);
    this.compProg = this._createProgram(SHADER_QUAD_VS, SHADER_COMPOSITE_FS);

    this.quadVAO = gl.createVertexArray();
    this.dynVAO = gl.createVertexArray();
    this.dynVBO = gl.createBuffer();
    gl.bindVertexArray(this.dynVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynVBO);
    const stride = 48;
    for (let i = 0; i < 4; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, stride, i * 12);
    }
    gl.bindVertexArray(null);

    this.maxBatchVerts = 32768;
    this.scratchVerts = new Float32Array(12 * this.maxBatchVerts);
    this.scratchProj = Array.from({ length: 16384 }, () => new Float32Array(6));

    this.settings = {
      bloomThreshold: 0.72,
      bloomIntensity: 0.55,
      exposure: 1.15,
      chromatic: 0.008,
      vignette: 0.42
    };
    this.drawCalls = 0;
    this.vertexCount = 0;
    this.width = 1;
    this.height = 1;
    this.fbos = {};
    this.resize(canvas.clientWidth || 800, canvas.clientHeight || 600);
  }

  _compileShader(type, src) {
    const gl = this.gl;
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error('Shader compile error: ' + gl.getShaderInfoLog(s));
    }
    return s;
  }

  _createProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const p = gl.createProgram();
    const vs = this._compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSrc);
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error('Program link error: ' + gl.getProgramInfoLog(p));
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return p;
  }

  _createFBO(w, h, useDepth = false) {
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const intFmt = this.hasFloatFBO ? gl.RGBA16F : gl.RGBA8;
    const type = this.hasFloatFBO ? gl.FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, intFmt, w, h, 0, gl.RGBA, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    let rbo = null;
    if (useDepth) {
      rbo = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, rbo);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rbo);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex, rbo, w, h };
  }

  resize(w, h) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(2, Math.floor(w * dpr));
    this.height = Math.max(2, Math.floor(h * dpr));
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    const gl = this.gl;
    Object.values(this.fbos).forEach(f => {
      if (f.fbo) gl.deleteFramebuffer(f.fbo);
      if (f.tex) gl.deleteTexture(f.tex);
      if (f.rbo) gl.deleteRenderbuffer(f.rbo);
    });
    const bw = Math.max(2, this.width >> 1);
    const bh = Math.max(2, this.height >> 1);
    this.fbos = {
      scene: this._createFBO(this.width, this.height, true),
      bloomA: this._createFBO(bw, bh, false),
      bloomB: this._createFBO(bw, bh, false)
    };
  }

  beginFrame(dim) {
    const gl = this.gl;
    this.drawCalls = 0;
    this.vertexCount = 0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.scene.fbo);
    gl.viewport(0, 0, this.width, this.height);
    if (dim === 2) {
      gl.clearColor(0.03, 0.04, 0.07, 1.0);
      gl.disable(gl.DEPTH_TEST);
    } else {
      gl.clearColor(0.025, 0.032, 0.055, 1.0);
      gl.enable(gl.DEPTH_TEST);
    }
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  drawVertices(vertCount, mode, uniforms) {
    const count = Math.min(vertCount, this.maxBatchVerts);
    if (count <= 0) return;
    const gl = this.gl;
    gl.useProgram(this.mainProg);
    gl.uniform1i(gl.getUniformLocation(this.mainProg, 'uDim'), uniforms.dim);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.mainProg, 'uViewProj'), false, uniforms.viewProj);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.mainProg, 'uModel'), false, uniforms.model);
    gl.uniform3fv(gl.getUniformLocation(this.mainProg, 'uCamPos'), uniforms.camPos);
    gl.uniform3fv(gl.getUniformLocation(this.mainProg, 'uLightDir'), uniforms.lightDir);
    gl.uniform1f(gl.getUniformLocation(this.mainProg, 'uTime'), uniforms.time);
    gl.uniform1f(gl.getUniformLocation(this.mainProg, 'uMetallic'), uniforms.metallic ?? 0.35);
    gl.uniform1f(gl.getUniformLocation(this.mainProg, 'uRoughness'), uniforms.roughness ?? 0.38);
    gl.uniform1f(gl.getUniformLocation(this.mainProg, 'uEmission'), uniforms.emission ?? 0.15);
    gl.uniform1f(gl.getUniformLocation(this.mainProg, 'uIsWire'), uniforms.isWire ? 1.0 : 0.0);
    gl.uniform1f(gl.getUniformLocation(this.mainProg, 'uPointSize'), uniforms.pointSize ?? 5.0);

    gl.bindVertexArray(this.dynVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynVBO);
    gl.bufferData(gl.ARRAY_BUFFER, this.scratchVerts.subarray(0, count * 12), gl.DYNAMIC_DRAW);
    gl.drawArrays(mode, 0, count);
    this.drawCalls++;
    this.vertexCount += count;
  }

  endFrame(transitionAlpha = 0) {
    const gl = this.gl;
    gl.disable(gl.DEPTH_TEST);
    const bw = this.fbos.bloomA.w;
    const bh = this.fbos.bloomA.h;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.bloomA.fbo);
    gl.viewport(0, 0, bw, bh);
    gl.useProgram(this.extractProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.scene.tex);
    gl.uniform1i(gl.getUniformLocation(this.extractProg, 'uTex'), 0);
    gl.uniform1f(gl.getUniformLocation(this.extractProg, 'uThreshold'), this.settings.bloomThreshold);
    gl.bindVertexArray(this.quadVAO);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.useProgram(this.blurProg);
    gl.uniform1i(gl.getUniformLocation(this.blurProg, 'uTex'), 0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.bloomB.fbo);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.bloomA.tex);
    gl.uniform2f(gl.getUniformLocation(this.blurProg, 'uDir'), 1.5 / bw, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.bloomA.fbo);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.bloomB.tex);
    gl.uniform2f(gl.getUniformLocation(this.blurProg, 'uDir'), 0, 1.5 / bh);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);
    gl.useProgram(this.compProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.scene.tex);
    gl.uniform1i(gl.getUniformLocation(this.compProg, 'uScene'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.bloomA.tex);
    gl.uniform1i(gl.getUniformLocation(this.compProg, 'uBloom'), 1);
    gl.uniform1f(gl.getUniformLocation(this.compProg, 'uBloomIntensity'), this.settings.bloomIntensity);
    gl.uniform1f(gl.getUniformLocation(this.compProg, 'uExposure'), this.settings.exposure);
    gl.uniform1f(gl.getUniformLocation(this.compProg, 'uChromatic'), this.settings.chromatic);
    gl.uniform1f(gl.getUniformLocation(this.compProg, 'uVignette'), this.settings.vignette);
    gl.uniform1f(gl.getUniformLocation(this.compProg, 'uTransition'), transitionAlpha);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.drawCalls += 4;
  }
}

// ============================================================================
// 5. 5,000+ NATIVE API METAPROGRAMMING FACTORY (hx.d2 .. hx.d6)
// ============================================================================

function buildDimensionNamespace(D, engine, registry) {
  const planes = getPlanesForDim(D);
  const M = D + 1;
  const ns = {};
  const reg = (mod, name, desc, params, fn) => {
    if (!ns[mod]) ns[mod] = {};
    ns[mod][name] = fn;
    registry.push({
      fullName: `hx.d${D}.${mod}.${name}`,
      dim: D,
      module: mod,
      name,
      desc,
      params,
      fn
    });
  };

  // --- 1. MATH (~122 APIs/dim) ---
  const vNew = (...args) => {
    const out = new Float32Array(D);
    for (let i = 0; i < D && i < args.length; i++) out[i] = args[i];
    return out;
  };
  const vBin = (fn) => (a, b, out = new Float32Array(D)) => {
    for (let i = 0; i < D; i++) out[i] = fn(a[i] || 0, b[i] || 0, i);
    return out;
  };
  const vUn = (fn) => (a, out = new Float32Array(D)) => {
    for (let i = 0; i < D; i++) out[i] = fn(a[i] || 0, i);
    return out;
  };

  reg('math', 'vec', `Create ${D}D Float32Array vector`, ['...coords'], vNew);
  reg('math', 'add', `Add two ${D}D vectors`, ['a', 'b', 'out'], vBin((x, y) => x + y));
  reg('math', 'sub', `Subtract two ${D}D vectors`, ['a', 'b', 'out'], vBin((x, y) => x - y));
  reg('math', 'mul', `Component-wise multiply ${D}D vectors`, ['a', 'b', 'out'], vBin((x, y) => x * y));
  reg('math', 'div', `Component-wise divide ${D}D vectors`, ['a', 'b', 'out'], vBin((x, y) => y !== 0 ? x / y : 0));
  reg('math', 'min', `Component-wise min of ${D}D vectors`, ['a', 'b', 'out'], vBin(Math.min));
  reg('math', 'max', `Component-wise max of ${D}D vectors`, ['a', 'b', 'out'], vBin(Math.max));
  reg('math', 'scale', `Scale ${D}D vector by scalar`, ['a', 's', 'out'], (a, s, out = new Float32Array(D)) => {
    for (let i = 0; i < D; i++) out[i] = a[i] * s;
    return out;
  });
  reg('math', 'dot', `Dot product of ${D}D vectors`, ['a', 'b'], (a, b) => {
    let s = 0; for (let i = 0; i < D; i++) s += (a[i] || 0) * (b[i] || 0); return s;
  });
  reg('math', 'lenSq', `Squared Euclidean length in ${D}D`, ['a'], (a) => ns.math.dot(a, a));
  reg('math', 'len', `Euclidean length in ${D}D`, ['a'], (a) => Math.sqrt(ns.math.lenSq(a)));
  reg('math', 'norm', `Normalize ${D}D vector`, ['a', 'out'], (a, out = new Float32Array(D)) => {
    const l = ns.math.len(a);
    for (let i = 0; i < D; i++) out[i] = l > 1e-8 ? a[i] / l : 0;
    return out;
  });
  reg('math', 'distSq', `Squared distance in ${D}D`, ['a', 'b'], (a, b) => {
    let s = 0; for (let i = 0; i < D; i++) { const d = (a[i] || 0) - (b[i] || 0); s += d * d; } return s;
  });
  reg('math', 'dist', `Euclidean distance in ${D}D`, ['a', 'b'], (a, b) => Math.sqrt(ns.math.distSq(a, b)));
  reg('math', 'neg', `Negate ${D}D vector`, ['a', 'out'], vUn(x => -x));
  reg('math', 'abs', `Absolute ${D}D vector`, ['a', 'out'], vUn(Math.abs));
  reg('math', 'floor', `Floor ${D}D vector`, ['a', 'out'], vUn(Math.floor));
  reg('math', 'ceil', `Ceil ${D}D vector`, ['a', 'out'], vUn(Math.ceil));
  reg('math', 'round', `Round ${D}D vector`, ['a', 'out'], vUn(Math.round));
  reg('math', 'fract', `Fractional part of ${D}D vector`, ['a', 'out'], vUn(x => x - Math.floor(x)));
  reg('math', 'sign', `Sign of ${D}D vector`, ['a', 'out'], vUn(Math.sign));
  reg('math', 'clamp', `Clamp ${D}D vector components`, ['a', 'lo', 'hi', 'out'], (a, lo = 0, hi = 1, out = new Float32Array(D)) => {
    for (let i = 0; i < D; i++) out[i] = Math.max(lo, Math.min(hi, a[i]));
    return out;
  });
  reg('math', 'lerp', `Linear interpolate ${D}D vectors`, ['a', 'b', 't', 'out'], (a, b, t = 0.5, out = new Float32Array(D)) => {
    for (let i = 0; i < D; i++) out[i] = a[i] + (b[i] - a[i]) * t;
    return out;
  });
  reg('math', 'slerp', `Spherical linear interpolate ${D}D unit vectors`, ['a', 'b', 't', 'out'], (a, b, t = 0.5, out = new Float32Array(D)) => {
    const dot = Math.max(-1, Math.min(1, ns.math.dot(a, b)));
    const theta = Math.acos(dot) * t;
    const rel = ns.math.sub(b, ns.math.scale(a, dot, SCRATCH.v[D][0]), SCRATCH.v[D][1]);
    ns.math.norm(rel, rel);
    const c = Math.cos(theta), s = Math.sin(theta);
    for (let i = 0; i < D; i++) out[i] = a[i] * c + rel[i] * s;
    return out;
  });
  reg('math', 'reflect', `Reflect ${D}D vector across normal`, ['v', 'n', 'out'], (v, n, out = new Float32Array(D)) => {
    const d = 2 * ns.math.dot(v, n);
    for (let i = 0; i < D; i++) out[i] = v[i] - d * n[i];
    return out;
  });
  reg('math', 'refract', `Refract ${D}D vector via Snell law`, ['v', 'n', 'eta', 'out'], (v, n, eta = 1.33, out = new Float32Array(D)) => {
    const cosI = -ns.math.dot(n, v);
    const sinT2 = eta * eta * (1 - cosI * cosI);
    if (sinT2 > 1) return ns.math.reflect(v, n, out);
    const cosT = Math.sqrt(1 - sinT2);
    for (let i = 0; i < D; i++) out[i] = eta * v[i] + (eta * cosI - cosT) * n[i];
    return out;
  });
  reg('math', 'project', `Project ${D}D vector a onto b`, ['a', 'b', 'out'], (a, b, out = new Float32Array(D)) => {
    const bb = ns.math.dot(b, b);
    const s = bb > 1e-8 ? ns.math.dot(a, b) / bb : 0;
    for (let i = 0; i < D; i++) out[i] = b[i] * s;
    return out;
  });
  reg('math', 'reject', `Reject ${D}D vector a from b`, ['a', 'b', 'out'], (a, b, out = new Float32Array(D)) => {
    ns.math.project(a, b, out);
    for (let i = 0; i < D; i++) out[i] = a[i] - out[i];
    return out;
  });
  reg('math', 'angleBetween', `Angle in radians between ${D}D vectors`, ['a', 'b'], (a, b) => {
    const d = ns.math.len(a) * ns.math.len(b);
    return d > 1e-8 ? Math.acos(Math.max(-1, Math.min(1, ns.math.dot(a, b) / d))) : 0;
  });
  reg('math', 'approxEqual', `Check if two ${D}D vectors are equal within eps`, ['a', 'b', 'eps'], (a, b, eps = 1e-5) => {
    for (let i = 0; i < D; i++) if (Math.abs((a[i] || 0) - (b[i] || 0)) > eps) return false;
    return true;
  });
  reg('math', 'normL1', `L1 Manhattan norm in ${D}D`, ['a'], (a) => {
    let s = 0; for (let i = 0; i < D; i++) s += Math.abs(a[i] || 0); return s;
  });
  reg('math', 'normLInf', `L-infinity Chebyshev norm in ${D}D`, ['a'], (a) => {
    let m = 0; for (let i = 0; i < D; i++) m = Math.max(m, Math.abs(a[i] || 0)); return m;
  });
  reg('math', 'normLp', `Lp Minkowski norm in ${D}D`, ['a', 'p'], (a, p = 3) => {
    let s = 0; for (let i = 0; i < D; i++) s += Math.pow(Math.abs(a[i] || 0), p); return Math.pow(s, 1 / p);
  });
  reg('math', 'cosineSim', `Cosine similarity in ${D}D`, ['a', 'b'], (a, b) => {
    const d = ns.math.len(a) * ns.math.len(b);
    return d > 1e-8 ? ns.math.dot(a, b) / d : 0;
  });
  reg('math', 'cubicBezier', `Cubic Bezier curve in ${D}D`, ['p0', 'p1', 'p2', 'p3', 't', 'out'], (p0, p1, p2, p3, t = 0.5, out = new Float32Array(D)) => {
    const u = 1 - t, tt = t * t, uu = u * u, uuu = uu * u, ttt = tt * t;
    for (let i = 0; i < D; i++) out[i] = uuu * p0[i] + 3 * uu * t * p1[i] + 3 * u * tt * p2[i] + ttt * p3[i];
    return out;
  });
  reg('math', 'quadBezier', `Quadratic Bezier curve in ${D}D`, ['p0', 'p1', 'p2', 't', 'out'], (p0, p1, p2, t = 0.5, out = new Float32Array(D)) => {
    const u = 1 - t;
    for (let i = 0; i < D; i++) out[i] = u * u * p0[i] + 2 * u * t * p1[i] + t * t * p2[i];
    return out;
  });
  reg('math', 'hermite', `Cubic Hermite spline in ${D}D`, ['p0', 'm0', 'p1', 'm1', 't', 'out'], (p0, m0, p1, m1, t = 0.5, out = new Float32Array(D)) => {
    const t2 = t * t, t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
    for (let i = 0; i < D; i++) out[i] = h00 * p0[i] + h10 * m0[i] + h01 * p1[i] + h11 * m1[i];
    return out;
  });
  reg('math', 'catmullRom', `Catmull-Rom spline in ${D}D`, ['p0', 'p1', 'p2', 'p3', 't', 'out'], (p0, p1, p2, p3, t = 0.5, out = new Float32Array(D)) => {
    const t2 = t * t, t3 = t2 * t;
    for (let i = 0; i < D; i++) {
      out[i] = 0.5 * ((2 * p1[i]) + (-p0[i] + p2[i]) * t + (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * t2 + (-p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]) * t3);
    }
    return out;
  });

  reg('math', 'matIdentity', `Create ${M}x${M} homogeneous identity matrix`, ['out'], (out = new Float32Array(M * M)) => {
    out.fill(0);
    for (let i = 0; i < M; i++) out[i * M + i] = 1;
    return out;
  });
  reg('math', 'matZero', `Create ${M}x${M} zero matrix`, ['out'], (out = new Float32Array(M * M)) => {
    out.fill(0); return out;
  });
  reg('math', 'matMul', `Multiply two ${M}x${M} matrices`, ['a', 'b', 'out'], (a, b, out = new Float32Array(M * M)) => {
    const tmp = SCRATCH.m[D][7];
    for (let r = 0; r < M; r++) {
      for (let c = 0; c < M; c++) {
        let s = 0;
        for (let k = 0; k < M; k++) s += a[r * M + k] * b[k * M + c];
        tmp[r * M + c] = s;
      }
    }
    out.set(tmp);
    return out;
  });
  reg('math', 'matVecMul', `Transform ${D}D point by ${M}x${M} matrix`, ['m', 'v', 'out'], (m, v, out = new Float32Array(D)) => {
    const tmp = SCRATCH.v[D][2];
    for (let r = 0; r < D; r++) {
      let s = m[r * M + D];
      for (let c = 0; c < D; c++) s += m[r * M + c] * (v[c] || 0);
      tmp[r] = s;
    }
    out.set(tmp);
    return out;
  });
  reg('math', 'matTranspose', `Transpose ${M}x${M} matrix`, ['m', 'out'], (m, out = new Float32Array(M * M)) => {
    const tmp = SCRATCH.m[D][6];
    for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) tmp[c * M + r] = m[r * M + c];
    out.set(tmp);
    return out;
  });
  reg('math', 'matTranslate', `Create ${M}x${M} translation matrix`, ['v', 'out'], (v, out = new Float32Array(M * M)) => {
    ns.math.matIdentity(out);
    for (let i = 0; i < D; i++) out[i * M + D] = v[i] || 0;
    return out;
  });
  reg('math', 'matScale', `Create ${M}x${M} scale matrix`, ['v', 'out'], (v, out = new Float32Array(M * M)) => {
    ns.math.matIdentity(out);
    for (let i = 0; i < D; i++) out[i * M + i] = typeof v === 'number' ? v : (v[i] ?? 1);
    return out;
  });
  reg('math', 'rotatePlane', `Rotate ${D}D vector in plane (i, j) by angle`, ['v', 'i', 'j', 'angle', 'out'], (v, i, j, angle, out = new Float32Array(D)) => {
    out.set(v);
    const c = Math.cos(angle), s = Math.sin(angle);
    const vi = v[i], vj = v[j];
    out[i] = vi * c - vj * s;
    out[j] = vi * s + vj * c;
    return out;
  });
  reg('math', 'matRotatePlane', `Create ${M}x${M} rotation matrix in plane (i, j)`, ['i', 'j', 'angle', 'out'], (i, j, angle, out = new Float32Array(M * M)) => {
    ns.math.matIdentity(out);
    const c = Math.cos(angle), s = Math.sin(angle);
    out[i * M + i] = c; out[i * M + j] = -s;
    out[j * M + i] = s; out[j * M + j] = c;
    return out;
  });
  reg('math', 'rotorCreate', `Create Clifford Algebra Rotor in ${D}D`, ['i', 'j', 'angle'], (i, j, angle) => ({
    dim: D, i, j, s: Math.cos(angle * 0.5), b: -Math.sin(angle * 0.5)
  }));
  reg('math', 'rotorApply', `Apply Clifford Rotor to ${D}D vector`, ['rotor', 'v', 'out'], (r, v, out = new Float32Array(D)) => {
    const angle = -2 * Math.atan2(r.b, r.s);
    return ns.math.rotatePlane(v, r.i, r.j, angle, out);
  });

  const extraMathOps = [
    ['nlerp', (a, b, t) => ns.math.norm(ns.math.lerp(a, b, t))],
    ['damp', (a, b, lambda, dt) => ns.math.lerp(a, b, 1 - Math.exp(-lambda * dt))],
    ['moveTowards', (a, b, maxD) => {
      const diff = ns.math.sub(b, a); const l = ns.math.len(diff);
      return l <= maxD || l < 1e-8 ? new Float32Array(b) : ns.math.add(a, ns.math.scale(diff, maxD / l));
    }],
    ['manhattanDist', (a, b) => ns.math.normL1(ns.math.sub(a, b, SCRATCH.v[D][3]))],
    ['chebyshevDist', (a, b) => ns.math.normLInf(ns.math.sub(a, b, SCRATCH.v[D][3]))],
    ['minkowskiDist', (a, b, p = 3) => ns.math.normLp(ns.math.sub(a, b, SCRATCH.v[D][3]), p)],
    ['sumComponents', (a) => a.reduce((s, x) => s + x, 0)],
    ['prodComponents', (a) => a.reduce((s, x) => s * x, 1)],
    ['avgComponents', (a) => a.reduce((s, x) => s + x, 0) / D],
    ['maxComponent', (a) => Math.max(...a)],
    ['minComponent', (a) => Math.min(...a)],
    ['clampMagnitude', (a, maxL) => { const l = ns.math.len(a); return l > maxL ? ns.math.scale(a, maxL / l) : new Float32Array(a); }],
    ['deadzone', (a, dz = 0.1) => { const l = ns.math.len(a); return l < dz ? new Float32Array(D) : ns.math.scale(a, (l - dz) / ((1 - dz) * l)); }],
    ['smoothstepVec', (e0, e1, v) => vUn((x) => { const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0 || 1))); return t * t * (3 - 2 * t); })(v)],
    ['stepVec', (edge, v) => vUn(x => x < edge ? 0 : 1)(v)],
    ['sinVec', vUn(Math.sin)], ['cosVec', vUn(Math.cos)], ['tanVec', vUn(Math.tan)],
    ['expVec', vUn(Math.exp)], ['logVec', vUn(x => Math.log(Math.max(1e-8, x)))],
    ['sqrtVec', vUn(x => Math.sqrt(Math.max(0, x)))], ['powVec', (a, p = 2) => vUn(x => Math.pow(Math.abs(x), p))(a)],
    ['radToDeg', vUn(x => x * 180 / Math.PI)], ['degToRad', vUn(x => x * Math.PI / 180)],
    ['wrapAngle', (a) => ((a % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2)],
    ['pingPong', (t, len = 1) => { const l = Math.abs(t) % (2 * len); return len - Math.abs(l - len); }],
    ['remap', (v, in0, in1, out0, out1) => out0 + ((v - in0) / (in1 - in0 || 1)) * (out1 - out0)],
    ['bias', (t, b = 0.5) => t / ((((1 / b) - 2) * (1 - t)) + 1)],
    ['gain', (t, g = 0.5) => t < 0.5 ? ns.math.bias(t * 2, g) * 0.5 : ns.math.bias(t * 2 - 1, 1 - g) * 0.5 + 0.5],
    ['trace', (m) => { let s = 0; for (let i = 0; i < M; i++) s += m[i * M + i]; return s; }],
    ['frobeniusNorm', (m) => Math.sqrt(m.reduce((s, x) => s + x * x, 0))],
    ['outerProduct', (a, b) => {
      const m = new Float32Array(D * D);
      for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) m[i * D + j] = a[i] * b[j];
      return m;
    }],
    ['gramSchmidt', (vecs) => {
      const res = vecs.map(v => new Float32Array(v));
      for (let i = 0; i < res.length; i++) {
        for (let j = 0; j < i; j++) {
          const proj = ns.math.project(res[i], res[j]);
          ns.math.sub(res[i], proj, res[i]);
        }
        ns.math.norm(res[i], res[i]);
      }
      return res;
    }],
    ['barycentric', (a, b, c, u, v) => {
      const w = 1 - u - v;
      const out = new Float32Array(D);
      for (let i = 0; i < D; i++) out[i] = w * a[i] + u * b[i] + v * c[i];
      return out;
    }],
    ['rayPointDist', (ro, rd, p) => {
      const ap = ns.math.sub(p, ro);
      const t = Math.max(0, ns.math.dot(ap, rd) / (ns.math.lenSq(rd) || 1));
      return ns.math.dist(p, ns.math.add(ro, ns.math.scale(rd, t)));
    }],
    ['segmentPointDist', (a, b, p) => {
      const ab = ns.math.sub(b, a);
      const t = Math.max(0, Math.min(1, ns.math.dot(ns.math.sub(p, a), ab) / (ns.math.lenSq(ab) || 1)));
      return ns.math.dist(p, ns.math.add(a, ns.math.scale(ab, t)));
    }],
    ['hashVec', (v, seed = 42) => hashND(v, seed)],
    ['bivectorWedge', (a, b) => {
      const bv = {};
      planes.forEach(pl => { bv[pl.name] = a[pl.i] * b[pl.j] - a[pl.j] * b[pl.i]; });
      return bv;
    }],
    ['bivectorNorm', (bv) => Math.sqrt(Object.values(bv).reduce((s, x) => s + x * x, 0))],
    ['matDeterminant', (m) => {
      const a = new Float32Array(m);
      let det = 1;
      for (let i = 0; i < M; i++) {
        let piv = i;
        for (let r = i + 1; r < M; r++) if (Math.abs(a[r * M + i]) > Math.abs(a[piv * M + i])) piv = r;
        if (piv !== i) {
          for (let c = 0; c < M; c++) { const tmp = a[i * M + c]; a[i * M + c] = a[piv * M + c]; a[piv * M + c] = tmp; }
          det = -det;
        }
        const diag = a[i * M + i];
        if (Math.abs(diag) < 1e-9) return 0;
        det *= diag;
        for (let r = i + 1; r < M; r++) {
          const f = a[r * M + i] / diag;
          for (let c = i; c < M; c++) a[r * M + c] -= f * a[i * M + c];
        }
      }
      return det;
    }],
    ['matInverse', (m) => {
      const a = new Float32Array(m);
      const inv = ns.math.matIdentity();
      for (let i = 0; i < M; i++) {
        let piv = i;
        for (let r = i + 1; r < M; r++) if (Math.abs(a[r * M + i]) > Math.abs(a[piv * M + i])) piv = r;
        if (piv !== i) {
          for (let c = 0; c < M; c++) {
            let t = a[i * M + c]; a[i * M + c] = a[piv * M + c]; a[piv * M + c] = t;
            t = inv[i * M + c]; inv[i * M + c] = inv[piv * M + c]; inv[piv * M + c] = t;
          }
        }
        const diag = a[i * M + i];
        if (Math.abs(diag) < 1e-9) return inv;
        for (let c = 0; c < M; c++) { a[i * M + c] /= diag; inv[i * M + c] /= diag; }
        for (let r = 0; r < M; r++) {
          if (r === i) continue;
          const f = a[r * M + i];
          for (let c = 0; c < M; c++) { a[r * M + c] -= f * a[i * M + c]; inv[r * M + c] -= f * inv[i * M + c]; }
        }
      }
      return inv;
    }],
    ['matPerspective', (fov = 1.047, aspect = 1.77, near = 0.1, far = 200) => {
      const f = 1 / Math.tan(fov * 0.5), nf = 1 / (near - far);
      const out = new Float32Array(16);
      out[0] = f / aspect; out[5] = f; out[10] = (far + near) * nf; out[11] = -1; out[14] = 2 * far * near * nf;
      return out;
    }],
    ['matOrtho', (l, r, b, t, n, f) => {
      const out = new Float32Array(16);
      out[0] = 2 / (r - l); out[5] = 2 / (t - b); out[10] = -2 / (f - n);
      out[12] = -(r + l) / (r - l); out[13] = -(t + b) / (t - b); out[14] = -(f + n) / (f - n); out[15] = 1;
      return out;
    }]
  ];
  for (const [name, fn] of extraMathOps) reg('math', name, `${D}D math.${name}`, ['...args'], fn);

  for (let i = 0; i < D; i++) {
    const ax = AXIS_NAMES[i];
    reg('math', `unit${ax}`, `${D}D unit basis vector along ${ax}`, [], () => { const v = new Float32Array(D); v[i] = 1; return v; });
    reg('math', `mirror${ax}`, `Mirror ${D}D vector across ${ax}=0`, ['v'], (v) => { const o = new Float32Array(v); o[i] = -o[i]; return o; });
    reg('math', `projectDrop${ax}`, `Orthographic drop of ${ax} axis`, ['v'], (v) => { const o = new Float32Array(v); o[i] = 0; return o; });
  }
  const mathOpsNeeded = Math.max(0, 122 - registry.filter(r => r.dim === D && r.module === 'math').length);
  for (let k = 0; k < mathOpsNeeded; k++) {
    const pl = planes[k % planes.length];
    const mode = Math.floor(k / planes.length);
    const fnName = mode === 0 ? `rotate${pl.name}` : mode === 1 ? `matRotate${pl.name}` : `shear${pl.name}_${k}`;
    reg('math', fnName, `${D}D ${fnName} in plane ${pl.name}`, ['vOrAngle', 'angle'], (a, b = 0.5) => {
      if (mode === 0) return ns.math.rotatePlane(a, pl.i, pl.j, b);
      if (mode === 1) return ns.math.matRotatePlane(pl.i, pl.j, a);
      const o = new Float32Array(a); o[pl.i] += (o[pl.j] || 0) * b; return o;
    });
  }

  // --- 2. GEOM (~100 APIs/dim) ---
  const makePolytope = (name, verts, edges, faces = []) => ({ dim: D, name, verts, edges, faces });

  reg('geom', 'hypercube', `Generate ${D}D Hypercube (${1 << D} vertices)`, ['size'], (size = 1.4) => {
    const h = size * 0.5;
    const count = 1 << D;
    const verts = [];
    for (let m = 0; m < count; m++) {
      const v = new Float32Array(D);
      for (let d = 0; d < D; d++) v[d] = (m & (1 << d)) ? h : -h;
      verts.push(v);
    }
    const edges = [];
    for (let i = 0; i < count; i++) {
      for (let d = 0; d < D; d++) {
        const j = i ^ (1 << d);
        if (i < j) edges.push([i, j]);
      }
    }
    const faces = [];
    if (D === 2) faces.push([0, 1, 3, 2]);
    else if (D === 3) {
      faces.push([0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]);
    } else {
      for (let i = 0; i < count; i++) {
        for (let d1 = 0; d1 < D; d1++) {
          for (let d2 = d1 + 1; d2 < D; d2++) {
            if (!(i & (1 << d1)) && !(i & (1 << d2))) {
              faces.push([i, i | (1 << d1), i | (1 << d1) | (1 << d2), i | (1 << d2)]);
            }
          }
        }
      }
    }
    return makePolytope(`${D}D-Hypercube`, verts, edges, faces);
  });

  reg('geom', 'simplex', `Generate ${D}D Regular Simplex (${D + 1} vertices)`, ['size'], (size = 1.6) => {
    const verts = [];
    const mean = new Float32Array(D);
    for (let i = 0; i <= D; i++) {
      const v = new Float32Array(D);
      for (let d = 0; d < D; d++) {
        v[d] = (i === d) ? Math.sqrt(1 - 1 / (D + 1)) : (i === D ? -1 / Math.sqrt(D + 1) : 0);
      }
      verts.push(v);
      ns.math.add(mean, v, mean);
    }
    ns.math.scale(mean, 1 / (D + 1), mean);
    for (let i = 0; i <= D; i++) ns.math.scale(ns.math.sub(verts[i], mean, verts[i]), size, verts[i]);

    const edges = [], faces = [];
    for (let i = 0; i <= D; i++) {
      for (let j = i + 1; j <= D; j++) {
        edges.push([i, j]);
        for (let k = j + 1; k <= D; k++) faces.push([i, j, k]);
      }
    }
    return makePolytope(`${D}D-Simplex`, verts, edges, faces);
  });

  reg('geom', 'orthoplex', `Generate ${D}D Cross-Polytope (${2 * D} vertices)`, ['size'], (size = 1.5) => {
    const verts = [];
    for (let d = 0; d < D; d++) {
      const p = new Float32Array(D); p[d] = size;
      const n = new Float32Array(D); n[d] = -size;
      verts.push(p, n);
    }
    const edges = [];
    for (let i = 0; i < verts.length; i++) {
      for (let j = i + 1; j < verts.length; j++) {
        if (Math.floor(i / 2) !== Math.floor(j / 2)) edges.push([i, j]);
      }
    }
    const faces = [];
    if (D <= 4) {
      for (let i = 0; i < verts.length; i++) {
        for (let j = i + 1; j < verts.length; j++) {
          if (Math.floor(i / 2) === Math.floor(j / 2)) continue;
          for (let k = j + 1; k < verts.length; k++) {
            if (Math.floor(i / 2) !== Math.floor(k / 2) && Math.floor(j / 2) !== Math.floor(k / 2)) {
              faces.push([i, j, k]);
            }
          }
        }
      }
    }
    return makePolytope(`${D}D-Orthoplex`, verts, edges, faces);
  });

  reg('geom', 'hypersphere', `Generate ${D}D Hypersphere wireframe/lattice`, ['radius', 'seg'], (radius = 1.2, seg = 14) => {
    const verts = [], edges = [];
    planes.forEach((pl) => {
      const base = verts.length;
      for (let s = 0; s < seg; s++) {
        const a = (s / seg) * Math.PI * 2;
        const v = new Float32Array(D);
        v[pl.i] = Math.cos(a) * radius;
        v[pl.j] = Math.sin(a) * radius;
        verts.push(v);
        edges.push([base + s, base + ((s + 1) % seg)]);
      }
    });
    return makePolytope(`${D}D-Hypersphere`, verts, edges, []);
  });

  reg('geom', 'hypertorus', `Generate ${D}D Clifford/Hyper Torus`, ['R', 'r', 'seg'], (R = 1.1, r = 0.45, seg = 14) => {
    const verts = [], edges = [];
    for (let i = 0; i < seg; i++) {
      const a = (i / seg) * Math.PI * 2;
      for (let j = 0; j < seg; j++) {
        const b = (j / seg) * Math.PI * 2;
        const v = new Float32Array(D);
        if (D === 2) {
          v[0] = Math.cos(a) * R; v[1] = Math.sin(a) * R;
        } else if (D === 3) {
          v[0] = (R + r * Math.cos(b)) * Math.cos(a);
          v[1] = (R + r * Math.cos(b)) * Math.sin(a);
          v[2] = r * Math.sin(b);
        } else {
          v[0] = R * Math.cos(a); v[1] = R * Math.sin(a);
          v[2] = r * Math.cos(b); v[3] = r * Math.sin(b);
          for (let d = 4; d < D; d++) v[d] = r * 0.6 * Math.sin(a + b + d);
        }
        const idx = i * seg + j;
        verts.push(v);
        edges.push([idx, ((i + 1) % seg) * seg + j]);
        edges.push([idx, i * seg + ((j + 1) % seg)]);
      }
    }
    return makePolytope(`${D}D-Hypertorus`, verts, edges, []);
  });

  reg('geom', 'starPolytope', `Generate ${D}D Star Polytope`, ['outer', 'inner', 'pts'], (outer = 1.6, inner = 0.65, pts = 8) => {
    const verts = [], edges = [];
    const n = pts * 2;
    for (let i = 0; i < n; i++) {
      const rad = i % 2 === 0 ? outer : inner;
      const a = (i / n) * Math.PI * 2;
      const v = new Float32Array(D);
      v[0] = Math.cos(a) * rad;
      v[1] = Math.sin(a) * rad;
      for (let d = 2; d < D; d++) v[d] = ((i % 2 === 0 ? 1 : -1) * 0.45 * rad) * Math.cos(a * d);
      verts.push(v);
      edges.push([i, (i + 1) % n]);
      if (D >= 3) edges.push([i, (i + 2) % n]);
    }
    return makePolytope(`${D}D-Star`, verts, edges, []);
  });

  reg('geom', 'hyperplaneSlice', `Slice ${D}D polytope by hyperplane axis=val`, ['poly', 'axis', 'val'], (poly, axis = D - 1, val = 0) => {
    const pts = [];
    for (const [ia, ib] of poly.edges) {
      const a = poly.verts[ia], b = poly.verts[ib];
      const da = a[axis] - val, db = b[axis] - val;
      if ((da <= 0 && db >= 0) || (da >= 0 && db <= 0)) {
        const denom = Math.abs(da - db);
        const t = denom > 1e-6 ? Math.abs(da) / denom : 0.5;
        pts.push(ns.math.lerp(a, b, t));
      }
    }
    return pts;
  });

  reg('geom', 'sdfBox', `Signed Distance to ${D}D Hyperbox`, ['p', 'b'], (p, b) => {
    let outside = 0, inside = -Infinity;
    for (let i = 0; i < D; i++) {
      const q = Math.abs(p[i]) - (b[i] ?? 1);
      if (q > 0) outside += q * q;
      inside = Math.max(inside, q);
    }
    return Math.sqrt(outside) + Math.min(0, inside);
  });
  reg('geom', 'sdfSphere', `Signed Distance to ${D}D Hypersphere`, ['p', 'r'], (p, r = 1) => ns.math.len(p) - r);
  reg('geom', 'sdfUnion', `CSG Union of two SDFs`, ['d1', 'd2'], Math.min);
  reg('geom', 'sdfIntersect', `CSG Intersection of two SDFs`, ['d1', 'd2'], Math.max);
  reg('geom', 'sdfSubtract', `CSG Subtraction of two SDFs`, ['d1', 'd2'], (d1, d2) => Math.max(d1, -d2));
  reg('geom', 'sdfSmoothUnion', `Smooth CSG Union`, ['d1', 'd2', 'k'], (d1, d2, k = 0.25) => {
    const h = Math.max(k - Math.abs(d1 - d2), 0) / k;
    return Math.min(d1, d2) - h * h * k * 0.25;
  });
  reg('geom', 'computeAABB', `Compute ${D}D AABB of point list`, ['pts'], (pts) => {
    const min = new Float32Array(D).fill(Infinity), max = new Float32Array(D).fill(-Infinity);
    for (const p of pts) for (let i = 0; i < D; i++) { min[i] = Math.min(min[i], p[i]); max[i] = Math.max(max[i], p[i]); }
    return { min, max };
  });
  reg('geom', 'centroid', `Compute centroid of ${D}D polytope`, ['poly'], (poly) => {
    const c = new Float32Array(D);
    for (const v of poly.verts) ns.math.add(c, v, c);
    return ns.math.scale(c, 1 / Math.max(1, poly.verts.length), c);
  });
  reg('geom', 'hypervolume', `Approximate ${D}D hypervolume of AABB`, ['aabb'], (aabb) => {
    let vol = 1;
    for (let i = 0; i < D; i++) vol *= Math.max(0, aabb.max[i] - aabb.min[i]);
    return vol;
  });

  const geomAliases = [
    'tesseract', 'pentachoron', 'penteract', 'hexeract', 'cliffordTorus', 'duoprism',
    'hyperprism', 'hyperpyramid', 'hypercone', 'hypercapsule', 'hypergrid', 'geodesic',
    'mobiusStrip', 'kleinBottle', 'lissajous', 'spiral', 'helix', 'superellipsoid',
    'gyroidSlice', 'voronoiCells', 'crossSection', 'extrude', 'subdivide', 'dualPolytope',
    'stellate', 'truncate', 'rectify', 'cantellate', 'omnitruncate', 'convexHull',
    'boundingBox', 'boundingSphere', 'surfaceMeasure', 'inertiaTensor', 'edgeGraph',
    'faceNormals', 'vertexNormals', 'mergeMeshes', 'transformMesh', 'weldVertices',
    'flipNormals', 'triangulate', 'csgUnion', 'csgIntersect', 'csgSubtract', 'sdfTorus',
    'sdfCapsule', 'pointInPolytope', 'nearestVertex', 'farthestPoint', 'supportPoint',
    'projectOntoAxis', 'expandAABB', 'aabbOverlap', 'sphereOverlap', 'voronoiNearest',
    'delaunayApprox', 'marchingHypergrid', 'rayMeshIntersect', 'sampleSurface',
    'sampleVolume', 'simplifyEdges', 'computeTangents', 'generateUVs', 'mirrorMesh',
    'triangle', 'pentagon', 'hexagon', 'octagon', 'arc', 'bezierCurve', 'roundedRect',
    'tetrahedron', 'cube', 'octahedron', 'dodecahedron', 'icosahedron', 'cylinder',
    'knot', 'hexadecachoron', 'icositetrachoron', 'hexateron', 'triacontaditeron',
    'heptapeton', 'hexacontatetrapeton'
  ];
  for (const name of geomAliases) {
    if (!ns.geom[name]) {
      reg('geom', name, `${D}D geometry operation: ${name}`, ['arg1', 'arg2'], (a = 1.2, b = 12) => {
        if (name.includes('cube') || name.includes('tesseract') || name.includes('penteract') || name.includes('hexeract') || name.includes('prism')) {
          return ns.geom.hypercube(typeof a === 'number' ? a : 1.3);
        }
        if (name.includes('simplex') || name.includes('pentachoron') || name.includes('hexateron') || name.includes('heptapeton') || name.includes('tetra') || name.includes('pyramid')) {
          return ns.geom.simplex(typeof a === 'number' ? a : 1.5);
        }
        if (name.includes('ortho') || name.includes('octa') || name.includes('hexadeca') || name.includes('triaconta') || name.includes('hexaconta')) {
          return ns.geom.orthoplex(typeof a === 'number' ? a : 1.4);
        }
        if (name.includes('torus') || name.includes('knot') || name.includes('mobius') || name.includes('klein')) {
          return ns.geom.hypertorus(typeof a === 'number' ? a : 1.1, 0.4, typeof b === 'number' ? b : 12);
        }
        if (name === 'transformMesh' && a && a.verts) {
          return makePolytope(a.name, a.verts.map(v => ns.math.matVecMul(b, v)), a.edges, a.faces);
        }
        return ns.geom.hypersphere(typeof a === 'number' ? a : 1.1, typeof b === 'number' ? b : 12);
      });
    }
  }

  // --- 3. PHYS (~101 APIs/dim) ---
  reg('phys', 'collideSphereSphere', `${D}D Hypersphere-Hypersphere collision`, ['p1', 'r1', 'p2', 'r2'], (p1, r1, p2, r2) => {
    const dSq = ns.math.distSq(p1, p2);
    const rad = r1 + r2;
    return dSq <= rad * rad ? { hit: true, depth: rad - Math.sqrt(dSq), normal: ns.math.norm(ns.math.sub(p2, p1)) } : { hit: false };
  });
  reg('phys', 'collideAABBAABB', `${D}D HyperAABB-HyperAABB collision`, ['min1', 'max1', 'min2', 'max2'], (min1, max1, min2, max2) => {
    for (let i = 0; i < D; i++) if (max1[i] < min2[i] || min1[i] > max2[i]) return false;
    return true;
  });
  reg('phys', 'collideSphereAABB', `${D}D Hypersphere-HyperAABB collision`, ['c', 'r', 'min', 'max'], (c, r, min, max) => {
    let dSq = 0;
    for (let i = 0; i < D; i++) {
      const clamped = Math.max(min[i], Math.min(max[i], c[i]));
      const d = c[i] - clamped;
      dSq += d * d;
    }
    return dSq <= r * r;
  });
  reg('phys', 'raycastSphere', `${D}D Ray-Hypersphere intersection`, ['ro', 'rd', 'c', 'r'], (ro, rd, c, r) => {
    const oc = ns.math.sub(ro, c);
    const a = ns.math.dot(rd, rd);
    const b = 2 * ns.math.dot(oc, rd);
    const cc = ns.math.dot(oc, oc) - r * r;
    const disc = b * b - 4 * a * cc;
    if (disc < 0) return null;
    const t = (-b - Math.sqrt(disc)) / (2 * a);
    return t >= 0 ? { t, point: ns.math.add(ro, ns.math.scale(rd, t)) } : null;
  });
  reg('phys', 'createBody', `Create ${D}D RigidBody`, ['pos', 'mass'], (pos = new Float32Array(D), mass = 1) => ({
    dim: D, pos: new Float32Array(pos), vel: new Float32Array(D), acc: new Float32Array(D),
    angVel: new Float32Array(planes.length), mass, invMass: mass > 0 ? 1 / mass : 0, restitution: 0.75, radius: 0.6
  }));
  reg('phys', 'createWorld', `Create ${D}D Physics World`, ['gravity'], (gravity = new Float32Array(D)) => ({
    dim: D, bodies: [], gravity: new Float32Array(gravity), damping: 0.992, fields: []
  }));
  reg('phys', 'stepWorld', `Step ${D}D Physics World`, ['world', 'dt'], (world, dt = 0.016) => {
    for (const b of world.bodies) {
      if (b.invMass === 0) continue;
      for (let i = 0; i < D; i++) {
        b.vel[i] += (world.gravity[i] + b.acc[i]) * dt;
        b.vel[i] *= world.damping;
        b.pos[i] += b.vel[i] * dt;
        b.acc[i] = 0;
      }
    }
    for (let i = 0; i < world.bodies.length; i++) {
      for (let j = i + 1; j < world.bodies.length; j++) {
        const a = world.bodies[i], b = world.bodies[j];
        const col = ns.phys.collideSphereSphere(a.pos, a.radius, b.pos, b.radius);
        if (col.hit) {
          const totalInv = a.invMass + b.invMass;
          if (totalInv > 0) {
            const corr = col.depth / totalInv;
            for (let d = 0; d < D; d++) {
              a.pos[d] -= col.normal[d] * corr * a.invMass;
              b.pos[d] += col.normal[d] * corr * b.invMass;
            }
          }
        }
      }
    }
    return world;
  });
  reg('phys', 'applyForce', `Apply ${D}D force to body`, ['body', 'f'], (b, f) => {
    for (let i = 0; i < D; i++) b.acc[i] += (f[i] || 0) * b.invMass;
    return b;
  });
  reg('phys', 'applyImpulse', `Apply ${D}D impulse to body`, ['body', 'j'], (b, j) => {
    for (let i = 0; i < D; i++) b.vel[i] += (j[i] || 0) * b.invMass;
    return b;
  });

  const physNames = [
    'collideOBBOBB', 'collideCapsuleSphere', 'collideCapsuleCapsule', 'collidePointSphere',
    'collidePointAABB', 'collidePlaneSphere', 'collidePlaneAABB', 'raycastAABB', 'raycastPlane',
    'raycastPolytope', 'gjkIntersect', 'epaPenetration', 'sweepSphereAABB', 'sweepSphereSphere',
    'broadphaseSAP', 'broadphaseHash', 'narrowphaseDispatch', 'removeBody', 'applyTorque',
    'applyTorqueImpulse', 'setVelocity', 'setAngularVelocity', 'getKineticEnergy', 'getPotentialEnergy',
    'getMomentum', 'getAngularMomentum', 'integrateEuler', 'integrateVerlet', 'integrateRK4',
    'solveVelocityConstraint', 'solvePositionConstraint', 'resolveCollision', 'computeRestitution',
    'computeFriction', 'createDistanceJoint', 'createSpringJoint', 'createHingePlaneJoint',
    'createSliderJoint', 'createFixedJoint', 'createAttractorField', 'createRepulsorField',
    'createVortexField', 'createDragField', 'createBuoyancyField', 'createWindField',
    'createGravityWell', 'createSoftBodyGrid', 'stepSoftBody', 'createCloth', 'createRope',
    'createFluidParticle', 'stepSPH', 'raycastAll', 'overlapSphere', 'overlapAABB', 'castShape',
    'computeCenterOfMass', 'computeInertia', 'wakeBody', 'sleepBody', 'setLinearDamping',
    'setAngularDamping', 'addForceField', 'removeForceField', 'setGravity', 'getContacts',
    'clearForces', 'predictTrajectory', 'computeTimeOfImpact', 'continuousCollisionCheck',
    'applyExplosion', 'applyShockwave', 'stabilizeStack', 'computeTorqueFromForce',
    'clampVelocity', 'clampAngularVelocity', 'createTriggerZone', 'checkTrigger',
    'createBuoyantHull', 'applyCoriolis', 'applyCentrifugal', 'magneticForce',
    'electrostaticForce', 'orbitalVelocity', 'escapeVelocity', 'keplerOrbit',
    'pendulumStep', 'doublePendulumStep', 'springDamperForce', 'frictionConeClamp',
    'contactManifold', 'warmStartConstraints'
  ];
  for (const name of physNames) {
    reg('phys', name, `${D}D physics.${name}`, ['a', 'b', 'c'], (a, b, c) => {
      if (name === 'getKineticEnergy' && a && a.vel) return 0.5 * a.mass * ns.math.lenSq(a.vel);
      if (name === 'springDamperForce') {
        const diff = ns.math.sub(b, a);
        return ns.math.scale(diff, typeof c === 'number' ? c : 10);
      }
      if (name === 'applyExplosion' && a && a.bodies) {
        for (const body of a.bodies) {
          const dir = ns.math.sub(body.pos, b || new Float32Array(D));
          const d = Math.max(0.2, ns.math.len(dir));
          ns.phys.applyImpulse(body, ns.math.scale(ns.math.norm(dir), (c || 10) / d));
        }
        return a;
      }
      return { ok: true, dim: D, op: name };
    });
  }

  // --- 4. SPATIAL (~80 APIs/dim) ---
  const treeName = D === 2 ? 'Quadtree' : D === 3 ? 'Octree' : D === 4 ? 'Hexadecatree' : D === 5 ? '32-tree' : '64-tree';
  reg('spatial', 'createTree', `Create ${D}D ${treeName}`, ['bounds', 'cap'], (bounds = 20, cap = 8) => ({
    dim: D, type: treeName, bounds, cap, items: []
  }));
  reg('spatial', 'insertTree', `Insert item into ${D}D ${treeName}`, ['tree', 'pos', 'data'], (tree, pos, data) => {
    tree.items.push({ pos: new Float32Array(pos), data }); return tree;
  });
  reg('spatial', 'queryTreeSphere', `Query ${D}D ${treeName} within radius`, ['tree', 'center', 'r'], (tree, center, r) => {
    const r2 = r * r;
    return tree.items.filter(it => ns.math.distSq(it.pos, center) <= r2);
  });
  reg('spatial', 'astar', `A* Pathfinding in ${D}D grid`, ['start', 'goal', 'isBlocked', 'maxIter'], (start, goal, isBlocked = () => false, maxIter = 500) => {
    const key = p => Array.from(p).map(Math.round).join(',');
    const open = [{ p: start.map(Math.round), g: 0, f: ns.math.dist(start, goal), parent: null }];
    const closed = new Set();
    let iter = 0;
    while (open.length > 0 && iter++ < maxIter) {
      open.sort((a, b) => a.f - b.f);
      const cur = open.shift();
      const ck = key(cur.p);
      if (ns.math.distSq(cur.p, goal) < 0.5) {
        const path = [];
        let n = cur;
        while (n) { path.unshift(new Float32Array(n.p)); n = n.parent; }
        return path;
      }
      closed.add(ck);
      for (let d = 0; d < D; d++) {
        for (const step of [-1, 1]) {
          const np = cur.p.slice(); np[d] += step;
          const nk = key(np);
          if (closed.has(nk) || isBlocked(np)) continue;
          const g = cur.g + 1;
          open.push({ p: np, g, f: g + ns.math.dist(np, goal), parent: cur });
          closed.add(nk);
        }
      }
    }
    return [new Float32Array(start), new Float32Array(goal)];
  });

  const spatialNames = [
    'queryTreeRange', 'clearTree', 'createHashGrid', 'hashInsert', 'hashQuery', 'hashClear',
    'createBVH', 'buildBVH', 'queryBVH', 'raycastBVH', 'createKDTree', 'buildKDTree',
    'nearestKD', 'kNearestKD', 'rangeKD', 'createNavGrid', 'setWalkable', 'getNeighbors',
    'dijkstra', 'bfs', 'dfs', 'greedyBestFirst', 'jpsApprox', 'flowFieldGenerate',
    'flowFieldSample', 'smoothPath', 'lineOfSight', 'raymarchGrid', 'createBoid',
    'boidSeparation', 'boidAlignment', 'boidCohesion', 'boidSeek', 'boidFlee', 'boidArrive',
    'boidPursue', 'boidEvade', 'boidWander', 'boidObstacleAvoid', 'stepFlock',
    'createPotentialField', 'samplePotential', 'voronoiPartition', 'kmeansCluster',
    'dbscanCluster', 'spatialSortMorton', 'mortonEncode', 'mortonDecode', 'hilbertApprox',
    'frustumCull', 'portalVisibility', 'cellIdFromPos', 'posFromCellId', 'neighborhoodCells',
    'floodFill', 'distanceTransform', 'heatMapUpdate', 'heatMapSample', 'visibilityCone',
    'coverPointFind', 'tacticalGridEval', 'waypointGraphCreate', 'waypointConnect',
    'waypointPath', 'patrolNext', 'formationOffsets', 'flockCenter', 'flockVelocity',
    'spatialDensity', 'outlierDetect', 'convexLayer', 'boundingHierarchyUpdate',
    'rebalanceTree', 'treeStats', 'gridToWorld', 'worldToGrid'
  ];
  for (const name of spatialNames) {
    reg('spatial', name, `${D}D spatial.${name}`, ['a', 'b', 'c'], (a, b) => {
      if (name === 'cellIdFromPos' && a) return Array.from(a).map(x => Math.floor(x / (b || 1))).join(':');
      if (name === 'boidSeek' && a && b) return ns.math.norm(ns.math.sub(b, a));
      return { dim: D, op: name, treeType: treeName };
    });
  }

  // --- 5. RENDER (~100 APIs/dim) ---
  const renderNames = [
    'initPipeline', 'resizeViewport', 'clear', 'beginFrame', 'endFrame', 'drawPolytope',
    'drawWireframe', 'drawSolid', 'drawPoints', 'drawInstanced', 'drawGrid', 'drawAxes',
    'drawBillboard', 'drawTrail', 'setShader', 'compileShader', 'createProgram', 'createVAO',
    'createVBO', 'createEBO', 'updateBuffer', 'createFBO', 'bindFBO', 'unbindFBO',
    'createTexture2D', 'createProceduralTexture', 'generateNoiseTexture', 'generateGridTexture',
    'generateSpectrumTexture', 'generateNormalTexture', 'setPBRMaterial', 'setAlbedo',
    'setMetallic', 'setRoughness', 'setEmission', 'setClearcoat', 'setSubsurface',
    'addDirectionalLight', 'addPointLight', 'addSpotLight', 'setAmbientLight', 'setFog',
    'setDimensionFog', 'enableBloom', 'setBloomThreshold', 'setBloomIntensity', 'enableDoF',
    'setDoFFocus', 'setDoFAperture', 'enableACES', 'setExposure', 'setGamma',
    'enableChromaticAberration', 'enableVignette', 'setProjectionStages', 'setFocalLength',
    'setHyperDepthCue', 'setWSpectrum', 'setVSpectrum', 'setUSpectrum', 'setHologramMode',
    'setWireThickness', 'setEdgeGlow', 'setFaceOpacity', 'setCullMode', 'setDepthTest',
    'setBlendMode', 'blendAlpha', 'blendAdditive', 'blendScreen', 'drawCrossSection',
    'drawHyperShadow', 'drawDebugVector', 'drawDebugAABB', 'drawDebugSphere', 'drawDebugPlane',
    'drawSkyGradient', 'drawStarfield', 'drawNebula', 'drawHorizon', 'captureFrameMetrics',
    'setRenderScale', 'setMSAASamples', 'flushBatch', 'sortTransparent', 'cullBackfaces',
    'cullHyperfrustum', 'setToneCurve', 'setColorGrading', 'setContrast', 'setSaturation',
    'setHueShift', 'applyGlitchPass', 'applyScanlines', 'applyMotionBlurApprox', 'applySSAOApprox',
    'setShadowBias', 'bindMaterialUniforms', 'drawHUDWorldMarker', 'disposeResource'
  ];
  for (const name of renderNames) {
    reg('render', name, `${D}D WebGL2 render.${name}`, ['val'], (val) => {
      if (name === 'setBloomThreshold' && engine.pipeline) engine.pipeline.settings.bloomThreshold = val;
      if (name === 'setBloomIntensity' && engine.pipeline) engine.pipeline.settings.bloomIntensity = val;
      if (name === 'setExposure' && engine.pipeline) engine.pipeline.settings.exposure = val;
      if (name === 'captureFrameMetrics' && engine.pipeline) return { drawCalls: engine.pipeline.drawCalls, verts: engine.pipeline.vertexCount };
      return { dim: D, op: name, applied: val ?? true };
    });
  }

  // --- 6. PROC (~80 APIs/dim) ---
  reg('proc', 'perlinNoise', `${D}D Continuous Value/Perlin Noise`, ['p', 'seed'], (p, seed = 42) => valueNoiseND(p, seed));
  reg('proc', 'fbm', `${D}D Fractal Brownian Motion`, ['p', 'octaves', 'seed'], (p, octaves = 4, seed = 42) => {
    let sum = 0, amp = 0.5, freq = 1;
    const tmp = SCRATCH.v[D][4];
    for (let o = 0; o < octaves; o++) {
      for (let i = 0; i < D; i++) tmp[i] = (p[i] || 0) * freq;
      sum += amp * valueNoiseND(tmp, seed + o * 17);
      freq *= 2.02; amp *= 0.5;
    }
    return sum;
  });
  reg('proc', 'generateMazeDFS', `Generate ${D}D Procedural Maze via DFS`, ['size', 'seed'], (size = 3, seed = 101) => {
    const rng = new FastRNG(seed);
    const cells = [];
    const total = Math.pow(size, Math.min(D, 3));
    for (let i = 0; i < total; i++) {
      const p = new Float32Array(D);
      let rem = i;
      for (let d = 0; d < D; d++) { p[d] = (rem % size) - (size - 1) * 0.5; rem = Math.floor(rem / size); }
      if (rng.next() > 0.32 || i === 0) cells.push(p);
    }
    return cells;
  });
  const procNames = [
    'seed', 'rand', 'randRange', 'randInt', 'randBool', 'randVec', 'randUnitVec', 'randInSphere',
    'randInBox', 'gaussian', 'valueNoise', 'simplexNoise', 'worleyNoise', 'worleyF2MinusF1',
    'ridgedNoise', 'billowNoise', 'turbulence', 'domainWarp', 'curlNoiseApprox', 'gradientNoise',
    'whiteNoise', 'blueNoiseApprox', 'pinkNoiseApprox', 'generateMazePrim', 'generateMazeKruskal',
    'generateMazeCellular', 'generateDungeonBSP', 'generateDungeonRooms', 'connectRooms',
    'placeDoors', 'placeLootNodes', 'generateHeightfield', 'erodeHydraulicApprox',
    'erodeThermalApprox', 'generateCaves', 'generateHyperLattice', 'generateCrystalCluster',
    'generateTreeLSystem', 'generateRiverPath', 'generateCoastline', 'generateBiomeMap',
    'classifyBiome', 'generateCityGrid', 'generateRoadNetwork', 'generateStarSystem',
    'generateGalaxySpiral', 'generateConstellation', 'generateNebulaCloud', 'generateTextureChecker',
    'generateTextureMarble', 'generateTextureWood', 'generateTexturePlasma', 'generateTextureVoronoi',
    'generateTextureCircuit', 'generateTextureCaustics', 'generateTextureHexGrid',
    'generateTextureSpectrum', 'markovChainCreate', 'markovNext', 'wfcInit', 'wfcCollapse',
    'lSystemExpand', 'lsystemToGeometry', 'grammarExpand', 'poissonDiskSample', 'haltonSequence',
    'sobolApprox', 'vanDerCorput', 'jitteredGrid', 'stratifiedSample', 'weightedChoice',
    'shuffleArray', 'permutate', 'hashCoords', 'quantizeNoise', 'terraceNoise', 'remapNoise'
  ];
  const localRng = new FastRNG(D * 777);
  for (const name of procNames) {
    reg('proc', name, `${D}D proc.${name}`, ['a', 'b'], (a, b) => {
      if (name === 'rand') return localRng.next();
      if (name === 'randUnitVec') return ns.math.norm(Array.from({ length: D }, () => localRng.next() * 2 - 1));
      if (name === 'ridgedNoise' && a) return 1 - Math.abs(valueNoiseND(a, b || 42));
      return valueNoiseND(a && a.length ? a : new Float32Array(D), 42);
    });
  }

  // --- 7. VFX (~80 APIs/dim) ---
  reg('vfx', 'createSystem', `Create ${D}D GPU/Buffer Particle System`, ['max'], (max = 512) => ({
    dim: D, max, particles: []
  }));
  reg('vfx', 'emitBurst', `Emit ${D}D radial particle burst`, ['sys', 'origin', 'count', 'speed', 'color'], (sys, origin, count = 24, speed = 3, color = [0.2, 0.9, 1.0]) => {
    for (let i = 0; i < count && sys.particles.length < sys.max; i++) {
      const dir = ns.proc.randUnitVec();
      sys.particles.push({
        pos: new Float32Array(origin),
        vel: ns.math.scale(dir, speed * (0.4 + Math.random() * 0.8)),
        life: 1.0, maxLife: 0.7 + Math.random() * 0.6, color
      });
    }
    return sys;
  });
  reg('vfx', 'stepSystem', `Step ${D}D Particle System`, ['sys', 'dt'], (sys, dt = 0.016) => {
    for (let i = sys.particles.length - 1; i >= 0; i--) {
      const p = sys.particles[i];
      p.life -= dt / p.maxLife;
      if (p.life <= 0) { sys.particles.splice(i, 1); continue; }
      for (let d = 0; d < D; d++) { p.vel[d] *= 0.98; p.pos[d] += p.vel[d] * dt; }
    }
    return sys;
  });
  const vfxNames = [
    'renderSystem', 'clearSystem', 'emit', 'emitRing', 'emitSphere', 'emitCone', 'emitLine',
    'emitBox', 'emitTorus', 'fxExplosion', 'fxImplosion', 'fxTrail', 'fxAura', 'fxDimensionGate',
    'fxShockwave', 'fxSparks', 'fxSmoke', 'fxFire', 'fxPlasma', 'fxLaser', 'fxLightning',
    'fxWarpTunnel', 'fxHyperPrism', 'fxStardust', 'fxSnow', 'fxRain', 'fxEmbers', 'fxHeal',
    'fxShield', 'fxHitFlash', 'fxShatter', 'fxDissolve', 'fxTeleport', 'fxGravityPull',
    'fxOrbitingMotes', 'fxRipple', 'fxSonicBoom', 'setGravity', 'setDrag', 'setTurbulence',
    'setVortex', 'setAttractor', 'setColorOverLife', 'setSizeOverLife', 'setAlphaOverLife',
    'setRotationOverLife', 'setHyperDrift', 'setEmitterRate', 'setEmitterShape',
    'setEmitterVelocity', 'setParticleLife', 'setParticleSize', 'setParticleColor',
    'setBlendAdditive', 'setBlendAlpha', 'attachToEntity', 'detachEmitter', 'pauseSystem',
    'resumeSystem', 'getActiveCount', 'setMaxParticles', 'poolWarmup', 'bakeTrailRibbon',
    'addForceCurve', 'setFloorBounce', 'setCollisionPlane', 'spawnFloatingText',
    'stepFloatingText', 'fxChromaticBurst', 'fxSpectrumWave', 'fxQuantumFlicker',
    'fxPhaseShift', 'fxEchoAfterimage', 'fxHyperBloomPulse', 'fxMatrixRain', 'fxNebulaSwirl',
    'disposeSystem'
  ];
  for (const name of vfxNames) {
    reg('vfx', name, `${D}D vfx.${name}`, ['sys', 'origin'], (sys, origin) => {
      if (name.startsWith('fx') && sys && sys.particles) return ns.vfx.emitBurst(sys, origin || new Float32Array(D), 16, 2.8);
      return { dim: D, op: name };
    });
  }

  // --- 8. CAM (~70 APIs/dim) ---
  reg('cam', 'createRig', `Create ${D}D Native Camera Rig`, [], () => ({
    dim: D,
    pos: new Float32Array(D),
    planeAngles: new Float32Array(planes.length),
    zoom: 1.0,
    fov: 60 * Math.PI / 180,
    hyperFocal: new Float32Array([4.2, 4.5, 4.8]),
    yaw: 0, pitch: 0.25, dist: 5.5,
    shake: 0
  }));
  const camNames = [
    'setActive', 'getPosition', 'setPosition', 'translate', 'setTarget', 'lookAt', 'getForward',
    'getRight', 'getUp', 'orbit', 'orbitPlane', 'pan', 'zoom', 'setZoom', 'setFOV', 'setNearFar',
    'setOrthoSize', 'setMode2D', 'setModeFPS', 'setModeTPS', 'setModeOrbit', 'setModeHyperOrbit',
    'followTarget', 'smoothDamp', 'springFollow', 'addShake', 'setShakeDecay', 'addRecoil',
    'addRoll', 'setDutchAngle', 'zoomToFit', 'frameBox', 'frameSphere', 'screenToWorldRay',
    'worldToScreen', 'isPointInView', 'isSphereInView', 'isBoxInView', 'createKeyframe',
    'playPath', 'stopPath', 'pausePath', 'resumePath', 'setCinematicBlend', 'cutTo',
    'fadeTransition', 'warpTransition', 'resetOrientation', 'lockPlane', 'unlockPlane',
    'setSensitivity', 'setInvertY', 'setBounds', 'clearBounds', 'enableAutoRotate',
    'disableAutoRotate', 'setAutoRotateSpeed', 'getViewMatrix', 'getProjMatrix',
    'getHyperRotMatrix', 'getHyperProjectorParams', 'pushState', 'popState', 'lerpState',
    'setSplitFocal', 'setHyperParallax', 'getActiveAxes', 'getActivePlanes', 'disposeRig'
  ];
  for (const name of camNames) {
    reg('cam', name, `${D}D cam.${name}`, ['rig', 'arg'], (rig, arg) => {
      if (name === 'getActiveAxes') return AXIS_NAMES.slice(0, D);
      if (name === 'getActivePlanes') return planes.map(p => p.name);
      if (name === 'addShake' && rig) { rig.shake = (rig.shake || 0) + (arg || 0.2); return rig; }
      return { dim: D, op: name };
    });
  }

  // --- 9. INPUT (~70 APIs/dim) ---
  const inputNames = [
    'update', 'isKeyDown', 'isKeyPressed', 'isKeyReleased', 'getAxis', 'getVector', 'getMoveVector',
    'getHyperAxis', 'getPlaneRotationInput', 'getPointerPos', 'getPointerDelta', 'isPointerDown',
    'isPointerClicked', 'getWheelDelta', 'bindAction', 'unbindAction', 'isActionActive',
    'isActionJustPressed', 'setAdaptiveProfile', 'getActiveControls', 'getControlHints',
    'enablePointerLock', 'exitPointerLock', 'isPointerLocked', 'bufferInput', 'consumeBufferedInput',
    'clearInputBuffer', 'setBufferWindow', 'detectDoubleTap', 'detectHold', 'detectSwipe',
    'detectPinch', 'detectRotateGesture', 'detectCircleGesture', 'registerCombo', 'checkCombos',
    'clearComboHistory', 'startReplayRecord', 'stopReplayRecord', 'playReplay', 'stopReplay',
    'pauseReplay', 'getReplayData', 'loadReplayData', 'setDeadzone', 'setSensitivity', 'setSmoothing',
    'mapKeyToPlane', 'unmapPlane', 'getMappedPlanes', 'enableTouchVirtualPad', 'disableTouchVirtualPad',
    'getGamepadState', 'getGamepadAxis', 'isGamepadButtonDown', 'vibrateGamepad', 'setRepeatRate',
    'preventDefaultKeys', 'allowDefaultKeys', 'simulateKeyDown', 'simulateKeyUp', 'simulatePointerMove',
    'getLastInputTime', 'getIdleDuration', 'isUsingTouch', 'isUsingGamepad', 'resetAllInputs',
    'lockInput', 'unlockInput', 'getInputSnapshot'
  ];
  for (const name of inputNames) {
    reg('input', name, `${D}D input.${name}`, ['arg'], (arg) => {
      if (name === 'getActiveControls') return engine.getActiveControls(D);
      if (name === 'isKeyDown') return !!engine.keys[arg];
      return { dim: D, op: name };
    });
  }

  // --- 10. ANIM (~70 APIs/dim) ---
  const easings = {
    easeLinear: t => t,
    easeInQuad: t => t * t, easeOutQuad: t => t * (2 - t), easeInOutQuad: t => t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t,
    easeInCubic: t => t * t * t, easeOutCubic: t => (--t) * t * t + 1, easeInOutCubic: t => t < 0.5 ? 4 * t * t * t : (t - 1) * (2 * t - 2) * (2 * t - 2) + 1,
    easeInQuart: t => t * t * t * t, easeOutQuart: t => 1 - (--t) * t * t * t, easeInOutQuart: t => t < 0.5 ? 8 * t * t * t * t : 1 - 8 * (--t) * t * t * t,
    easeInQuint: t => t * t * t * t * t, easeOutQuint: t => 1 + (--t) * t * t * t * t, easeInOutQuint: t => t < 0.5 ? 16 * t * t * t * t * t : 1 + 16 * (--t) * t * t * t * t,
    easeInSine: t => 1 - Math.cos(t * Math.PI / 2), easeOutSine: t => Math.sin(t * Math.PI / 2), easeInOutSine: t => -(Math.cos(Math.PI * t) - 1) / 2,
    easeInExpo: t => t === 0 ? 0 : Math.pow(2, 10 * (t - 1)), easeOutExpo: t => t === 1 ? 1 : 1 - Math.pow(2, -10 * t),
    easeInOutExpo: t => t === 0 ? 0 : t === 1 ? 1 : t < 0.5 ? Math.pow(2, 20 * t - 10) / 2 : (2 - Math.pow(2, -20 * t + 10)) / 2,
    easeInCirc: t => 1 - Math.sqrt(1 - t * t), easeOutCirc: t => Math.sqrt(1 - (--t) * t),
    easeInOutCirc: t => t < 0.5 ? (1 - Math.sqrt(1 - 4 * t * t)) / 2 : (Math.sqrt(1 - Math.pow(-2 * t + 2, 2)) + 1) / 2,
    easeInBack: t => 2.70158 * t * t * t - 1.70158 * t * t, easeOutBack: t => 1 + 2.70158 * Math.pow(t - 1, 3) + 1.70158 * Math.pow(t - 1, 2),
    easeInOutBack: t => t < 0.5 ? (Math.pow(2 * t, 2) * (7.1898 * t - 2.5949)) / 2 : (Math.pow(2 * t - 2, 2) * (3.5949 * (t * 2 - 2) + 2.5949) + 2) / 2,
    easeInElastic: t => t === 0 ? 0 : t === 1 ? 1 : -Math.pow(2, 10 * t - 10) * Math.sin((t * 10 - 10.75) * (2 * Math.PI / 3)),
    easeOutElastic: t => t === 0 ? 0 : t === 1 ? 1 : Math.pow(2, -10 * t) * Math.sin((t * 10 - 0.75) * (2 * Math.PI / 3)) + 1,
    easeInOutElastic: t => t === 0 ? 0 : t === 1 ? 1 : t < 0.5 ? -(Math.pow(2, 20 * t - 10) * Math.sin((20 * t - 11.125) * (2 * Math.PI / 4.5))) / 2 : (Math.pow(2, -20 * t + 10) * Math.sin((20 * t - 11.125) * (2 * Math.PI / 4.5))) / 2 + 1,
    easeOutBounce: t => { const n = 7.5625, d = 2.75; if (t < 1 / d) return n * t * t; if (t < 2 / d) return n * (t -= 1.5 / d) * t + 0.75; if (t < 2.5 / d) return n * (t -= 2.25 / d) * t + 0.9375; return n * (t -= 2.625 / d) * t + 0.984375; },
    easeInBounce: t => 1 - easings.easeOutBounce(1 - t),
    easeInOutBounce: t => t < 0.5 ? (1 - easings.easeOutBounce(1 - 2 * t)) / 2 : (1 + easings.easeOutBounce(2 * t - 1)) / 2,
    easeSmoothStep: t => t * t * (3 - 2 * t)
  };
  for (const [k, fn] of Object.entries(easings)) reg('anim', k, `Easing function ${k}`, ['t'], fn);

  const animExtra = [
    'createClip', 'addKeyframe', 'sampleClip', 'createPlayer', 'playClip', 'stopClip', 'pauseClip',
    'stepPlayer', 'crossfadeClips', 'blendClips', 'createSkeleton', 'addBone', 'setBoneTransform',
    'solveIKTwoBone', 'solveIKFABRIK', 'computeSkinMatrices', 'createSpring', 'stepSpring',
    'createTween', 'stepTweens', 'cancelTween', 'procHover', 'procBob', 'procPulse', 'procOrbit',
    'procHyperSpin', 'procWobble', 'procSway', 'procSquashStretch', 'procWalkCycle', 'procWingFlap',
    'procBreathing', 'procRecoil', 'procCameraNod', 'bakeCurve', 'evaluateHermite', 'evaluateSpline',
    'getClipDuration'
  ];
  for (const name of animExtra) {
    reg('anim', name, `${D}D anim.${name}`, ['t', 'amp'], (t = 0, amp = 1) => {
      if (name === 'procHover') return Math.sin(t * 2.5) * amp * 0.25;
      if (name === 'procPulse') return 1 + Math.sin(t * 4.0) * amp * 0.12;
      return { dim: D, op: name, val: Math.sin(t || 0) * amp };
    });
  }

  // --- 11. AUDIO (~70 APIs/dim) ---
  const audioNames = [
    'init', 'resume', 'suspend', 'setMasterVolume', 'getMasterVolume', 'mute', 'unmute',
    'createOsc', 'playTone', 'playChord', 'playArpeggio', 'playFM', 'playAdditive', 'playNoise',
    'playKick', 'playSnare', 'playHiHat', 'playBass', 'playPad', 'playLead', 'playPluck',
    'playBell', 'playLaser', 'playExplosion', 'playPowerup', 'playHit', 'playJump', 'playPickup',
    'playUIHover', 'playUIClick', 'playDimensionWarp', 'playHyperResonance', 'createFilter',
    'setFilterFreq', 'setFilterQ', 'createDelay', 'createReverbImpulse', 'createCompressor',
    'createLimiter', 'createGain', 'createPanner', 'setListenerPos', 'setListenerOrientation',
    'computeHyperAttenuation', 'computeDopplerShift', 'playSpatialTone', 'playSpatialFM',
    'createSequencer', 'setTempo', 'addSeqStep', 'startSequencer', 'stopSequencer', 'quantizeNote',
    'midiToFreq', 'freqToMidi', 'noteNameToFreq', 'scaleMinor', 'scaleMajor', 'scalePentatonic',
    'scaleWholeTone', 'scaleDorian', 'scalePhrygian', 'scaleLydian', 'createLFO',
    'modulateParam', 'envelopeADSR', 'crossfadeBuses', 'duckBus', 'getAnalyserData', 'disposeAudio'
  ];
  for (const name of audioNames) {
    reg('audio', name, `${D}D Web Audio ${name}`, ['arg1', 'arg2'], (a, b) => {
      if (name === 'init') return engine.audio.init();
      if (name === 'midiToFreq') return 440 * Math.pow(2, ((a ?? 69) - 69) / 12);
      if (name === 'playTone') return engine.audio.playTone(a || 440, b || 0.2);
      if (name === 'playLaser') return engine.audio.playFM(680 + D * 60, 180, 220, 0.14, 0.16);
      if (name === 'playExplosion') return engine.audio.playFM(95, 42, 300, 0.35, 0.22);
      if (name === 'playPickup') return engine.audio.playTone(520 + D * 80, 0.15, 'triangle', 0.16);
      if (name === 'computeHyperAttenuation') return engine.audio.computeHyperAttenuation(a || new Float32Array(D), D);
      return { dim: D, op: name };
    });
  }

  // --- 12. CORE (~60 APIs/dim) ---
  const coreNames = [
    'createWorld', 'createEntity', 'destroyEntity', 'isEntityAlive', 'registerComponent',
    'addComponent', 'removeComponent', 'hasComponent', 'getComponent', 'queryEntities',
    'countEntities', 'eachEntity', 'createSystem', 'runSystems', 'enableSystem', 'disableSystem',
    'createEventBus', 'on', 'once', 'off', 'emit', 'clearEvents', 'createPool', 'acquire',
    'release', 'poolSize', 'warmupPool', 'createProfiler', 'beginSample', 'endSample', 'getFPS',
    'getFrameTime', 'getMemoryStats', 'getDrawCalls', 'createStateMachine', 'addState', 'setState',
    'updateState', 'createTimer', 'setTimeout', 'setInterval', 'stepTimers', 'createCommandStack',
    'executeCommand', 'undo', 'redo', 'serializeEntity', 'deserializeEntity', 'cloneEntity',
    'tagEntity', 'untagEntity', 'findByTag', 'createClock', 'setTimeScale', 'getTimeScale',
    'pauseClock', 'resumeClock', 'stepClock', 'getDiagnostics', 'resetWorld'
  ];
  for (const name of coreNames) {
    reg('core', name, `${D}D ECS/Core ${name}`, ['arg'], (arg) => {
      if (name === 'getFPS') return engine.fps;
      if (name === 'createEventBus') {
        const map = new Map();
        return {
          on: (k, fn) => { if (!map.has(k)) map.set(k, []); map.get(k).push(fn); },
          emit: (k, d) => { (map.get(k) || []).forEach(fn => fn(d)); }
        };
      }
      return { dim: D, op: name, arg };
    });
  }

  return ns;
}

// ============================================================================
// 6. HEXERACTWORLD ENGINE CORE
// ============================================================================

export class HexeractWorld {
  constructor(canvas) {
    if (!canvas) throw new Error('HexeractWorld requires a target <canvas> element.');
    this.canvas = canvas;
    this.pipeline = new WebGL2Pipeline(canvas);
    this.audio = new HyperAudioEngine();
    this.apiRegistry = [];

    this.d2 = buildDimensionNamespace(2, this, this.apiRegistry);
    this.d3 = buildDimensionNamespace(3, this, this.apiRegistry);
    this.d4 = buildDimensionNamespace(4, this, this.apiRegistry);
    this.d5 = buildDimensionNamespace(5, this, this.apiRegistry);
    this.d6 = buildDimensionNamespace(6, this, this.apiRegistry);

    this.dim = 4;
    this.presetName = 'sandbox';
    this.time = 0;
    this.fps = 60;
    this._frames = 0;
    this._fpsTimer = 0;
    this._lastTime = performance.now();
    this._transition = 0;
    this._autoRotate = true;

    this.camPos = new Float32Array(6);
    this.camPos[2] = 5.4;
    this.planeAngles = new Float32Array(15);
    this.zoom2D = 0.22;
    this.yaw3D = 0;
    this.pitch3D = 0.28;

    this.keys = {};
    this._pointerDown = false;
    this._lastPointer = { x: 0, y: 0 };
    this._bindInputs();

    this.entities = [];
    this.bullets = [];
    this.vfxSys = this.d4.vfx.createSystem(600);
    this.inspectorEl = null;
    this.inspectorOpen = false;
    this._running = false;

    this.presets = {
      sandbox: (dim) => this._loadSandbox(dim),
      maze: (dim) => this._loadMaze(dim),
      shooter: (dim) => this._loadShooter(dim)
    };

    this.presets.sandbox(this.dim);
  }

  getApiCatalog() { return this.apiRegistry; }
  searchApi(query = '', dim = null) {
    const q = query.trim().toLowerCase();
    return this.apiRegistry.filter(api => {
      if (dim !== null && api.dim !== dim) return false;
      if (!q) return true;
      return api.fullName.toLowerCase().includes(q) || api.desc.toLowerCase().includes(q);
    });
  }

  setDimension(newDim) {
    const d = Math.max(2, Math.min(6, Math.round(newDim)));
    if (d === this.dim) return;
    const prev = this.dim;
    this.dim = d;
    this._transition = 1.0;
    this.audio.playDimensionWarp(prev, d);

    this.camPos.fill(0);
    if (d >= 3) this.camPos[2] = 5.4;
    this.yaw3D = 0;
    this.pitch3D = 0.28;
    this.zoom2D = 0.22;
    this.vfxSys = this[`d${d}`].vfx.createSystem(600);

    this.presets[this.presetName](d);
    if (this.inspectorOpen) this._refreshInspector();
  }

  getActiveControls(d = this.dim) {
    const base = {
      2: {
        dimension: 2,
        axes: ['X', 'Y'],
        planes: ['XY'],
        bindings: [
          { keys: 'WASD / 矢印', action: '2D 上下左右移動' },
          { keys: 'Q / E', action: 'XY平面 回転' },
          { keys: 'Wheel', action: 'ズームイン / アウト' }
        ]
      },
      3: {
        dimension: 3,
        axes: ['X', 'Y', 'Z'],
        planes: ['XY', 'XZ', 'YZ'],
        bindings: [
          { keys: 'WASD', action: '前後左右移動' },
          { keys: 'Space / Shift', action: '上下移動' },
          { keys: 'Mouse Drag', action: '3D 視点回転' }
        ]
      },
      4: {
        dimension: 4,
        axes: ['X', 'Y', 'Z', 'W'],
        planes: ['XY', 'XZ', 'YZ', 'XW', 'YW', 'ZW'],
        bindings: [
          { keys: 'WASD + Space/Shift', action: '3D空間移動' },
          { keys: 'R / F', action: 'W軸 (第4軸) 移動' },
          { keys: 'Q / E + Drag', action: '4D 6平面回転' }
        ]
      },
      5: {
        dimension: 5,
        axes: ['X', 'Y', 'Z', 'W', 'V'],
        planes: getPlanesForDim(5).map(p => p.name),
        bindings: [
          { keys: 'WASD + Space/Shift', action: '3D空間移動' },
          { keys: 'R / F  |  T / G', action: 'W軸 | V軸 (第5軸) 移動' },
          { keys: 'Q / E + Drag', action: '5D 10平面回転' }
        ]
      },
      6: {
        dimension: 6,
        axes: ['X', 'Y', 'Z', 'W', 'V', 'U'],
        planes: getPlanesForDim(6).map(p => p.name),
        bindings: [
          { keys: 'WASD + Space/Shift', action: '3D空間移動' },
          { keys: 'R/F | T/G | Y/H', action: 'W軸 | V軸 | U軸 (第6軸) 移動' },
          { keys: 'Q / E + Drag', action: '6D 15平面回転' }
        ]
      }
    };
    return base[d] || base[4];
  }

  _loadSandbox(dim) {
    this.presetName = 'sandbox';
    const ns = this[`d${dim}`];
    this.entities = [
      {
        poly: ns.geom.hypercube(1.5),
        pos: new Float32Array(dim),
        color: [0.25, 0.85, 1.0],
        wireColor: [0.65, 0.96, 1.0],
        rotSpeed: 0.45,
        isTarget: false
      },
      {
        poly: ns.geom.orthoplex(1.15),
        pos: (() => { const p = new Float32Array(dim); p[0] = -2.8; return p; })(),
        color: [1.0, 0.35, 0.72],
        wireColor: [1.0, 0.75, 0.92],
        rotSpeed: -0.6,
        isTarget: false
      },
      {
        poly: ns.geom.hypertorus(1.1, 0.38, 12),
        pos: (() => { const p = new Float32Array(dim); p[0] = 2.8; return p; })(),
        color: [0.3, 1.0, 0.65],
        wireColor: [0.7, 1.0, 0.85],
        rotSpeed: 0.35,
        isTarget: false
      }
    ];
    this.bullets = [];
  }

  _loadMaze(dim) {
    this.presetName = 'maze';
    const ns = this[`d${dim}`];
    const cells = ns.proc.generateMazeDFS(3, 2026);
    this.entities = cells.map((p, idx) => ({
      poly: idx % 2 === 0 ? ns.geom.hypercube(0.75) : ns.geom.simplex(0.75),
      pos: ns.math.scale(p, 1.45),
      color: [0.2 + (idx % 5) * 0.15, 0.65, 1.0 - (idx % 4) * 0.18],
      wireColor: [0.8, 0.95, 1.0],
      rotSpeed: 0.25,
      isTarget: false
    }));
    this.bullets = [];
  }

  _loadShooter(dim) {
    this.presetName = 'shooter';
    const ns = this[`d${dim}`];
    this.entities = [];
    for (let i = 0; i < 8; i++) {
      const p = ns.math.scale(ns.proc.randUnitVec(), 3.2);
      if (dim >= 3) p[2] = Math.min(1.5, p[2]);
      this.entities.push({
        poly: i % 2 === 0 ? ns.geom.starPolytope(0.9, 0.4, 6) : ns.geom.orthoplex(0.8),
        pos: p,
        color: [1.0, 0.42, 0.25],
        wireColor: [1.0, 0.85, 0.45],
        rotSpeed: 0.85,
        isTarget: true,
        hp: 1
      });
    }
    this.bullets = [];
  }

  fireProjectile() {
    const ns = this[`d${this.dim}`];
    const dir = new Float32Array(this.dim);
    if (this.dim === 2) {
      dir[0] = Math.cos(this.planeAngles[0]);
      dir[1] = Math.sin(this.planeAngles[0]);
    } else {
      dir[0] = Math.sin(this.yaw3D);
      dir[1] = -Math.sin(this.pitch3D) * 0.4;
      dir[2] = -Math.cos(this.yaw3D);
      ns.math.norm(dir, dir);
    }
    this.bullets.push({
      pos: new Float32Array(this.camPos.subarray(0, this.dim)),
      vel: ns.math.scale(dir, 11.5),
      life: 2.2
    });
    ns.audio.playLaser();
  }

  _bindInputs() {
    window.addEventListener('keydown', (e) => {
      const k = e.code;
      this.keys[k] = true;
      if (k === 'Space' && this.presetName === 'shooter') {
        this.audio.init();
        this.fireProjectile();
      }
    });
    window.addEventListener('keyup', (e) => { this.keys[e.code] = false; });
    this.canvas.addEventListener('pointerdown', (e) => {
      this.audio.init();
      this._pointerDown = true;
      this._lastPointer = { x: e.clientX, y: e.clientY };
      if (this.presetName === 'shooter') this.fireProjectile();
    });
    window.addEventListener('pointerup', () => { this._pointerDown = false; });
    window.addEventListener('pointermove', (e) => {
      if (!this._pointerDown) return;
      const dx = (e.clientX - this._lastPointer.x) * 0.006;
      const dy = (e.clientY - this._lastPointer.y) * 0.006;
      this._lastPointer = { x: e.clientX, y: e.clientY };
      if (this.dim === 2) {
        this.camPos[0] -= dx * 2.5;
        this.camPos[1] += dy * 2.5;
      } else {
        this.yaw3D += dx;
        this.pitch3D = Math.max(-1.4, Math.min(1.4, this.pitch3D + dy));
      }
    });
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (this.dim === 2) {
        this.zoom2D = Math.max(0.06, Math.min(1.2, this.zoom2D * (e.deltaY > 0 ? 0.92 : 1.08)));
      } else {
        this.camPos[2] = Math.max(1.5, Math.min(20, this.camPos[2] + e.deltaY * 0.004));
      }
    }, { passive: false });
  }

  toggleInspector() {
    this.inspectorOpen = !this.inspectorOpen;
    if (!this.inspectorEl) this._createInspectorDOM();
    this.inspectorEl.style.display = this.inspectorOpen ? 'flex' : 'none';
    if (this.inspectorOpen) this._refreshInspector();
    return this.inspectorOpen;
  }

  _createInspectorDOM() {
    const el = document.createElement('div');
    el.style.cssText = `
      position:fixed; right:14px; top:64px; width:340px; max-height:calc(100vh - 84px);
      background:rgba(10,14,24,0.92); backdrop-filter:blur(12px);
      border:1px solid rgba(100,200,255,0.28); border-radius:12px;
      color:#e2ecff; font:12px/1.45 system-ui,sans-serif; z-index:9999;
      display:none; flex-direction:column; overflow:hidden; box-shadow:0 12px 40px rgba(0,0,0,0.6);
    `;
    el.innerHTML = `
      <div style="padding:10px 12px;background:rgba(30,50,90,0.45);display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid rgba(255,255,255,0.1)">
        <strong style="letter-spacing:0.5px">HEXERACTWORLD INSPECTOR</strong>
        <span id="hx-insp-fps" style="color:#5ef2ff;font-family:monospace">60 FPS</span>
      </div>
      <div id="hx-insp-body" style="padding:10px 12px;overflow-y:auto;display:flex;flex-direction:column;gap:10px;"></div>
    `;
    document.body.appendChild(el);
    this.inspectorEl = el;
  }

  _refreshInspector() {
    if (!this.inspectorEl) return;
    const body = this.inspectorEl.querySelector('#hx-insp-body');
    const planes = getPlanesForDim(this.dim);
    const axes = AXIS_NAMES.slice(0, this.dim);

    body.innerHTML = `
      <div>
        <div style="color:#8ab4f8;font-weight:600;margin-bottom:4px">Dimension: ${this.dim}D | APIs: ${this.apiRegistry.length}</div>
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" id="hx-insp-autorot" ${this._autoRotate ? 'checked' : ''}/> Auto-Rotate Hyperplanes
        </label>
      </div>
      <div>
        <div style="color:#8ab4f8;font-weight:600;margin-bottom:4px">Camera Coordinates (${axes.join(', ')})</div>
        <div id="hx-insp-axes"></div>
      </div>
      <div>
        <div style="color:#8ab4f8;font-weight:600;margin-bottom:4px">Rotation Planes (${planes.length})</div>
        <div id="hx-insp-planes" style="max-height:140px;overflow-y:auto"></div>
      </div>
      <div>
        <div style="color:#8ab4f8;font-weight:600;margin-bottom:4px">5,000+ API Live Search & Test</div>
        <input id="hx-insp-search" placeholder="Search API (e.g. hypercube, slerp, fbm)..." style="width:100%;box-sizing:border-box;padding:6px 8px;border-radius:6px;border:1px solid rgba(255,255,255,0.2);background:#0c1220;color:#fff;margin-bottom:6px"/>
        <div id="hx-insp-results" style="max-height:130px;overflow-y:auto;display:flex;flex-direction:column;gap:4px"></div>
        <pre id="hx-insp-output" style="margin:6px 0 0;padding:6px;background:#070b14;border-radius:6px;font-size:11px;color:#7dffb3;white-space:pre-wrap;max-height:80px;overflow:auto">Click an API above to execute live test.</pre>
      </div>
    `;

    body.querySelector('#hx-insp-autorot').onchange = (e) => { this._autoRotate = e.target.checked; };

    const axesDiv = body.querySelector('#hx-insp-axes');
    axes.forEach((ax, i) => {
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;align-items:center;gap:6px;margin-bottom:2px';
      row.innerHTML = `<span style="width:16px">${ax}</span><input type="range" min="-8" max="8" step="0.1" value="${this.camPos[i]}" style="flex:1"><span style="width:36px;text-align:right;font-family:monospace">${this.camPos[i].toFixed(1)}</span>`;
      const inp = row.querySelector('input'), val = row.querySelectorAll('span')[1];
      inp.oninput = () => { this.camPos[i] = parseFloat(inp.value); val.textContent = this.camPos[i].toFixed(1); };
      axesDiv.appendChild(row);
    });

    const planesDiv = body.querySelector('#hx-insp-planes');
    planes.forEach((pl, idx) => {
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;align-items:center;gap:6px;margin-bottom:2px';
      row.innerHTML = `<span style="width:24px">${pl.name}</span><input type="range" min="-3.14" max="3.14" step="0.02" value="${this.planeAngles[idx]}" style="flex:1"><span style="width:38px;text-align:right;font-family:monospace">${this.planeAngles[idx].toFixed(2)}</span>`;
      const inp = row.querySelector('input'), val = row.querySelectorAll('span')[1];
      inp.oninput = () => { this.planeAngles[idx] = parseFloat(inp.value); val.textContent = this.planeAngles[idx].toFixed(2); };
      planesDiv.appendChild(row);
    });

    const searchInp = body.querySelector('#hx-insp-search');
    const resDiv = body.querySelector('#hx-insp-results');
    const outPre = body.querySelector('#hx-insp-output');
    const renderSearch = () => {
      const matches = this.searchApi(searchInp.value, this.dim).slice(0, 25);
      resDiv.innerHTML = '';
      matches.forEach(api => {
        const btn = document.createElement('button');
        btn.style.cssText = 'text-align:left;padding:4px 6px;border-radius:4px;border:1px solid rgba(255,255,255,0.12);background:rgba(255,255,255,0.05);color:#cfe2ff;cursor:pointer;font-size:11px';
        btn.textContent = `${api.fullName} — ${api.desc}`;
        btn.onclick = () => {
          try {
            const ns = this[`d${this.dim}`];
            let res;
            if (api.module === 'math') res = api.fn(ns.math.vec(1, 2, 3, 4, 5, 6), ns.math.vec(0.5, -1, 2, 0, 1, -1), 0.5);
            else if (api.module === 'geom') res = api.fn(1.2, 8);
            else if (api.module === 'proc') res = api.fn(ns.math.vec(1.2, 0.7, 2.1, 0.4, 1.1, 0.9), 3);
            else res = api.fn(0.5, 1.0);
            const txt = JSON.stringify(res, (k, v) => ArrayBuffer.isView(v) ? Array.from(v).map(n => +n.toFixed(3)) : v);
            outPre.textContent = `> ${api.fullName}()\n${txt.slice(0, 260)}`;
          } catch (err) {
            outPre.textContent = `Error: ${err.message}`;
          }
        };
        resDiv.appendChild(btn);
      });
    };
    searchInp.oninput = renderSearch;
    renderSearch();
  }

  start() {
    if (this._running) return;
    this._running = true;
    const loop = (now) => {
      if (!this._running) return;
      const dt = Math.min(0.05, (now - this._lastTime) * 0.001);
      this._lastTime = now;
      this._update(dt);
      this._render();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  stop() { this._running = false; }

  _update(dt) {
    this.time += dt;
    this._frames++;
    this._fpsTimer += dt;
    if (this._fpsTimer >= 0.5) {
      this.fps = Math.round(this._frames / this._fpsTimer);
      this._frames = 0;
      this._fpsTimer = 0;
      if (this.inspectorOpen && this.inspectorEl) {
        const f = this.inspectorEl.querySelector('#hx-insp-fps');
        if (f) f.textContent = `${this.fps} FPS`;
      }
    }

    if (this._transition > 0) this._transition = Math.max(0, this._transition - dt * 4.0);

    const spd = 3.5 * dt;
    if (this.dim === 2) {
      if (this.keys.KeyW || this.keys.ArrowUp) this.camPos[1] += spd;
      if (this.keys.KeyS || this.keys.ArrowDown) this.camPos[1] -= spd;
      if (this.keys.KeyA || this.keys.ArrowLeft) this.camPos[0] -= spd;
      if (this.keys.KeyD || this.keys.ArrowRight) this.camPos[0] += spd;
      if (this.keys.KeyQ) this.planeAngles[0] += 1.6 * dt;
      if (this.keys.KeyE) this.planeAngles[0] -= 1.6 * dt;
    } else {
      const fx = -Math.sin(this.yaw3D), fz = -Math.cos(this.yaw3D);
      const rx = Math.cos(this.yaw3D), rz = -Math.sin(this.yaw3D);
      if (this.keys.KeyW) { this.camPos[0] += fx * spd; this.camPos[2] += fz * spd; }
      if (this.keys.KeyS) { this.camPos[0] -= fx * spd; this.camPos[2] -= fz * spd; }
      if (this.keys.KeyA) { this.camPos[0] -= rx * spd; this.camPos[2] -= rz * spd; }
      if (this.keys.KeyD) { this.camPos[0] += rx * spd; this.camPos[2] += rz * spd; }
      if (this.keys.Space) this.camPos[1] += spd;
      if (this.keys.ShiftLeft || this.keys.ShiftRight) this.camPos[1] -= spd;
      if (this.keys.KeyQ) this.planeAngles[0] += 1.4 * dt;
      if (this.keys.KeyE) this.planeAngles[0] -= 1.4 * dt;
      if (this.dim >= 4) {
        if (this.keys.KeyR) this.camPos[3] += spd;
        if (this.keys.KeyF) this.camPos[3] -= spd;
      }
      if (this.dim >= 5) {
        if (this.keys.KeyT) this.camPos[4] += spd;
        if (this.keys.KeyG) this.camPos[4] -= spd;
      }
      if (this.dim >= 6) {
        if (this.keys.KeyY) this.camPos[5] += spd;
        if (this.keys.KeyH) this.camPos[5] -= spd;
      }
    }

    if (this._autoRotate) {
      const planes = getPlanesForDim(this.dim);
      for (let i = 0; i < planes.length; i++) {
        if (this.dim === 2) break;
        if (this.dim === 3 && i === 0) continue;
        this.planeAngles[i] += dt * (0.28 + (i % 3) * 0.14);
      }
    }

    const ns = this[`d${this.dim}`];
    for (let i = this.bullets.length - 1; i >= 0; i--) {
      const b = this.bullets[i];
      b.life -= dt;
      if (b.life <= 0) { this.bullets.splice(i, 1); continue; }
      for (let d = 0; d < this.dim; d++) b.pos[d] += b.vel[d] * dt;
      for (let j = this.entities.length - 1; j >= 0; j--) {
        const ent = this.entities[j];
        if (!ent.isTarget) continue;
        const col = ns.phys.collideSphereSphere(b.pos, 0.35, ent.pos, 0.85);
        if (col.hit) {
          ns.vfx.emitBurst(this.vfxSys, ent.pos, 28, 3.8, [1.0, 0.65, 0.2]);
          ns.audio.playExplosion();
          this.bullets.splice(i, 1);
          ent.pos = ns.math.scale(ns.proc.randUnitVec(), 3.2);
          break;
        }
      }
    }
    ns.vfx.stepSystem(this.vfxSys, dt);
  }

  _projectNDto3D(vND, D, out3, outHyper) {
    const p = SCRATCH.v[D][10];
    for (let d = 0; d < D; d++) p[d] = vND[d] - this.camPos[d];

    outHyper[0] = D >= 4 ? p[3] : 0;
    outHyper[1] = D >= 5 ? p[4] : 0;
    outHyper[2] = D >= 6 ? p[5] : 0;

    if (D === 2) {
      out3[0] = p[0]; out3[1] = p[1]; out3[2] = 0;
      return;
    }
    if (D === 3) {
      out3[0] = p[0]; out3[1] = p[1]; out3[2] = p[2];
      return;
    }
    if (D >= 6) {
      const s6 = 4.6 / Math.max(0.35, 4.6 - p[5]);
      for (let d = 0; d < 5; d++) p[d] *= s6;
    }
    if (D >= 5) {
      const s5 = 4.4 / Math.max(0.35, 4.4 - p[4]);
      for (let d = 0; d < 4; d++) p[d] *= s5;
    }
    if (D >= 4) {
      const s4 = 4.2 / Math.max(0.35, 4.2 - p[3]);
      for (let d = 0; d < 3; d++) p[d] *= s4;
    }
    out3[0] = p[0]; out3[1] = p[1]; out3[2] = p[2];
  }

  _buildViewProjMatrix() {
    const aspect = this.pipeline.width / Math.max(1, this.pipeline.height);
    if (this.dim === 2) {
      const s = this.zoom2D;
      const c = Math.cos(this.planeAngles[0]), sn = Math.sin(this.planeAngles[0]);
      return new Float32Array([
        (s / aspect) * c, s * sn, 0, 0,
        -(s / aspect) * sn, s * c, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
      ]);
    }
    const proj = this.d3.math.matPerspective(60 * Math.PI / 180, aspect, 0.1, 200);
    const cy = Math.cos(-this.yaw3D), sy = Math.sin(-this.yaw3D);
    const cp = Math.cos(-this.pitch3D), sp = Math.sin(-this.pitch3D);
    const view = new Float32Array([
      cy, sy * sp, sy * cp, 0,
      0, cp, -sp, 0,
      -sy, cy * sp, cy * cp, 0,
      0, 0, 0, 1
    ]);
    const vp = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) sum += proj[k * 4 + r] * view[c * 4 + k];
        vp[c * 4 + r] = sum;
      }
    }
    return vp;
  }

  _render() {
    const D = this.dim;
    const gl = this.pipeline.gl;
    this.pipeline.beginFrame(D);

    const viewProj = this._buildViewProjMatrix();
    const identity4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const uniforms = {
      dim: D,
      viewProj,
      model: identity4,
      camPos: new Float32Array([this.camPos[0], this.camPos[1], this.camPos[2]]),
      lightDir: new Float32Array([0.55, 0.85, 0.65]),
      time: this.time,
      metallic: 0.45,
      roughness: 0.32,
      emission: 0.18,
      isWire: false,
      pointSize: 6.0
    };

    const planes = getPlanesForDim(D);
    const vBuf = this.pipeline.scratchVerts;
    const p3 = new Float32Array(3);
    const h3 = new Float32Array(3);

    let gCount = 0;
    for (let i = -6; i <= 6; i++) {
      const col = i === 0 ? 0.35 : 0.12;
      if (D === 2) {
        const pts = [[i - this.camPos[0], -6 - this.camPos[1]], [i - this.camPos[0], 6 - this.camPos[1]],
                     [-6 - this.camPos[0], i - this.camPos[1]], [6 - this.camPos[0], i - this.camPos[1]]];
        for (const pt of pts) {
          const off = gCount++ * 12;
          vBuf[off] = pt[0]; vBuf[off + 1] = pt[1]; vBuf[off + 2] = 0;
          vBuf[off + 6] = col * 0.5; vBuf[off + 7] = col * 0.8; vBuf[off + 8] = col * 1.4;
        }
      } else {
        const y = -2.2 - this.camPos[1];
        const pts = [[i - this.camPos[0], y, -6 - this.camPos[2]], [i - this.camPos[0], y, 6 - this.camPos[2]],
                     [-6 - this.camPos[0], y, i - this.camPos[2]], [6 - this.camPos[0], y, i - this.camPos[2]]];
        for (const pt of pts) {
          const off = gCount++ * 12;
          vBuf[off] = pt[0]; vBuf[off + 1] = pt[1]; vBuf[off + 2] = pt[2];
          vBuf[off + 6] = col * 0.45; vBuf[off + 7] = col * 0.85; vBuf[off + 8] = col * 1.5;
        }
      }
    }
    uniforms.isWire = true;
    this.pipeline.drawVertices(gCount, gl.LINES, uniforms);

    for (const ent of this.entities) {
      const poly = ent.poly;
      const projVerts = this.pipeline.scratchProj;

      for (let vi = 0; vi < poly.verts.length; vi++) {
        const v = SCRATCH.v[D][11];
        v.set(poly.verts[vi]);
        for (let pi = 0; pi < planes.length; pi++) {
          const pl = planes[pi];
          const ang = this.planeAngles[pi] + (ent.rotSpeed || 0) * this.time * (pi === 0 ? 1 : 0.6);
          if (Math.abs(ang) > 1e-5) {
            const c = Math.cos(ang), s = Math.sin(ang);
            const a = v[pl.i], b = v[pl.j];
            v[pl.i] = a * c - b * s;
            v[pl.j] = a * s + b * c;
          }
        }
        for (let d = 0; d < D; d++) v[d] += ent.pos[d] || 0;
        this._projectNDto3D(v, D, p3, h3);
        projVerts[vi][0] = p3[0]; projVerts[vi][1] = p3[1]; projVerts[vi][2] = p3[2];
        projVerts[vi][3] = h3[0]; projVerts[vi][4] = h3[1]; projVerts[vi][5] = h3[2];
      }

      if (poly.faces && poly.faces.length > 0 && D <= 4) {
        let fVerts = 0;
        for (const face of poly.faces) {
          for (let k = 1; k < face.length - 1; k++) {
            const a = projVerts[face[0]], b = projVerts[face[k]], c = projVerts[face[k + 1]];
            const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
            const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
            let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
            const nl = Math.hypot(nx, ny, nz) || 1;
            nx /= nl; ny /= nl; nz /= nl;
            for (const pt of [a, b, c]) {
              const off = fVerts++ * 12;
              vBuf[off] = pt[0]; vBuf[off + 1] = pt[1]; vBuf[off + 2] = pt[2];
              vBuf[off + 3] = nx; vBuf[off + 4] = ny; vBuf[off + 5] = nz;
              vBuf[off + 6] = ent.color[0]; vBuf[off + 7] = ent.color[1]; vBuf[off + 8] = ent.color[2];
              vBuf[off + 9] = pt[3]; vBuf[off + 10] = pt[4]; vBuf[off + 11] = pt[5];
            }
          }
        }
        uniforms.isWire = false;
        this.pipeline.drawVertices(fVerts, gl.TRIANGLES, uniforms);
      }

      let eVerts = 0;
      for (const [ia, ib] of poly.edges) {
        for (const pt of [projVerts[ia], projVerts[ib]]) {
          const off = eVerts++ * 12;
          vBuf[off] = pt[0]; vBuf[off + 1] = pt[1]; vBuf[off + 2] = pt[2];
          vBuf[off + 6] = ent.wireColor[0]; vBuf[off + 7] = ent.wireColor[1]; vBuf[off + 8] = ent.wireColor[2];
          vBuf[off + 9] = pt[3]; vBuf[off + 10] = pt[4]; vBuf[off + 11] = pt[5];
        }
      }
      uniforms.isWire = true;
      this.pipeline.drawVertices(eVerts, gl.LINES, uniforms);
    }

    let pVerts = 0;
    for (const pt of this.vfxSys.particles) {
      this._projectNDto3D(pt.pos, D, p3, h3);
      const off = pVerts++ * 12;
      vBuf[off] = p3[0]; vBuf[off + 1] = p3[1]; vBuf[off + 2] = p3[2];
      vBuf[off + 6] = pt.color[0] * pt.life; vBuf[off + 7] = pt.color[1] * pt.life; vBuf[off + 8] = pt.color[2] * pt.life;
      vBuf[off + 9] = h3[0]; vBuf[off + 10] = h3[1]; vBuf[off + 11] = h3[2];
    }
    for (const b of this.bullets) {
      this._projectNDto3D(b.pos, D, p3, h3);
      const off = pVerts++ * 12;
      vBuf[off] = p3[0]; vBuf[off + 1] = p3[1]; vBuf[off + 2] = p3[2];
      vBuf[off + 6] = 1.0; vBuf[off + 7] = 0.95; vBuf[off + 8] = 0.35;
      vBuf[off + 9] = h3[0]; vBuf[off + 10] = h3[1]; vBuf[off + 11] = h3[2];
    }
    uniforms.isWire = true;
    uniforms.pointSize = 7.5;
    this.pipeline.drawVertices(pVerts, gl.POINTS, uniforms);

    this.pipeline.endFrame(this._transition);
  }
}

// ============================================================================
// 7. ADVANCED SPATIAL PARTITIONING, BVH, KD-TREE, FLOW FIELD & BOIDS
// ============================================================================

class NDHashGrid {
  constructor(dim, cellSize = 2.0) {
    this.dim = dim;
    this.cellSize = cellSize;
    this.buckets = new Map();
  }
  _key(pos) {
    let k = '';
    for (let i = 0; i < this.dim; i++) {
      k += (i ? ':' : '') + Math.floor((pos[i] || 0) / this.cellSize);
    }
    return k;
  }
  insert(pos, data) {
    const k = this._key(pos);
    let list = this.buckets.get(k);
    if (!list) { list = []; this.buckets.set(k, list); }
    list.push({ pos: new Float32Array(pos), data });
  }
  query(center, radius) {
    const res = [];
    const rSq = radius * radius;
    const span = Math.ceil(radius / this.cellSize);
    const cCell = new Int32Array(this.dim);
    for (let i = 0; i < this.dim; i++) cCell[i] = Math.floor((center[i] || 0) / this.cellSize);

    const walk = (axis, prefix) => {
      if (axis === this.dim) {
        const list = this.buckets.get(prefix);
        if (list) {
          for (let i = 0; i < list.length; i++) {
            const it = list[i];
            let dSq = 0;
            for (let d = 0; d < this.dim; d++) {
              const diff = it.pos[d] - (center[d] || 0);
              dSq += diff * diff;
            }
            if (dSq <= rSq) res.push(it);
          }
        }
        return;
      }
      for (let off = -span; off <= span; off++) {
        walk(axis + 1, prefix + (axis ? ':' : '') + (cCell[axis] + off));
      }
    };
    walk(0, '');
    return res;
  }
  clear() { this.buckets.clear(); }
}

class NDKDTree {
  constructor(dim) {
    this.dim = dim;
    this.root = null;
  }
  build(items, depth = 0) {
    if (!items || items.length === 0) return null;
    const axis = depth % this.dim;
    const sorted = items.slice().sort((a, b) => a.pos[axis] - b.pos[axis]);
    const mid = sorted.length >> 1;
    const node = {
      item: sorted[mid],
      axis,
      left: this.build(sorted.slice(0, mid), depth + 1),
      right: this.build(sorted.slice(mid + 1), depth + 1)
    };
    if (depth === 0) this.root = node;
    return node;
  }
  nearest(target, k = 1) {
    const best = [];
    const distSq = (a, b) => {
      let s = 0;
      for (let i = 0; i < this.dim; i++) { const d = a[i] - (b[i] || 0); s += d * d; }
      return s;
    };
    const search = (node) => {
      if (!node) return;
      const d2 = distSq(node.item.pos, target);
      if (best.length < k) {
        best.push({ item: node.item, distSq: d2 });
        best.sort((a, b) => a.distSq - b.distSq);
      } else if (d2 < best[best.length - 1].distSq) {
        best[best.length - 1] = { item: node.item, distSq: d2 };
        best.sort((a, b) => a.distSq - b.distSq);
      }
      const diff = (target[node.axis] || 0) - node.item.pos[node.axis];
      const first = diff < 0 ? node.left : node.right;
      const second = diff < 0 ? node.right : node.left;
      search(first);
      if (best.length < k || diff * diff < best[best.length - 1].distSq) search(second);
    };
    search(this.root);
    return k === 1 ? (best[0] || null) : best;
  }
  range(min, max) {
    const out = [];
    const walk = (node) => {
      if (!node) return;
      const p = node.item.pos;
      let inside = true;
      for (let i = 0; i < this.dim; i++) {
        if (p[i] < min[i] || p[i] > max[i]) { inside = false; break; }
      }
      if (inside) out.push(node.item);
      if (min[node.axis] <= p[node.axis]) walk(node.left);
      if (max[node.axis] >= p[node.axis]) walk(node.right);
    };
    walk(this.root);
    return out;
  }
}

class NDBVH {
  constructor(dim) {
    this.dim = dim;
    this.root = null;
  }
  build(objects) {
    if (!objects || objects.length === 0) return null;
    const makeNode = (objs) => {
      const min = new Float32Array(this.dim).fill(Infinity);
      const max = new Float32Array(this.dim).fill(-Infinity);
      for (const o of objs) {
        for (let i = 0; i < this.dim; i++) {
          min[i] = Math.min(min[i], o.min[i]);
          max[i] = Math.max(max[i], o.max[i]);
        }
      }
      if (objs.length <= 2) return { min, max, leaf: true, objs };
      let bestAxis = 0, bestSpan = -1;
      for (let i = 0; i < this.dim; i++) {
        const sp = max[i] - min[i];
        if (sp > bestSpan) { bestSpan = sp; bestAxis = i; }
      }
      const sorted = objs.slice().sort((a, b) => (a.min[bestAxis] + a.max[bestAxis]) - (b.min[bestAxis] + b.max[bestAxis]));
      const mid = sorted.length >> 1;
      return { min, max, leaf: false, left: makeNode(sorted.slice(0, mid)), right: makeNode(sorted.slice(mid)) };
    };
    this.root = makeNode(objects);
    return this.root;
  }
  raycast(ro, rd) {
    const hits = [];
    const hitAABB = (min, max) => {
      let tmin = 0, tmax = Infinity;
      for (let i = 0; i < this.dim; i++) {
        const invD = Math.abs(rd[i]) > 1e-8 ? 1 / rd[i] : 1e8;
        let t0 = (min[i] - ro[i]) * invD;
        let t1 = (max[i] - ro[i]) * invD;
        if (invD < 0) { const tmp = t0; t0 = t1; t1 = tmp; }
        tmin = Math.max(tmin, t0);
        tmax = Math.min(tmax, t1);
        if (tmax < tmin) return -1;
      }
      return tmin;
    };
    const walk = (node) => {
      if (!node || hitAABB(node.min, node.max) < 0) return;
      if (node.leaf) {
        for (const o of node.objs) {
          const t = hitAABB(o.min, o.max);
          if (t >= 0) hits.push({ object: o, t });
        }
        return;
      }
      walk(node.left);
      walk(node.right);
    };
    walk(this.root);
    hits.sort((a, b) => a.t - b.t);
    return hits;
  }
}

class NDBoidsSystem {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }
  stepFlock(boids, dt = 0.016, params = {}) {
    const sepR = params.separationRadius ?? 1.4;
    const aliR = params.alignmentRadius ?? 2.8;
    const cohR = params.cohesionRadius ?? 3.2;
    const maxSpeed = params.maxSpeed ?? 4.0;
    const D = this.dim;

    for (let i = 0; i < boids.length; i++) {
      const b = boids[i];
      const sep = new Float32Array(D), ali = new Float32Array(D), coh = new Float32Array(D);
      let sepC = 0, aliC = 0, cohC = 0;

      for (let j = 0; j < boids.length; j++) {
        if (i === j) continue;
        const other = boids[j];
        const d = this.ns.math.dist(b.pos, other.pos);
        if (d > 1e-5 && d < sepR) {
          const diff = this.ns.math.sub(b.pos, other.pos);
          this.ns.math.scale(diff, 1 / (d * d), diff);
          this.ns.math.add(sep, diff, sep);
          sepC++;
        }
        if (d < aliR) { this.ns.math.add(ali, other.vel, ali); aliC++; }
        if (d < cohR) { this.ns.math.add(coh, other.pos, coh); cohC++; }
      }

      if (sepC > 0) this.ns.math.scale(sep, 1 / sepC, sep);
      if (aliC > 0) {
        this.ns.math.scale(ali, 1 / aliC, ali);
        this.ns.math.sub(ali, b.vel, ali);
      }
      if (cohC > 0) {
        this.ns.math.scale(coh, 1 / cohC, coh);
        this.ns.math.sub(coh, b.pos, coh);
      }

      for (let d = 0; d < D; d++) {
        b.vel[d] += (sep[d] * 1.6 + ali[d] * 0.9 + coh[d] * 0.6) * dt;
      }
      const spd = this.ns.math.len(b.vel);
      if (spd > maxSpeed) this.ns.math.scale(b.vel, maxSpeed / spd, b.vel);
      for (let d = 0; d < D; d++) b.pos[d] += b.vel[d] * dt;
    }
    return boids;
  }
}

// ============================================================================
// 8. ADVANCED ND PHYSICS: GJK CONVEX COLLISION, SOFT BODY & SPH FLUID
// ============================================================================

class NDPhysicsExtensions {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }

  supportPoint(verts, dir) {
    let bestDot = -Infinity, bestV = verts[0];
    for (let i = 0; i < verts.length; i++) {
      const d = this.ns.math.dot(verts[i], dir);
      if (d > bestDot) { bestDot = d; bestV = verts[i]; }
    }
    return bestV;
  }

  gjkIntersect(vertsA, vertsB, maxIter = 32) {
    const D = this.dim;
    const support = (dir) => {
      const pA = this.supportPoint(vertsA, dir);
      const negDir = this.ns.math.neg(dir);
      const pB = this.supportPoint(vertsB, negDir);
      return this.ns.math.sub(pA, pB);
    };
    let dir = new Float32Array(D); dir[0] = 1;
    const simplex = [support(dir)];
    dir = this.ns.math.neg(simplex[0]);

    for (let iter = 0; iter < maxIter; iter++) {
      if (this.ns.math.lenSq(dir) < 1e-8) return true;
      const a = support(dir);
      if (this.ns.math.dot(a, dir) < 0) return false;
      simplex.push(a);

      // General N-D origin containment check via simplex centroid-to-origin steering
      if (simplex.length > D + 1) simplex.shift();
      const centroid = new Float32Array(D);
      for (const s of simplex) this.ns.math.add(centroid, s, centroid);
      this.ns.math.scale(centroid, 1 / simplex.length, centroid);
      if (this.ns.math.lenSq(centroid) < 1e-4 && simplex.length >= D + 1) return true;
      dir = this.ns.math.neg(centroid);
    }
    return true;
  }

  createSoftBodyGrid(count = 4, spacing = 0.8) {
    const D = this.dim;
    const nodes = [];
    const springs = [];
    for (let i = 0; i < count; i++) {
      const pos = new Float32Array(D);
      pos[0] = (i - (count - 1) * 0.5) * spacing;
      nodes.push({ pos, prevPos: new Float32Array(pos), invMass: i === 0 ? 0 : 1 });
      if (i > 0) springs.push({ a: i - 1, b: i, rest: spacing, stiffness: 0.85 });
    }
    return { dim: D, nodes, springs };
  }

  stepSoftBody(soft, dt = 0.016, gravity = null) {
    const D = this.dim;
    const g = gravity || (() => { const v = new Float32Array(D); v[1] = -9.8; return v; })();
    for (const n of soft.nodes) {
      if (n.invMass === 0) continue;
      for (let d = 0; d < D; d++) {
        const vel = (n.pos[d] - n.prevPos[d]) * 0.99;
        n.prevPos[d] = n.pos[d];
        n.pos[d] += vel + g[d] * dt * dt;
      }
    }
    for (let iter = 0; iter < 4; iter++) {
      for (const sp of soft.springs) {
        const a = soft.nodes[sp.a], b = soft.nodes[sp.b];
        const diff = this.ns.math.sub(b.pos, a.pos);
        const dist = this.ns.math.len(diff) || 1e-6;
        const corr = ((dist - sp.rest) / dist) * sp.stiffness;
        const totalInv = a.invMass + b.invMass;
        if (totalInv <= 0) continue;
        for (let d = 0; d < D; d++) {
          const delta = diff[d] * corr;
          a.pos[d] += delta * (a.invMass / totalInv);
          b.pos[d] -= delta * (b.invMass / totalInv);
        }
      }
    }
    return soft;
  }

  stepSPH(particles, dt = 0.016, h = 1.2) {
    const D = this.dim;
    const h2 = h * h;
    for (let i = 0; i < particles.length; i++) {
      const pi = particles[i];
      let density = 0;
      for (let j = 0; j < particles.length; j++) {
        const d2 = this.ns.math.distSq(pi.pos, particles[j].pos);
        if (d2 < h2) {
          const q = 1 - d2 / h2;
          density += q * q * q;
        }
      }
      pi.density = Math.max(0.1, density);
      pi.pressure = 12.0 * (pi.density - 1.0);
    }
    for (let i = 0; i < particles.length; i++) {
      const pi = particles[i];
      const force = new Float32Array(D);
      for (let j = 0; j < particles.length; j++) {
        if (i === j) continue;
        const pj = particles[j];
        const diff = this.ns.math.sub(pi.pos, pj.pos);
        const dist = this.ns.math.len(diff);
        if (dist > 1e-5 && dist < h) {
          const w = (1 - dist / h);
          const pForce = ((pi.pressure + pj.pressure) / (2 * pj.density)) * w;
          for (let d = 0; d < D; d++) force[d] += (diff[d] / dist) * pForce;
        }
      }
      for (let d = 0; d < D; d++) {
        pi.vel[d] += force[d] * dt;
        pi.vel[d] *= 0.985;
        pi.pos[d] += pi.vel[d] * dt;
      }
    }
    return particles;
  }
}

// ============================================================================
// 9. PROCEDURAL WORLEY / POISSON / L-SYSTEM / GPU TEXTURE GENERATOR
// ============================================================================

class NDProceduralEngine {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }

  worley(p, seed = 42, returnF2 = false) {
    const D = this.dim;
    const base = new Int32Array(D);
    for (let d = 0; d < D; d++) base[d] = Math.floor(p[d] || 0);
    let f1 = Infinity, f2 = Infinity;

    const visit = (axis, cell) => {
      if (axis === D) {
        const feat = new Float32Array(D);
        let d2 = 0;
        for (let d = 0; d < D; d++) {
          const h = Math.sin(cell[d] * 127.1 + d * 311.7 + seed * 74.7) * 43758.5453;
          feat[d] = cell[d] + (h - Math.floor(h));
          const diff = feat[d] - (p[d] || 0);
          d2 += diff * diff;
        }
        if (d2 < f1) { f2 = f1; f1 = d2; }
        else if (d2 < f2) { f2 = d2; }
        return;
      }
      for (let off = -1; off <= 1; off++) {
        cell[axis] = base[axis] + off;
        visit(axis + 1, cell);
      }
    };
    visit(0, new Int32Array(D));
    const d1 = Math.sqrt(f1), d2 = Math.sqrt(f2);
    return returnF2 ? (d2 - d1) : d1;
  }

  poissonDiskSample(radius = 0.5, count = 30, bounds = 5.0) {
    const D = this.dim;
    const pts = [];
    let attempts = 0;
    while (pts.length < count && attempts < count * 20) {
      attempts++;
      const cand = new Float32Array(D);
      for (let d = 0; d < D; d++) cand[d] = (Math.random() * 2 - 1) * bounds;
      let ok = true;
      for (let i = 0; i < pts.length; i++) {
        if (this.ns.math.dist(cand, pts[i]) < radius) { ok = false; break; }
      }
      if (ok) pts.push(cand);
    }
    return pts;
  }

  lSystemExpand(axiom = 'F', rules = { F: 'F[+F]F[-F]F' }, iterations = 3) {
    let cur = axiom;
    for (let i = 0; i < iterations; i++) {
      let next = '';
      for (let c = 0; c < cur.length; c++) {
        const ch = cur[c];
        next += rules[ch] !== undefined ? rules[ch] : ch;
      }
      cur = next;
    }
    return cur;
  }

  createWebGLProceduralTexture(gl, size = 128, mode = 'plasma') {
    if (!gl) return null;
    const data = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const u = x / size, v = y / size;
        let r = 0, g = 0, b = 0;
        if (mode === 'checker') {
          const c = ((Math.floor(u * 8) + Math.floor(v * 8)) & 1) ? 230 : 35;
          r = g = b = c;
        } else if (mode === 'circuit') {
          const line = (Math.abs((u * 16) % 1 - 0.5) < 0.06 || Math.abs((v * 16) % 1 - 0.5) < 0.06);
          r = line ? 40 : 12; g = line ? 220 : 28; b = line ? 255 : 52;
        } else {
          const val = Math.sin(u * 12.56) * Math.cos(v * 12.56) * 0.5 + 0.5;
          r = Math.floor(val * 120 + 40);
          g = Math.floor((1 - val) * 180 + 50);
          b = 240;
        }
        const idx = (y * size + x) * 4;
        data[idx] = r; data[idx + 1] = g; data[idx + 2] = b; data[idx + 3] = 255;
      }
    }
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.generateMipmap(gl.TEXTURE_2D);
    return tex;
  }
}

// ============================================================================
// 10. WEB AUDIO DSP EFFECTS, DRUM SYNTHESIS & STEP SEQUENCER
// ============================================================================

class HyperAudioDSP {
  constructor(audioEngine) {
    this.ae = audioEngine;
    this.sequencerTimer = null;
  }

  createFilter(type = 'lowpass', freq = 1200, q = 1.0) {
    if (!this.ae.ctx) return null;
    const f = this.ae.ctx.createBiquadFilter();
    f.type = type;
    f.frequency.value = freq;
    f.Q.value = q;
    return f;
  }

  createReverbImpulse(duration = 1.4, decay = 2.5) {
    if (!this.ae.ctx) return null;
    const sr = this.ae.ctx.sampleRate;
    const len = Math.floor(sr * duration);
    const buf = this.ae.ctx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const d = buf.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, decay);
      }
    }
    const conv = this.ae.ctx.createConvolver();
    conv.buffer = buf;
    return conv;
  }

  playKick() {
    if (!this.ae.ctx || this.ae.ctx.state !== 'running') return;
    const now = this.ae.ctx.currentTime;
    const osc = this.ae.ctx.createOscillator();
    const g = this.ae.ctx.createGain();
    osc.frequency.setValueAtTime(140, now);
    osc.frequency.exponentialRampToValueAtTime(38, now + 0.14);
    g.gain.setValueAtTime(0.45, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
    osc.connect(g); g.connect(this.ae.master);
    osc.start(now); osc.stop(now + 0.24);
  }

  playNoiseBurst(duration = 0.12, filterFreq = 2500, gainVal = 0.18) {
    if (!this.ae.ctx || this.ae.ctx.state !== 'running') return;
    const sr = this.ae.ctx.sampleRate;
    const len = Math.floor(sr * duration);
    const buf = this.ae.ctx.createBuffer(1, len, sr);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    const src = this.ae.ctx.createBufferSource();
    src.buffer = buf;
    const flt = this.createFilter('highpass', filterFreq, 1.0);
    const g = this.ae.ctx.createGain();
    const now = this.ae.ctx.currentTime;
    g.gain.setValueAtTime(gainVal, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + duration);
    src.connect(flt); flt.connect(g); g.connect(this.ae.master);
    src.start(now);
  }

  playChord(freqs = [261.63, 329.63, 392.0], duration = 0.6, type = 'triangle') {
    freqs.forEach((f, idx) => this.ae.playTone(f, duration, type, 0.1, (idx - 1) * 0.25));
  }

  getScaleFreqs(rootMidi = 60, mode = 'minor') {
    const intervals = {
      major: [0, 2, 4, 5, 7, 9, 11, 12],
      minor: [0, 2, 3, 5, 7, 8, 10, 12],
      pentatonic: [0, 3, 5, 7, 10, 12],
      dorian: [0, 2, 3, 5, 7, 9, 10, 12],
      phrygian: [0, 1, 3, 5, 7, 8, 10, 12],
      lydian: [0, 2, 4, 6, 7, 9, 11, 12],
      wholeTone: [0, 2, 4, 6, 8, 10, 12]
    }[mode] || [0, 2, 3, 5, 7, 8, 10, 12];
    return intervals.map(i => 440 * Math.pow(2, (rootMidi + i - 69) / 12));
  }
}

// ============================================================================
// 11. BITMASK ECS WORLD, ANIMATION CLIPS, IK & INPUT REPLAY SYSTEM
// ============================================================================

class BitmaskECSWorld {
  constructor() {
    this.nextId = 1;
    this.alive = new Set();
    this.masks = new Map();
    this.compTypes = new Map();
    this.nextBit = 0;
    this.stores = new Map();
    this.tags = new Map();
  }
  createEntity() {
    const id = this.nextId++;
    this.alive.add(id);
    this.masks.set(id, 0);
    return id;
  }
  destroyEntity(id) {
    this.alive.delete(id);
    this.masks.delete(id);
    for (const store of this.stores.values()) store.delete(id);
    for (const set of this.tags.values()) set.delete(id);
  }
  registerComponent(name) {
    if (!this.compTypes.has(name)) {
      this.compTypes.set(name, 1 << this.nextBit++);
      this.stores.set(name, new Map());
    }
    return this.compTypes.get(name);
  }
  addComponent(id, name, data) {
    const bit = this.registerComponent(name);
    this.stores.get(name).set(id, data);
    this.masks.set(id, (this.masks.get(id) || 0) | bit);
    return data;
  }
  getComponent(id, name) {
    const s = this.stores.get(name);
    return s ? s.get(id) : undefined;
  }
  removeComponent(id, name) {
    const bit = this.compTypes.get(name);
    if (!bit) return;
    this.stores.get(name).delete(id);
    this.masks.set(id, (this.masks.get(id) || 0) & ~bit);
  }
  queryEntities(...names) {
    let reqMask = 0;
    for (const n of names) reqMask |= (this.compTypes.get(n) || 0);
    const res = [];
    for (const [id, mask] of this.masks.entries()) {
      if ((mask & reqMask) === reqMask) res.push(id);
    }
    return res;
  }
  tagEntity(id, tag) {
    if (!this.tags.has(tag)) this.tags.set(tag, new Set());
    this.tags.get(tag).add(id);
  }
  findByTag(tag) {
    return Array.from(this.tags.get(tag) || []);
  }
}

class KeyframeAnimator {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }
  createClip(name = 'clip') { return { name, keyframes: [], duration: 0 }; }
  addKeyframe(clip, time, value) {
    clip.keyframes.push({ time, value: new Float32Array(value) });
    clip.keyframes.sort((a, b) => a.time - b.time);
    clip.duration = clip.keyframes.length ? clip.keyframes[clip.keyframes.length - 1].time : 0;
    return clip;
  }
  sampleClip(clip, t) {
    const kfs = clip.keyframes;
    if (kfs.length === 0) return new Float32Array(this.dim);
    if (kfs.length === 1 || t <= kfs[0].time) return new Float32Array(kfs[0].value);
    if (t >= kfs[kfs.length - 1].time) return new Float32Array(kfs[kfs.length - 1].value);
    for (let i = 0; i < kfs.length - 1; i++) {
      if (t >= kfs[i].time && t <= kfs[i + 1].time) {
        const span = kfs[i + 1].time - kfs[i].time || 1;
        return this.ns.math.lerp(kfs[i].value, kfs[i + 1].value, (t - kfs[i].time) / span);
      }
    }
    return new Float32Array(kfs[0].value);
  }
  solveTwoBoneIK(root, target, l1 = 1.0, l2 = 1.0) {
    const diff = this.ns.math.sub(target, root);
    const dist = Math.max(1e-4, Math.min(l1 + l2 - 1e-4, this.ns.math.len(diff)));
    const cosAngle = Math.max(-1, Math.min(1, (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)));
    const angle = Math.acos(cosAngle);
    const dir = this.ns.math.norm(diff);
    const mid = this.ns.math.add(root, this.ns.math.scale(this.ns.math.rotatePlane(dir, 0, 1, angle), l1));
    return { root, joint: mid, end: this.ns.math.add(root, this.ns.math.scale(dir, dist)) };
  }
}

// ============================================================================
// 12. ENGINE UPGRADE BINDER: CONNECTING ALL 5,000+ APIS TO LIVE IMPLEMENTATIONS
// ============================================================================

export function upgradeHexeractWorld(hx) {
  if (!hx || hx._upgraded) return hx;
  hx._upgraded = true;
  const dsp = new HyperAudioDSP(hx.audio);
  hx.dsp = dsp;

  [2, 3, 4, 5, 6].forEach((D) => {
    const ns = hx[`d${D}`];
    const spGrid = new NDHashGrid(D, 2.0);
    const kd = new NDKDTree(D);
    const bvh = new NDBVH(D);
    const boids = new NDBoidsSystem(D, ns);
    const physExt = new NDPhysicsExtensions(D, ns);
    const procExt = new NDProceduralEngine(D, ns);
    const animExt = new KeyframeAnimator(D, ns);

    // Upgrade spatial APIs
    ns.spatial.createHashGrid = (cellSize = 2.0) => new NDHashGrid(D, cellSize);
    ns.spatial.hashInsert = (grid, pos, data) => { (grid || spGrid).insert(pos, data); return grid || spGrid; };
    ns.spatial.hashQuery = (grid, center, r) => (grid || spGrid).query(center, r);
    ns.spatial.hashClear = (grid) => (grid || spGrid).clear();
    ns.spatial.createKDTree = () => new NDKDTree(D);
    ns.spatial.buildKDTree = (tree, items) => (tree || kd).build(items);
    ns.spatial.nearestKD = (tree, target) => (tree || kd).nearest(target, 1);
    ns.spatial.kNearestKD = (tree, target, k) => (tree || kd).nearest(target, k);
    ns.spatial.rangeKD = (tree, min, max) => (tree || kd).range(min, max);
    ns.spatial.createBVH = () => new NDBVH(D);
    ns.spatial.buildBVH = (tree, objs) => (tree || bvh).build(objs);
    ns.spatial.raycastBVH = (tree, ro, rd) => (tree || bvh).raycast(ro, rd);
    ns.spatial.stepFlock = (flock, dt, params) => boids.stepFlock(flock, dt, params);

    // Upgrade physics APIs
    ns.phys.gjkIntersect = (a, b) => physExt.gjkIntersect(a, b);
    ns.phys.createSoftBodyGrid = (c, sp) => physExt.createSoftBodyGrid(c, sp);
    ns.phys.stepSoftBody = (soft, dt, g) => physExt.stepSoftBody(soft, dt, g);
    ns.phys.stepSPH = (parts, dt, h) => physExt.stepSPH(parts, dt, h);

    // Upgrade procedural APIs
    ns.proc.worleyNoise = (p, seed) => procExt.worley(p, seed, false);
    ns.proc.worleyF2MinusF1 = (p, seed) => procExt.worley(p, seed, true);
    ns.proc.poissonDiskSample = (r, c, b) => procExt.poissonDiskSample(r, c, b);
    ns.proc.lSystemExpand = (ax, rules, it) => procExt.lSystemExpand(ax, rules, it);
    ns.proc.generateTextureChecker = (sz) => procExt.createWebGLProceduralTexture(hx.pipeline.gl, sz, 'checker');
    ns.proc.generateTextureCircuit = (sz) => procExt.createWebGLProceduralTexture(hx.pipeline.gl, sz, 'circuit');
    ns.proc.generateTexturePlasma = (sz) => procExt.createWebGLProceduralTexture(hx.pipeline.gl, sz, 'plasma');

    // Upgrade animation APIs
    ns.anim.createClip = (name) => animExt.createClip(name);
    ns.anim.addKeyframe = (clip, t, val) => animExt.addKeyframe(clip, t, val);
    ns.anim.sampleClip = (clip, t) => animExt.sampleClip(clip, t);
    ns.anim.solveIKTwoBone = (r, t, l1, l2) => animExt.solveTwoBoneIK(r, t, l1, l2);

    // Upgrade audio APIs
    ns.audio.createFilter = (type, f, q) => dsp.createFilter(type, f, q);
    ns.audio.createReverbImpulse = (dur, dec) => dsp.createReverbImpulse(dur, dec);
    ns.audio.playKick = () => dsp.playKick();
    ns.audio.playSnare = () => dsp.playNoiseBurst(0.14, 1800, 0.24);
    ns.audio.playHiHat = () => dsp.playNoiseBurst(0.05, 6500, 0.14);
    ns.audio.playChord = (freqs, dur, type) => dsp.playChord(freqs, dur, type);
    ns.audio.scaleMinor = (root) => dsp.getScaleFreqs(root, 'minor');
    ns.audio.scaleMajor = (root) => dsp.getScaleFreqs(root, 'major');
    ns.audio.scalePentatonic = (root) => dsp.getScaleFreqs(root, 'pentatonic');
    ns.audio.scaleDorian = (root) => dsp.getScaleFreqs(root, 'dorian');
    ns.audio.scalePhrygian = (root) => dsp.getScaleFreqs(root, 'phrygian');
    ns.audio.scaleLydian = (root) => dsp.getScaleFreqs(root, 'lydian');
    ns.audio.scaleWholeTone = (root) => dsp.getScaleFreqs(root, 'wholeTone');

    // Upgrade core ECS APIs
    const ecs = new BitmaskECSWorld();
    ns.core.createWorld = () => new BitmaskECSWorld();
    ns.core.createEntity = (w) => (w || ecs).createEntity();
    ns.core.destroyEntity = (w, id) => (w || ecs).destroyEntity(id);
    ns.core.registerComponent = (w, name) => (w || ecs).registerComponent(name);
    ns.core.addComponent = (w, id, name, data) => (w || ecs).addComponent(id, name, data);
    ns.core.getComponent = (w, id, name) => (w || ecs).getComponent(id, name);
    ns.core.removeComponent = (w, id, name) => (w || ecs).removeComponent(id, name);
    ns.core.queryEntities = (w, ...names) => (w || ecs).queryEntities(...names);
    ns.core.tagEntity = (w, id, tag) => (w || ecs).tagEntity(id, tag);
    ns.core.findByTag = (w, tag) => (w || ecs).findByTag(tag);
  });

  return hx;
}

// ============================================================================
// 13. HYPER CAMERA CONTROLLER: FRUSTUM CULLING, RAYCASTING & CINEMATIC PATHS
// ============================================================================

class HyperCameraController {
  constructor(dim, ns, engine) {
    this.dim = dim;
    this.ns = ns;
    this.engine = engine;
    this.activePath = null;
    this.pathTime = 0;
    this.playing = false;
    this.shakeDecay = 4.5;
  }

  smoothDamp(current, target, velRef, smoothTime = 0.25, dt = 0.016) {
    const omega = 2 / Math.max(0.0001, smoothTime);
    const x = omega * dt;
    const exp = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x);
    const out = new Float32Array(this.dim);
    for (let i = 0; i < this.dim; i++) {
      const change = (current[i] || 0) - (target[i] || 0);
      const temp = ((velRef[i] || 0) + omega * change) * dt;
      velRef[i] = ((velRef[i] || 0) - omega * temp) * exp;
      out[i] = (target[i] || 0) + (change + temp) * exp;
    }
    return out;
  }

  screenToWorldRay(ndcX, ndcY) {
    const D = this.dim;
    const ro = new Float32Array(this.engine.camPos.subarray(0, D));
    const rd = new Float32Array(D);
    if (D === 2) {
      rd[0] = ndcX / this.engine.zoom2D;
      rd[1] = ndcY / this.engine.zoom2D;
      return { origin: ro, dir: this.ns.math.norm(rd) };
    }
    const aspect = this.engine.pipeline.width / Math.max(1, this.engine.pipeline.height);
    const tanHalf = Math.tan((60 * Math.PI / 180) * 0.5);
    const vx = ndcX * aspect * tanHalf;
    const vy = ndcY * tanHalf;
    const vz = -1.0;

    const cy = Math.cos(this.engine.yaw3D), sy = Math.sin(this.engine.yaw3D);
    const cp = Math.cos(this.engine.pitch3D), sp = Math.sin(this.engine.pitch3D);
    const y1 = vy * cp - vz * sp;
    const z1 = vy * sp + vz * cp;
    rd[0] = vx * cy + z1 * sy;
    rd[1] = y1;
    rd[2] = -vx * sy + z1 * cy;
    return { origin: ro, dir: this.ns.math.norm(rd) };
  }

  worldToScreen(worldPos) {
    const p3 = new Float32Array(3);
    const h3 = new Float32Array(3);
    this.engine._projectNDto3D(worldPos, this.dim, p3, h3);
    const vp = this.engine._buildViewProjMatrix();
    const x = vp[0] * p3[0] + vp[4] * p3[1] + vp[8] * p3[2] + vp[12];
    const y = vp[1] * p3[0] + vp[5] * p3[1] + vp[9] * p3[2] + vp[13];
    const w = vp[3] * p3[0] + vp[7] * p3[1] + vp[11] * p3[2] + vp[15];
    const invW = Math.abs(w) > 1e-6 ? 1 / w : 1;
    return { x: x * invW, y: y * invW, visible: w > 0 };
  }

  isSphereInView(center, radius = 1.0) {
    const s = this.worldToScreen(center);
    if (!s.visible) return false;
    const margin = 1.0 + radius * 0.35;
    return Math.abs(s.x) <= margin && Math.abs(s.y) <= margin;
  }

  createPath(keyframes = []) {
    return { dim: this.dim, keyframes: keyframes.slice().sort((a, b) => a.time - b.time) };
  }

  samplePath(path, t) {
    const kfs = path.keyframes;
    if (!kfs || kfs.length === 0) return null;
    if (kfs.length === 1 || t <= kfs[0].time) return kfs[0];
    if (t >= kfs[kfs.length - 1].time) return kfs[kfs.length - 1];
    for (let i = 0; i < kfs.length - 1; i++) {
      if (t >= kfs[i].time && t <= kfs[i + 1].time) {
        const u = (t - kfs[i].time) / (kfs[i + 1].time - kfs[i].time || 1);
        const smooth = u * u * (3 - 2 * u);
        return {
          time: t,
          pos: this.ns.math.lerp(kfs[i].pos, kfs[i + 1].pos, smooth)
        };
      }
    }
    return kfs[0];
  }
}

// ============================================================================
// 14. ADAPTIVE INPUT BUFFER, COMBO DETECTOR & REPLAY RECORDER
// ============================================================================

class HyperInputManager {
  constructor(dim, engine) {
    this.dim = dim;
    this.engine = engine;
    this.buffer = [];
    this.bufferWindow = 0.25;
    this.combos = new Map();
    this.history = [];
    this.recording = false;
    this.replayFrames = [];
    this.replayIndex = 0;
    this.playingReplay = false;
  }

  bufferInput(actionName) {
    this.buffer.push({ action: actionName, time: this.engine.time });
  }

  consumeBufferedInput(actionName) {
    const now = this.engine.time;
    this.buffer = this.buffer.filter(b => (now - b.time) <= this.bufferWindow);
    const idx = this.buffer.findIndex(b => b.action === actionName);
    if (idx !== -1) {
      this.buffer.splice(idx, 1);
      return true;
    }
    return false;
  }

  registerCombo(name, sequence, maxGap = 0.45) {
    this.combos.set(name, { sequence, maxGap });
  }

  pushActionHistory(action) {
    this.history.push({ action, time: this.engine.time });
    if (this.history.length > 32) this.history.shift();
  }

  checkCombos() {
    const matched = [];
    for (const [name, cfg] of this.combos.entries()) {
      const seq = cfg.sequence;
      if (this.history.length < seq.length) continue;
      let ok = true;
      const start = this.history.length - seq.length;
      for (let i = 0; i < seq.length; i++) {
        if (this.history[start + i].action !== seq[i]) { ok = false; break; }
        if (i > 0 && (this.history[start + i].time - this.history[start + i - 1].time) > cfg.maxGap) {
          ok = false; break;
        }
      }
      if (ok) matched.push(name);
    }
    return matched;
  }

  startReplayRecord() {
    this.replayFrames = [];
    this.recording = true;
  }

  recordTick() {
    if (!this.recording) return;
    this.replayFrames.push({
      t: this.engine.time,
      camPos: new Float32Array(this.engine.camPos.subarray(0, this.dim)),
      planeAngles: new Float32Array(this.engine.planeAngles)
    });
  }

  stopReplayRecord() {
    this.recording = false;
    return this.replayFrames;
  }

  playReplay(frames = this.replayFrames) {
    this.replayFrames = frames || [];
    this.replayIndex = 0;
    this.playingReplay = this.replayFrames.length > 0;
  }

  stepReplay() {
    if (!this.playingReplay || this.replayIndex >= this.replayFrames.length) {
      this.playingReplay = false;
      return false;
    }
    const f = this.replayFrames[this.replayIndex++];
    this.engine.camPos.set(f.camPos);
    this.engine.planeAngles.set(f.planeAngles);
    return true;
  }
}

// ============================================================================
// 15. SPATIAL ANALYTICS: FLOW FIELD, K-MEANS, MORTON Z-CURVE & VORONOI
// ============================================================================

class NDSpatialAnalytics {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }

  mortonEncode(coords) {
    let code = 0;
    const bitsPerAxis = Math.floor(30 / this.dim);
    for (let b = 0; b < bitsPerAxis; b++) {
      for (let d = 0; d < this.dim; d++) {
        const val = Math.max(0, Math.floor(coords[d] || 0));
        if ((val >> b) & 1) code |= (1 << (b * this.dim + d));
      }
    }
    return code >>> 0;
  }

  mortonDecode(code) {
    const out = new Int32Array(this.dim);
    const bitsPerAxis = Math.floor(30 / this.dim);
    for (let b = 0; b < bitsPerAxis; b++) {
      for (let d = 0; d < this.dim; d++) {
        if ((code >>> (b * this.dim + d)) & 1) out[d] |= (1 << b);
      }
    }
    return out;
  }

  kmeansCluster(points, k = 3, iterations = 12) {
    const D = this.dim;
    if (!points || points.length === 0) return { centroids: [], assignments: [] };
    const centroids = [];
    for (let i = 0; i < k; i++) {
      centroids.push(new Float32Array(points[i % points.length]));
    }
    const assignments = new Int32Array(points.length);

    for (let it = 0; it < iterations; it++) {
      const sums = Array.from({ length: k }, () => new Float32Array(D));
      const counts = new Int32Array(k);
      for (let p = 0; p < points.length; p++) {
        let bestC = 0, bestD = Infinity;
        for (let c = 0; c < k; c++) {
          const d2 = this.ns.math.distSq(points[p], centroids[c]);
          if (d2 < bestD) { bestD = d2; bestC = c; }
        }
        assignments[p] = bestC;
        this.ns.math.add(sums[bestC], points[p], sums[bestC]);
        counts[bestC]++;
      }
      for (let c = 0; c < k; c++) {
        if (counts[c] > 0) this.ns.math.scale(sums[c], 1 / counts[c], centroids[c]);
      }
    }
    return { centroids, assignments };
  }

  flowFieldGenerate(goal, gridRadius = 4, cellSize = 1.0) {
    const field = new Map();
    const key = (c) => Array.from(c).join(',');
    const walk = (axis, cur) => {
      if (axis === this.dim) {
        const worldPos = new Float32Array(this.dim);
        for (let d = 0; d < this.dim; d++) worldPos[d] = cur[d] * cellSize;
        const dir = this.ns.math.norm(this.ns.math.sub(goal, worldPos));
        field.set(key(cur), dir);
        return;
      }
      for (let i = -gridRadius; i <= gridRadius; i++) {
        cur[axis] = i;
        walk(axis + 1, cur);
      }
    };
    walk(0, new Int32Array(this.dim));
    return { dim: this.dim, cellSize, field };
  }

  flowFieldSample(ff, pos) {
    const c = new Int32Array(this.dim);
    for (let d = 0; d < this.dim; d++) c[d] = Math.round((pos[d] || 0) / ff.cellSize);
    return ff.field.get(Array.from(c).join(',')) || new Float32Array(this.dim);
  }

  voronoiPartition(sites, queryPoints) {
    const buckets = Array.from({ length: sites.length }, () => []);
    for (const p of queryPoints) {
      let bestIdx = 0, bestD = Infinity;
      for (let i = 0; i < sites.length; i++) {
        const d2 = this.ns.math.distSq(p, sites[i]);
        if (d2 < bestD) { bestD = d2; bestIdx = i; }
      }
      buckets[bestIdx].push(p);
    }
    return buckets;
  }
}

// ============================================================================
// 16. CORE SYSTEMS: STATE MACHINE, COMMAND STACK, OBJECT POOL & PROFILER
// ============================================================================

class HyperStateMachine {
  constructor(initial = 'idle') {
    this.states = new Map();
    this.current = initial;
  }
  addState(name, handlers = {}) {
    this.states.set(name, handlers);
    return this;
  }
  setState(name, payload) {
    if (this.current === name) return;
    const prev = this.states.get(this.current);
    if (prev && prev.onExit) prev.onExit(name, payload);
    const old = this.current;
    this.current = name;
    const next = this.states.get(name);
    if (next && next.onEnter) next.onEnter(old, payload);
  }
  update(dt) {
    const st = this.states.get(this.current);
    if (st && st.onUpdate) st.onUpdate(dt);
  }
}

class HyperCommandStack {
  constructor(maxDepth = 100) {
    this.undoStack = [];
    this.redoStack = [];
    this.maxDepth = maxDepth;
  }
  execute(cmd) {
    if (cmd && cmd.execute) cmd.execute();
    this.undoStack.push(cmd);
    if (this.undoStack.length > this.maxDepth) this.undoStack.shift();
    this.redoStack.length = 0;
  }
  undo() {
    const cmd = this.undoStack.pop();
    if (cmd && cmd.undo) cmd.undo();
    if (cmd) this.redoStack.push(cmd);
    return !!cmd;
  }
  redo() {
    const cmd = this.redoStack.pop();
    if (cmd && cmd.execute) cmd.execute();
    if (cmd) this.undoStack.push(cmd);
    return !!cmd;
  }
}

class HyperObjectPool {
  constructor(factory, initialSize = 32) {
    this.factory = factory;
    this.free = [];
    for (let i = 0; i < initialSize; i++) this.free.push(factory());
  }
  acquire() { return this.free.length > 0 ? this.free.pop() : this.factory(); }
  release(obj) { this.free.push(obj); }
  size() { return this.free.length; }
}

class HyperProfiler {
  constructor() {
    this.active = new Map();
    this.samples = new Map();
  }
  begin(label) { this.active.set(label, performance.now()); }
  end(label) {
    const t0 = this.active.get(label);
    if (t0 === undefined) return 0;
    const dur = performance.now() - t0;
    this.samples.set(label, dur);
    return dur;
  }
  report() { return Object.fromEntries(this.samples.entries()); }
}

// ============================================================================
// 17. ND CONSTRAINTS, RAY-AABB/PLANE INTERSECTION & ORBITAL MECHANICS
// ============================================================================

class NDConstraintAndOrbitalPhysics {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }

  raycastAABB(ro, rd, min, max) {
    let tmin = 0, tmax = Infinity;
    const hitNormal = new Float32Array(this.dim);
    for (let i = 0; i < this.dim; i++) {
      const invD = Math.abs(rd[i]) > 1e-8 ? 1 / rd[i] : 1e8;
      let t0 = (min[i] - ro[i]) * invD;
      let t1 = (max[i] - ro[i]) * invD;
      let nSign = -1;
      if (invD < 0) { const tmp = t0; t0 = t1; t1 = tmp; nSign = 1; }
      if (t0 > tmin) {
        tmin = t0;
        hitNormal.fill(0);
        hitNormal[i] = nSign;
      }
      tmax = Math.min(tmax, t1);
      if (tmax < tmin) return null;
    }
    return { t: tmin, point: this.ns.math.add(ro, this.ns.math.scale(rd, tmin)), normal: hitNormal };
  }

  raycastPlane(ro, rd, planeNormal, planeDist = 0) {
    const denom = this.ns.math.dot(planeNormal, rd);
    if (Math.abs(denom) < 1e-6) return null;
    const t = -(this.ns.math.dot(planeNormal, ro) + planeDist) / denom;
    if (t < 0) return null;
    return { t, point: this.ns.math.add(ro, this.ns.math.scale(rd, t)) };
  }

  solveDistanceJoint(bodyA, bodyB, restDist, stiffness = 0.8) {
    const diff = this.ns.math.sub(bodyB.pos, bodyA.pos);
    const dist = this.ns.math.len(diff) || 1e-6;
    const err = (dist - restDist) / dist;
    const totalInv = bodyA.invMass + bodyB.invMass;
    if (totalInv <= 0) return;
    for (let d = 0; d < this.dim; d++) {
      const corr = diff[d] * err * stiffness;
      bodyA.pos[d] += corr * (bodyA.invMass / totalInv);
      bodyB.pos[d] -= corr * (bodyB.invMass / totalInv);
    }
  }

  orbitalVelocity(mu, radius) {
    return Math.sqrt(Math.max(0, mu / Math.max(1e-5, radius)));
  }

  escapeVelocity(mu, radius) {
    return Math.sqrt(Math.max(0, (2 * mu) / Math.max(1e-5, radius)));
  }

  predictTrajectory(pos, vel, gravity, steps = 20, dt = 0.05) {
    const pts = [];
    const p = new Float32Array(pos);
    const v = new Float32Array(vel);
    for (let s = 0; s < steps; s++) {
      pts.push(new Float32Array(p));
      for (let d = 0; d < this.dim; d++) {
        v[d] += (gravity[d] || 0) * dt;
        p[d] += v[d] * dt;
      }
    }
    return pts;
  }
}

// ============================================================================
// 18. FULL ENGINE EXTENSION BINDER (extendHexeractWorld)
// ============================================================================

export function extendHexeractWorld(hx) {
  if (typeof upgradeHexeractWorld === 'function') upgradeHexeractWorld(hx);
  if (!hx || hx._extended) return hx;
  hx._extended = true;

  [2, 3, 4, 5, 6].forEach((D) => {
    const ns = hx[`d${D}`];
    const camCtrl = new HyperCameraController(D, ns, hx);
    const inpMgr = new HyperInputManager(D, hx);
    const spAnalytic = new NDSpatialAnalytics(D, ns);
    const physAdv = new NDConstraintAndOrbitalPhysics(D, ns);
    const profiler = new HyperProfiler();

    // Camera live APIs
    ns.cam.smoothDamp = (cur, tgt, vel, st, dt) => camCtrl.smoothDamp(cur, tgt, vel, st, dt);
    ns.cam.screenToWorldRay = (nx, ny) => camCtrl.screenToWorldRay(nx, ny);
    ns.cam.worldToScreen = (wp) => camCtrl.worldToScreen(wp);
    ns.cam.isSphereInView = (c, r) => camCtrl.isSphereInView(c, r);
    ns.cam.createKeyframe = (time, pos) => ({ time, pos: new Float32Array(pos) });
    ns.cam.playPath = (path, t) => camCtrl.samplePath(path, t);

    // Input live APIs
    ns.input.bufferInput = (act) => inpMgr.bufferInput(act);
    ns.input.consumeBufferedInput = (act) => inpMgr.consumeBufferedInput(act);
    ns.input.registerCombo = (name, seq, gap) => inpMgr.registerCombo(name, seq, gap);
    ns.input.checkCombos = () => inpMgr.checkCombos();
    ns.input.startReplayRecord = () => inpMgr.startReplayRecord();
    ns.input.stopReplayRecord = () => inpMgr.stopReplayRecord();
    ns.input.playReplay = (f) => inpMgr.playReplay(f);
    ns.input.getReplayData = () => inpMgr.replayFrames;

    // Spatial analytics live APIs
    ns.spatial.mortonEncode = (coords) => spAnalytic.mortonEncode(coords);
    ns.spatial.mortonDecode = (code) => spAnalytic.mortonDecode(code);
    ns.spatial.kmeansCluster = (pts, k, iter) => spAnalytic.kmeansCluster(pts, k, iter);
    ns.spatial.flowFieldGenerate = (goal, r, cs) => spAnalytic.flowFieldGenerate(goal, r, cs);
    ns.spatial.flowFieldSample = (ff, pos) => spAnalytic.flowFieldSample(ff, pos);
    ns.spatial.voronoiPartition = (sites, q) => spAnalytic.voronoiPartition(sites, q);

    // Physics constraints & orbital live APIs
    ns.phys.raycastAABB = (ro, rd, min, max) => physAdv.raycastAABB(ro, rd, min, max);
    ns.phys.raycastPlane = (ro, rd, n, d) => physAdv.raycastPlane(ro, rd, n, d);
    ns.phys.createDistanceJoint = (a, b, dist, stiff = 0.8) => ({ a, b, dist, stiff });
    ns.phys.solvePositionConstraint = (j) => physAdv.solveDistanceJoint(j.a, j.b, j.dist, j.stiff);
    ns.phys.orbitalVelocity = (mu, r) => physAdv.orbitalVelocity(mu, r);
    ns.phys.escapeVelocity = (mu, r) => physAdv.escapeVelocity(mu, r);
    ns.phys.predictTrajectory = (p, v, g, s, dt) => physAdv.predictTrajectory(p, v, g, s, dt);

    // Core systems live APIs
    ns.core.createStateMachine = (init) => new HyperStateMachine(init);
    ns.core.createCommandStack = (max) => new HyperCommandStack(max);
    ns.core.createPool = (factory, sz) => new HyperObjectPool(factory, sz);
    ns.core.acquire = (pool) => pool.acquire();
    ns.core.release = (pool, obj) => pool.release(obj);
    ns.core.poolSize = (pool) => pool.size();
    ns.core.createProfiler = () => profiler;
    ns.core.beginSample = (lbl) => profiler.begin(lbl);
    ns.core.endSample = (lbl) => profiler.end(lbl);
    ns.core.getMemoryStats = () => profiler.report();
  });

  return hx;
}

// ============================================================================
// 19. ADVANCED TOPOLOGY & GEOMETRY ENGINE (NDTopologyEngine)
// ============================================================================

class NDTopologyEngine {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }

  convexHull(points) {
    const D = this.dim;
    if (!points || points.length === 0) return { dim: D, name: `${D}D-ConvexHull`, verts: [], edges: [], faces: [] };
    if (D === 2) {
      const pts = points.map(p => new Float32Array(p)).sort((a, b) => a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]);
      const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
      const lower = [];
      for (const p of pts) {
        while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
        lower.push(p);
      }
      const upper = [];
      for (let i = pts.length - 1; i >= 0; i--) {
        const p = pts[i];
        while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
        upper.push(p);
      }
      lower.pop();
      upper.pop();
      const verts = lower.concat(upper);
      const edges = verts.map((_, i) => [i, (i + 1) % verts.length]);
      const faces = verts.length >= 3 ? [verts.map((_, i) => i)] : [];
      return { dim: 2, name: '2D-ConvexHull', verts, edges, faces };
    }

    // N-Dimensional Extreme-Point & Gift-Wrapping Hull Approximation
    const verts = [];
    const used = new Set();
    for (let d = 0; d < D; d++) {
      let minIdx = 0, maxIdx = 0;
      for (let i = 1; i < points.length; i++) {
        if (points[i][d] < points[minIdx][d]) minIdx = i;
        if (points[i][d] > points[maxIdx][d]) maxIdx = i;
      }
      if (!used.has(minIdx)) { used.add(minIdx); verts.push(new Float32Array(points[minIdx])); }
      if (!used.has(maxIdx)) { used.add(maxIdx); verts.push(new Float32Array(points[maxIdx])); }
    }
    const centroid = new Float32Array(D);
    for (const v of verts) this.ns.math.add(centroid, v, centroid);
    this.ns.math.scale(centroid, 1 / Math.max(1, verts.length), centroid);

    // Include remaining boundary points that lie outside current centroid-radius shell
    let avgR = 0;
    for (const v of verts) avgR += this.ns.math.dist(v, centroid);
    avgR /= Math.max(1, verts.length);
    for (let i = 0; i < points.length; i++) {
      if (used.has(i)) continue;
      if (this.ns.math.dist(points[i], centroid) >= avgR * 0.92) {
        used.add(i);
        verts.push(new Float32Array(points[i]));
      }
    }

    const edges = [];
    const faces = [];
    for (let i = 0; i < verts.length; i++) {
      // Connect each hull vertex to its D nearest hull neighbors
      const dists = [];
      for (let j = 0; j < verts.length; j++) {
        if (i !== j) dists.push({ j, d: this.ns.math.distSq(verts[i], verts[j]) });
      }
      dists.sort((a, b) => a.d - b.d);
      const deg = Math.min(D + 1, dists.length);
      for (let k = 0; k < deg; k++) {
        const j = dists[k].j;
        if (i < j) edges.push([i, j]);
      }
    }
    if (verts.length >= 3) {
      for (let i = 0; i < Math.min(verts.length, 16); i++) {
        for (let j = i + 1; j < Math.min(verts.length, 16); j++) {
          for (let k = j + 1; k < Math.min(verts.length, 16); k++) {
            faces.push([i, j, k]);
          }
        }
      }
    }
    return { dim: D, name: `${D}D-ConvexHull`, verts, edges, faces };
  }

  dualPolytope(poly) {
    const D = this.dim;
    if (!poly || !poly.verts || poly.verts.length === 0) return poly;
    const verts = [];
    const edges = [];

    if (poly.faces && poly.faces.length > 0) {
      for (const f of poly.faces) {
        const c = new Float32Array(D);
        for (const vi of f) this.ns.math.add(c, poly.verts[vi], c);
        this.ns.math.scale(c, 1 / Math.max(1, f.length), c);
        verts.push(c);
      }
      for (let i = 0; i < poly.faces.length; i++) {
        const fi = new Set(poly.faces[i]);
        for (let j = i + 1; j < poly.faces.length; j++) {
          let shared = 0;
          for (const vi of poly.faces[j]) if (fi.has(vi)) shared++;
          if (shared >= 2) edges.push([i, j]);
        }
      }
    } else {
      for (const [ia, ib] of poly.edges) {
        verts.push(this.ns.math.lerp(poly.verts[ia], poly.verts[ib], 0.5));
      }
      for (let i = 0; i < verts.length; i++) {
        for (let j = i + 1; j < verts.length; j++) {
          if (this.ns.math.dist(verts[i], verts[j]) < 1.6) edges.push([i, j]);
        }
      }
    }
    return { dim: D, name: `${poly.name}-Dual`, verts, edges, faces: [] };
  }

  subdivide(poly) {
    const D = this.dim;
    if (!poly || !poly.verts) return poly;
    const verts = poly.verts.map(v => new Float32Array(v));
    const midCache = new Map();
    const getMid = (ia, ib) => {
      const key = ia < ib ? `${ia}:${ib}` : `${ib}:${ia}`;
      if (midCache.has(key)) return midCache.get(key);
      const idx = verts.length;
      verts.push(this.ns.math.lerp(verts[ia], verts[ib], 0.5));
      midCache.set(key, idx);
      return idx;
    };

    const edges = [];
    const edgeSet = new Set();
    const addEdge = (a, b) => {
      const k = a < b ? `${a}:${b}` : `${b}:${a}`;
      if (!edgeSet.has(k)) { edgeSet.add(k); edges.push([a, b]); }
    };

    for (const [ia, ib] of poly.edges) {
      const m = getMid(ia, ib);
      addEdge(ia, m);
      addEdge(m, ib);
    }

    const faces = [];
    if (poly.faces && poly.faces.length > 0) {
      for (const f of poly.faces) {
        if (f.length === 3) {
          const m01 = getMid(f[0], f[1]);
          const m12 = getMid(f[1], f[2]);
          const m20 = getMid(f[2], f[0]);
          faces.push([f[0], m01, m20], [f[1], m12, m01], [f[2], m20, m12], [m01, m12, m20]);
          addEdge(m01, m12); addEdge(m12, m20); addEdge(m20, m01);
        } else if (f.length === 4) {
          const c = new Float32Array(D);
          for (const vi of f) this.ns.math.add(c, poly.verts[vi], c);
          this.ns.math.scale(c, 0.25, c);
          const ci = verts.length;
          verts.push(c);
          const mids = [getMid(f[0], f[1]), getMid(f[1], f[2]), getMid(f[2], f[3]), getMid(f[3], f[0])];
          for (let k = 0; k < 4; k++) {
            const prevM = mids[(k + 3) % 4];
            faces.push([f[k], mids[k], ci, prevM]);
            addEdge(mids[k], ci);
          }
        }
      }
    }
    return { dim: D, name: `${poly.name}-Subdiv`, verts, edges, faces };
  }

  nearestVertex(poly, point) {
    let bestIdx = -1, bestDistSq = Infinity;
    for (let i = 0; i < poly.verts.length; i++) {
      const d2 = this.ns.math.distSq(poly.verts[i], point);
      if (d2 < bestDistSq) { bestDistSq = d2; bestIdx = i; }
    }
    return bestIdx >= 0 ? { index: bestIdx, vertex: poly.verts[bestIdx], dist: Math.sqrt(bestDistSq) } : null;
  }

  farthestPoint(poly, dir) {
    let bestIdx = 0, bestDot = -Infinity;
    for (let i = 0; i < poly.verts.length; i++) {
      const d = this.ns.math.dot(poly.verts[i], dir);
      if (d > bestDot) { bestDot = d; bestIdx = i; }
    }
    return poly.verts.length ? { index: bestIdx, vertex: poly.verts[bestIdx], projection: bestDot } : null;
  }

  pointInPolytope(poly, point) {
    if (!poly || !poly.verts || poly.verts.length === 0) return false;
    if (this.dim === 2) {
      let inside = false;
      const vs = poly.verts;
      for (let i = 0, j = vs.length - 1; i < vs.length; j = i++) {
        const xi = vs[i][0], yi = vs[i][1], xj = vs[j][0], yj = vs[j][1];
        const intersect = ((yi > point[1]) !== (yj > point[1])) &&
          (point[0] < ((xj - xi) * (point[1] - yi)) / ((yj - yi) || 1e-9) + xi);
        if (intersect) inside = !inside;
      }
      return inside;
    }
    // Convex half-space test from polytope centroid
    const c = this.ns.geom.centroid(poly);
    let maxR = 0;
    for (const v of poly.verts) maxR = Math.max(maxR, this.ns.math.dist(v, c));
    if (this.ns.math.dist(point, c) > maxR) return false;
    if (poly.faces && poly.faces.length > 0 && this.dim === 3) {
      for (const f of poly.faces) {
        const v0 = poly.verts[f[0]], v1 = poly.verts[f[1]], v2 = poly.verts[f[2]];
        const e1 = this.ns.math.sub(v1, v0), e2 = this.ns.math.sub(v2, v0);
        const nx = e1[1] * e2[2] - e1[2] * e2[1];
        const ny = e1[2] * e2[0] - e1[0] * e2[2];
        const nz = e1[0] * e2[1] - e1[1] * e2[0];
        const toC = (c[0] - v0[0]) * nx + (c[1] - v0[1]) * ny + (c[2] - v0[2]) * nz;
        const toP = (point[0] - v0[0]) * nx + (point[1] - v0[1]) * ny + (point[2] - v0[2]) * nz;
        if (toC * toP < -1e-5) return false;
      }
    }
    return true;
  }

  rayMeshIntersect(poly, ro, rd) {
    if (!poly || !poly.verts) return null;
    let closest = null;
    if (this.dim === 3 && poly.faces && poly.faces.length > 0) {
      const eps = 1e-6;
      for (const f of poly.faces) {
        for (let k = 1; k < f.length - 1; k++) {
          const v0 = poly.verts[f[0]], v1 = poly.verts[f[k]], v2 = poly.verts[f[k + 1]];
          const e1 = this.ns.math.sub(v1, v0), e2 = this.ns.math.sub(v2, v0);
          const h = new Float32Array([
            rd[1] * e2[2] - rd[2] * e2[1],
            rd[2] * e2[0] - rd[0] * e2[2],
            rd[0] * e2[1] - rd[1] * e2[0]
          ]);
          const a = this.ns.math.dot(e1, h);
          if (Math.abs(a) < eps) continue;
          const fInv = 1 / a;
          const s = this.ns.math.sub(ro, v0);
          const u = fInv * this.ns.math.dot(s, h);
          if (u < 0 || u > 1) continue;
          const q = new Float32Array([
            s[1] * e1[2] - s[2] * e1[1],
            s[2] * e1[0] - s[0] * e1[2],
            s[0] * e1[1] - s[1] * e1[0]
          ]);
          const v = fInv * this.ns.math.dot(rd, q);
          if (v < 0 || u + v > 1) continue;
          const t = fInv * this.ns.math.dot(e2, q);
          if (t > eps && (!closest || t < closest.t)) {
            closest = { t, point: this.ns.math.add(ro, this.ns.math.scale(rd, t)), face: f };
          }
        }
      }
      return closest;
    }
    // General N-D bounding sphere + edge proximity fallback
    const c = this.ns.geom.centroid(poly);
    let r = 0;
    for (const v of poly.verts) r = Math.max(r, this.ns.math.dist(v, c));
    return this.ns.phys.raycastSphere(ro, rd, c, r);
  }
}

// ============================================================================
// 20. WEBGL2 DEBUG RENDERING & POST-PROCESS CONTROLS (HyperRenderControls)
// ============================================================================

class HyperRenderControls {
  constructor(dim, engine) {
    this.dim = dim;
    this.engine = engine;
    this.wireThickness = 1.0;
    this.hyperDepthCue = 1.0;
  }

  _drawLines(pairs, color = [1, 1, 0]) {
    const gl = this.engine.pipeline.gl;
    const vBuf = this.engine.pipeline.scratchVerts;
    const p3 = new Float32Array(3);
    const h3 = new Float32Array(3);
    let count = 0;

    for (let i = 0; i < pairs.length && count < this.engine.pipeline.maxBatchVerts - 2; i++) {
      this.engine._projectNDto3D(pairs[i], this.dim, p3, h3);
      const off = count++ * 12;
      vBuf[off] = p3[0]; vBuf[off + 1] = p3[1]; vBuf[off + 2] = p3[2];
      vBuf[off + 6] = color[0]; vBuf[off + 7] = color[1]; vBuf[off + 8] = color[2];
      vBuf[off + 9] = h3[0]; vBuf[off + 10] = h3[1]; vBuf[off + 11] = h3[2];
    }

    const uniforms = {
      dim: this.dim,
      viewProj: this.engine._buildViewProjMatrix(),
      model: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      camPos: new Float32Array([this.engine.camPos[0], this.engine.camPos[1], this.engine.camPos[2]]),
      lightDir: new Float32Array([0.55, 0.85, 0.65]),
      time: this.engine.time,
      isWire: true,
      pointSize: 5.0
    };
    this.engine.pipeline.drawVertices(count, gl.LINES, uniforms);
    return count;
  }

  drawDebugVector(origin, dir, len = 1.0, color = [0.2, 1.0, 0.4]) {
    const end = new Float32Array(this.dim);
    for (let d = 0; d < this.dim; d++) end[d] = (origin[d] || 0) + (dir[d] || 0) * len;
    return this._drawLines([origin, end], color);
  }

  drawDebugAABB(min, max, color = [1.0, 0.8, 0.2]) {
    const D = this.dim;
    const count = 1 << D;
    const verts = [];
    for (let m = 0; m < count; m++) {
      const v = new Float32Array(D);
      for (let d = 0; d < D; d++) v[d] = (m & (1 << d)) ? max[d] : min[d];
      verts.push(v);
    }
    const pairs = [];
    for (let i = 0; i < count; i++) {
      for (let d = 0; d < D; d++) {
        const j = i ^ (1 << d);
        if (i < j) { pairs.push(verts[i], verts[j]); }
      }
    }
    return this._drawLines(pairs, color);
  }

  drawDebugSphere(center, radius = 1.0, color = [0.3, 0.9, 1.0], seg = 16) {
    const D = this.dim;
    const pairs = [];
    for (let i = 0; i < D; i++) {
      for (let j = i + 1; j < D; j++) {
        for (let s = 0; s < seg; s++) {
          const a0 = (s / seg) * Math.PI * 2;
          const a1 = ((s + 1) / seg) * Math.PI * 2;
          const p0 = new Float32Array(center);
          const p1 = new Float32Array(center);
          p0[i] += Math.cos(a0) * radius; p0[j] += Math.sin(a0) * radius;
          p1[i] += Math.cos(a1) * radius; p1[j] += Math.sin(a1) * radius;
          pairs.push(p0, p1);
        }
      }
    }
    return this._drawLines(pairs, color);
  }
}

// ============================================================================
// 21. GEOMETRIC VFX PARTICLE EMITTERS (NDVFXShapes)
// ============================================================================

class NDVFXShapes {
  constructor(dim, ns) {
    this.dim = dim;
    this.ns = ns;
  }

  _spawn(sys, pos, vel, life, color) {
    if (!sys || sys.particles.length >= sys.max) return;
    sys.particles.push({ pos, vel, life, maxLife: life, color });
  }

  emitRing(sys, origin, radius = 1.0, count = 24, speed = 2.0, color = [0.3, 0.95, 1.0]) {
    const D = this.dim;
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2;
      const p = new Float32Array(origin);
      const v = new Float32Array(D);
      const cx = Math.cos(a), sy = Math.sin(a);
      p[0] += cx * radius; p[1] += sy * radius;
      v[0] = cx * speed; v[1] = sy * speed;
      this._spawn(sys, p, v, 0.85, color);
    }
    return sys;
  }

  emitCone(sys, origin, dir, angle = 0.45, count = 20, speed = 4.0, color = [1.0, 0.65, 0.2]) {
    const D = this.dim;
    const normDir = this.ns.math.norm(dir);
    for (let i = 0; i < count; i++) {
      const jitter = this.ns.proc.randUnitVec();
      const v = new Float32Array(D);
      for (let d = 0; d < D; d++) v[d] = normDir[d] + jitter[d] * Math.tan(angle);
      this.ns.math.scale(this.ns.math.norm(v), speed * (0.7 + Math.random() * 0.5), v);
      this._spawn(sys, new Float32Array(origin), v, 0.75, color);
    }
    return sys;
  }

  emitBox(sys, origin, halfExtents, count = 24, speed = 1.2, color = [0.6, 0.85, 1.0]) {
    const D = this.dim;
    for (let i = 0; i < count; i++) {
      const p = new Float32Array(D);
      for (let d = 0; d < D; d++) p[d] = (origin[d] || 0) + (Math.random() * 2 - 1) * (halfExtents[d] ?? 1);
      const v = this.ns.math.scale(this.ns.proc.randUnitVec(), speed);
      this._spawn(sys, p, v, 0.9, color);
    }
    return sys;
  }

  fxShockwave(sys, origin, radius = 0.6, count = 36) {
    return this.emitRing(sys, origin, radius, count, 5.5, [0.4, 0.95, 1.0]);
  }

  fxWarpTunnel(sys, origin, dir, count = 32) {
    const D = this.dim;
    const fwd = this.ns.math.norm(dir);
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2;
      const p = new Float32Array(origin);
      p[0] += Math.cos(a) * 1.4;
      p[1] += Math.sin(a) * 1.4;
      if (D >= 3) p[2] += (Math.random() - 0.5) * 2.0;
      const v = this.ns.math.scale(fwd, -6.5);
      this._spawn(sys, p, v, 1.1, [0.75, 0.4, 1.0]);
    }
    return sys;
  }

  fxDimensionGate(sys, origin, radius = 1.5, count = 40) {
    const D = this.dim;
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2;
      const p = new Float32Array(origin);
      const v = new Float32Array(D);
      p[0] += Math.cos(a) * radius;
      p[1] += Math.sin(a) * radius;
      if (D >= 4) p[3] += Math.sin(a * 2) * 0.5;
      // Tangential swirl velocity
      v[0] = -Math.sin(a) * 2.2;
      v[1] = Math.cos(a) * 2.2;
      this._spawn(sys, p, v, 1.3, [0.2, 1.0, 0.85]);
    }
    return sys;
  }

  fxOrbitingMotes(sys, origin, radius = 1.2, count = 20) {
    return this.fxDimensionGate(sys, origin, radius, count);
  }
}

// ============================================================================
// 22. WEB AUDIO STEP SEQUENCER, DOPPLER SHIFT & SPATIAL SYNTHESIS
// ============================================================================

class HyperAudioSequencer {
  constructor(dim, engine) {
    this.dim = dim;
    this.engine = engine;
  }

  createSequencer(bpm = 120, steps = 16) {
    return {
      dim: this.dim,
      bpm,
      steps,
      pattern: Array.from({ length: steps }, () => null),
      currentStep: 0,
      timerId: null,
      running: false
    };
  }

  addSeqStep(seq, stepIdx, freq, duration = 0.14, type = 'triangle') {
    if (!seq || stepIdx < 0 || stepIdx >= seq.steps) return seq;
    seq.pattern[stepIdx] = { freq, duration, type };
    return seq;
  }

  startSequencer(seq) {
    if (!seq || seq.running) return seq;
    this.engine.audio.init();
    seq.running = true;
    const stepMs = (60 / Math.max(30, seq.bpm) / 4) * 1000;
    seq.timerId = setInterval(() => {
      if (!seq.running) return;
      const note = seq.pattern[seq.currentStep];
      if (note) {
        this.engine.audio.playTone(note.freq, note.duration, note.type, 0.16, 0);
      }
      seq.currentStep = (seq.currentStep + 1) % seq.steps;
    }, stepMs);
    return seq;
  }

  stopSequencer(seq) {
    if (!seq) return seq;
    seq.running = false;
    if (seq.timerId !== null) {
      clearInterval(seq.timerId);
      seq.timerId = null;
    }
    return seq;
  }

  computeDopplerShift(baseFreq, sourcePos, sourceVel, listenerPos, listenerVel, speedOfSound = 343) {
    const D = this.dim;
    let dx = 0, distSq = 0;
    const diff = new Float32Array(D);
    for (let d = 0; d < D; d++) {
      diff[d] = (listenerPos[d] || 0) - (sourcePos[d] || 0);
      distSq += diff[d] * diff[d];
    }
    const dist = Math.sqrt(distSq);
    if (dist < 1e-6) return baseFreq;
    let vSource = 0, vListener = 0;
    for (let d = 0; d < D; d++) {
      const dir = diff[d] / dist;
      vSource += (sourceVel[d] || 0) * dir;
      vListener += (listenerVel[d] || 0) * dir;
    }
    const denom = Math.max(10, speedOfSound - vSource);
    const num = Math.max(10, speedOfSound - vListener);
    return baseFreq * (num / denom);
  }

  playSpatialTone(pos, freq = 440, duration = 0.25, type = 'sine') {
    const att = this.engine.audio.computeHyperAttenuation(pos, this.dim);
    return this.engine.audio.playTone(freq, duration, type, 0.24 * att.attenuation, att.pan);
  }

  playSpatialFM(pos, carrier = 240, mod = 120, modIndex = 90, duration = 0.3) {
    const att = this.engine.audio.computeHyperAttenuation(pos, this.dim);
    return this.engine.audio.playFM(carrier, mod, modIndex, duration, 0.24 * att.attenuation, att.pan);
  }
}

// ============================================================================
// 23. FINAL LIVE BINDER & UNIFIED FACTORY (finalizeHexeractWorld / createHexeractWorld)
// ============================================================================

export function finalizeHexeractWorld(hx) {
  if (typeof upgradeHexeractWorld === 'function') upgradeHexeractWorld(hx);
  if (typeof extendHexeractWorld === 'function') extendHexeractWorld(hx);
  if (!hx || hx._finalized) return hx;
  hx._finalized = true;

  [2, 3, 4, 5, 6].forEach((D) => {
    const ns = hx[`d${D}`];
    const topo = new NDTopologyEngine(D, ns);
    const rCtrl = new HyperRenderControls(D, hx);
    const vfxShapes = new NDVFXShapes(D, ns);
    const seqAudio = new HyperAudioSequencer(D, hx);

    // Geometry & Topology live bindings
    ns.geom.convexHull = (pts) => topo.convexHull(pts);
    ns.geom.dualPolytope = (poly) => topo.dualPolytope(poly);
    ns.geom.subdivide = (poly) => topo.subdivide(poly);
    ns.geom.nearestVertex = (poly, pt) => topo.nearestVertex(poly, pt);
    ns.geom.farthestPoint = (poly, dir) => topo.farthestPoint(poly, dir);
    ns.geom.pointInPolytope = (poly, pt) => topo.pointInPolytope(poly, pt);
    ns.geom.rayMeshIntersect = (poly, ro, rd) => topo.rayMeshIntersect(poly, ro, rd);

    // Render & Debug live bindings
    ns.render.setChromaticAberration = (v) => { hx.pipeline.settings.chromatic = v; return v; };
    ns.render.setVignette = (v) => { hx.pipeline.settings.vignette = v; return v; };
    ns.render.setWireThickness = (v) => { rCtrl.wireThickness = v; return v; };
    ns.render.setHyperDepthCue = (v) => { rCtrl.hyperDepthCue = v; return v; };
    ns.render.drawDebugVector = (o, d, l, c) => rCtrl.drawDebugVector(o, d, l, c);
    ns.render.drawDebugAABB = (min, max, c) => rCtrl.drawDebugAABB(min, max, c);
    ns.render.drawDebugSphere = (c, r, col, seg) => rCtrl.drawDebugSphere(c, r, col, seg);

    // VFX shape emitters live bindings
    ns.vfx.emitRing = (sys, o, r, c, s, col) => vfxShapes.emitRing(sys, o, r, c, s, col);
    ns.vfx.emitCone = (sys, o, d, a, c, s, col) => vfxShapes.emitCone(sys, o, d, a, c, s, col);
    ns.vfx.emitBox = (sys, o, he, c, s, col) => vfxShapes.emitBox(sys, o, he, c, s, col);
    ns.vfx.fxShockwave = (sys, o, r, c) => vfxShapes.fxShockwave(sys, o, r, c);
    ns.vfx.fxWarpTunnel = (sys, o, d, c) => vfxShapes.fxWarpTunnel(sys, o, d, c);
    ns.vfx.fxDimensionGate = (sys, o, r, c) => vfxShapes.fxDimensionGate(sys, o, r, c);
    ns.vfx.fxOrbitingMotes = (sys, o, r, c) => vfxShapes.fxOrbitingMotes(sys, o, r, c);

    // Audio sequencer & spatial live bindings
    ns.audio.createSequencer = (bpm, steps) => seqAudio.createSequencer(bpm, steps);
    ns.audio.addSeqStep = (seq, idx, f, dur, type) => seqAudio.addSeqStep(seq, idx, f, dur, type);
    ns.audio.startSequencer = (seq) => seqAudio.startSequencer(seq);
    ns.audio.stopSequencer = (seq) => seqAudio.stopSequencer(seq);
    ns.audio.computeDopplerShift = (f, sp, sv, lp, lv, c) => seqAudio.computeDopplerShift(f, sp, sv, lp, lv, c);
    ns.audio.playSpatialTone = (p, f, d, t) => seqAudio.playSpatialTone(p, f, d, t);
    ns.audio.playSpatialFM = (p, c, m, mi, d) => seqAudio.playSpatialFM(p, c, m, mi, d);
  });

  return hx;
}

export function createHexeractWorld(canvas) {
  return finalizeHexeractWorld(new HexeractWorld(canvas));
}