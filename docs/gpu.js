// Wren on WebGPU: the transformer as a fixed sequence of compute shaders, one command buffer per batch.
// Weights come from `weights.bin` (see train/wren/export_web.py for the layout).

const MAGIC = 0x4e455257; // "WREN"
const HEADER_BYTES = 32;
const ALIGN = 64;
const TOKENS = 64;
const NUM_MOVES = 4168;
const UNDERPROMOTIONS = 72;
const INPUT_WORDS = 66;
const VALUE_HIDDEN = 128;

const GELU = /* wgsl */ `
fn erf(x: f32) -> f32 {
  let t = 1.0 / (1.0 + 0.3275911 * abs(x));
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return select(-y, y, x >= 0.0);
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf(x * 0.7071067811865476)); }
`;

const embedShader = (dim) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read> piece: array<f32>;
@group(0) @binding(2) var<storage, read> square: array<f32>;
@group(0) @binding(3) var<storage, read> epEmbed: array<f32>;
@group(0) @binding(4) var<storage, read> castW: array<f32>;
@group(0) @binding(5) var<storage, read> castB: array<f32>;
@group(0) @binding(6) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(${dim})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) d: u32) {
  let token = wg.x;
  let board = token / ${TOKENS}u;
  let sq = token % ${TOKENS}u;
  let base = board * ${INPUT_WORDS}u;
  let castling = input[base + 64u];
  let ep = input[base + 65u];
  var v = piece[input[base + sq] * ${dim}u + d] + square[sq * ${dim}u + d] + castB[d];
  for (var i = 0u; i < 4u; i++) {
    if (((castling >> i) & 1u) == 1u) { v += castW[i * ${dim}u + d]; }
  }
  if (ep == sq) { v += epEmbed[ep * ${dim}u + d]; }
  x[token * ${dim}u + d] = v;
}`;

const layerNormShader = (dim) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
const PER = ${dim / 64}u;
var<workgroup> red: array<f32, 64>;
fn blockSum(li: u32, value: f32) -> f32 {
  red[li] = value;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) { red[li] += red[li + s]; }
    workgroupBarrier();
  }
  let total = red[0];
  workgroupBarrier();
  return total;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let base = wg.x * ${dim}u;
  var v: array<f32, PER>;
  var sum = 0.0;
  for (var i = 0u; i < PER; i++) { v[i] = x[base + li + i * 64u]; sum += v[i]; }
  let mean = blockSum(li, sum) / ${dim}.0;
  var sq = 0.0;
  for (var i = 0u; i < PER; i++) { let c = v[i] - mean; sq += c * c; }
  let rstd = inverseSqrt(blockSum(li, sq) / ${dim}.0 + 1e-5);
  for (var i = 0u; i < PER; i++) {
    let d = li + i * 64u;
    y[base + d] = (v[i] - mean) * rstd * gamma[d] + beta[d];
  }
}`;

// C = A (M x K) * W (K x N) + bias, tiled 64 x 64 x 32. Each thread computes a 4 x 4 block with vec4 math.
// The A tile is stored as scalars so every thread writes whole values: some GPUs (Apple's) rewrite a whole
// vec4 when one component changes, which loses other threads' writes.
// mode 0 writes the result, 1 writes gelu(result), 2 adds the result to C (residual).
// With half, the tiles and products are float16 and each 32-step slice of the sum is added to float32 totals.
const matmulShader = (n, k, mode, half) => {
  const T = half ? 'f16' : 'f32';
  const V = half ? 'vec4<f16>' : 'vec4f';
  return /* wgsl */ `
${half ? 'enable f16;' : ''}
${GELU}
@group(0) @binding(0) var<storage, read> A: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<vec4f>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> C: array<vec4f>;
const N4 = ${n / 4}u;
const K = ${k}u;
const K4 = ${k / 4}u;
const BK = 32u;
var<workgroup> As: array<${T}, 2048>;
var<workgroup> Bs: array<${V}, 512>;
fn activate(v: vec4f) -> vec4f {
  return vec4f(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w));
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let row0 = wg.y * 64u;
  let col4 = wg.x * 16u;
  var acc = array<vec4f, 4>(vec4f(0), vec4f(0), vec4f(0), vec4f(0));
  for (var k0 = 0u; k0 < K; k0 += BK) {
    for (var i = 0u; i < 2u; i++) {
      let idx = li + i * 256u;
      // A tile: 64 rows x 32 values along k, stored transposed as As[k * 64 + row].
      let ar = idx / 8u;
      let ak = (idx % 8u) * 4u;
      let a = ${V}(A[(row0 + ar) * K4 + k0 / 4u + idx % 8u]);
      As[(ak + 0u) * 64u + ar] = a.x;
      As[(ak + 1u) * 64u + ar] = a.y;
      As[(ak + 2u) * 64u + ar] = a.z;
      As[(ak + 3u) * 64u + ar] = a.w;
      // W tile: 32 rows x 16 vec4 along n.
      let br = idx / 16u;
      let bc = idx % 16u;
      Bs[br * 16u + bc] = ${V}(W[(k0 + br) * N4 + col4 + bc]);
    }
    workgroupBarrier();
    var part = array<${V}, 4>(${V}(0), ${V}(0), ${V}(0), ${V}(0));
    for (var kk = 0u; kk < BK; kk++) {
      let r = kk * 64u + lid.y * 4u;
      let b = Bs[kk * 16u + lid.x];
      part[0] = fma(${V}(As[r]), b, part[0]);
      part[1] = fma(${V}(As[r + 1u]), b, part[1]);
      part[2] = fma(${V}(As[r + 2u]), b, part[2]);
      part[3] = fma(${V}(As[r + 3u]), b, part[3]);
    }
    for (var i = 0u; i < 4u; i++) { acc[i] += vec4f(part[i]); }
    workgroupBarrier();
  }
  let b = bias[col4 + lid.x];
  for (var i = 0u; i < 4u; i++) {
    let at = (row0 + lid.y * 4u + i) * N4 + col4 + lid.x;
    let v = acc[i] + b;
    ${mode === 0 ? 'C[at] = v;' : mode === 1 ? 'C[at] = activate(v);' : 'C[at] = C[at] + v;'}
  }
}`;
};

// One workgroup per board and head; one thread per query square, softmax computed online over the 64 keys.
const attentionShader = (dim, heads) => {
  const hd = dim / heads;
  const vecs = hd / 4;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> qkv: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4f>;
const ROW = ${(3 * dim) / 4}u;
var<workgroup> Ks: array<vec4f, ${TOKENS * vecs}>;
var<workgroup> Vs: array<vec4f, ${TOKENS * vecs}>;
@compute @workgroup_size(${TOKENS})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let board = wg.x / ${heads}u;
  let head = wg.x % ${heads}u;
  let row = (board * ${TOKENS}u + t) * ROW + head * ${vecs}u;
  var q: array<vec4f, ${vecs}>;
  for (var d = 0u; d < ${vecs}u; d++) {
    q[d] = qkv[row + d] * ${1 / Math.sqrt(hd)};
    Ks[t * ${vecs}u + d] = qkv[row + ${dim / 4}u + d];
    Vs[t * ${vecs}u + d] = qkv[row + ${dim / 2}u + d];
  }
  workgroupBarrier();
  var m = -1e30;
  var l = 0.0;
  var acc: array<vec4f, ${vecs}>;
  for (var d = 0u; d < ${vecs}u; d++) { acc[d] = vec4f(0); }
  for (var j = 0u; j < ${TOKENS}u; j++) {
    var s = 0.0;
    for (var d = 0u; d < ${vecs}u; d++) { s += dot(q[d], Ks[j * ${vecs}u + d]); }
    if (s > m) {
      let scale = exp(m - s);
      l *= scale;
      for (var d = 0u; d < ${vecs}u; d++) { acc[d] *= scale; }
      m = s;
    }
    let p = exp(s - m);
    l += p;
    for (var d = 0u; d < ${vecs}u; d++) { acc[d] += p * Vs[j * ${vecs}u + d]; }
  }
  let o = (board * ${TOKENS}u + t) * ${dim / 4}u + head * ${vecs}u;
  for (var d = 0u; d < ${vecs}u; d++) { out[o + d] = acc[d] / l; }
}`;
};

// policy[from * 64 + to] = query(from) . key(to) / sqrt(dim); one thread per (board, from, to).
const policyShader = (dim) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> qk: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> policy: array<f32>;
const ROW = ${dim / 2}u;
@compute @workgroup_size(${TOKENS})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) dst: u32) {
  let board = wg.x / ${TOKENS}u;
  let src = wg.x % ${TOKENS}u;
  let q = (board * ${TOKENS}u + src) * ROW;
  let k = (board * ${TOKENS}u + dst) * ROW + ${dim / 4}u;
  var s = 0.0;
  for (var d = 0u; d < ${dim / 4}u; d++) { s += dot(qk[q + d], qk[k + d]); }
  policy[board * ${NUM_MOVES}u + src * ${TOKENS}u + dst] = s * ${1 / Math.sqrt(dim)};
}`;

// Underpromotion slots: attention logit of the pawn move plus the piece logit at the target square.
const promoShader = (dim) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> xn: array<f32>;
@group(0) @binding(1) var<storage, read> promoW: array<f32>;
@group(0) @binding(2) var<storage, read> promoB: array<f32>;
@group(0) @binding(3) var<storage, read_write> policy: array<f32>;
@compute @workgroup_size(${UNDERPROMOTIONS})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) slot: u32) {
  let board = wg.x;
  let file = slot / 9u;
  let dst = 56u + u32(clamp(i32(file) + i32((slot / 3u) % 3u) - 1, 0, 7));
  let pieceIndex = slot % 3u;
  let x = (board * ${TOKENS}u + dst) * ${dim}u;
  var s = promoB[pieceIndex];
  for (var d = 0u; d < ${dim}u; d++) { s += xn[x + d] * promoW[d * 3u + pieceIndex]; }
  let base = board * ${NUM_MOVES}u;
  policy[base + ${TOKENS * TOKENS}u + slot] = policy[base + (48u + file) * ${TOKENS}u + dst] + s;
}`;

const valueShader = (dim) => /* wgsl */ `
${GELU}
@group(0) @binding(0) var<storage, read> xn: array<f32>;
@group(0) @binding(1) var<storage, read> w1: array<f32>;
@group(0) @binding(2) var<storage, read> b1: array<f32>;
@group(0) @binding(3) var<storage, read> w2: array<f32>;
@group(0) @binding(4) var<storage, read> b2: array<f32>;
@group(0) @binding(5) var<storage, read_write> value: array<f32>;
var<workgroup> mean: array<f32, ${dim}>;
var<workgroup> hidden: array<f32, ${VALUE_HIDDEN}>;
@compute @workgroup_size(${dim})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) d: u32) {
  let board = wg.x;
  var s = 0.0;
  for (var t = 0u; t < ${TOKENS}u; t++) { s += xn[(board * ${TOKENS}u + t) * ${dim}u + d]; }
  mean[d] = s / ${TOKENS}.0;
  workgroupBarrier();
  if (d < ${VALUE_HIDDEN}u) {
    var h = b1[d];
    for (var i = 0u; i < ${dim}u; i++) { h += mean[i] * w1[i * ${VALUE_HIDDEN}u + d]; }
    hidden[d] = gelu(h) * w2[d];
  }
  workgroupBarrier();
  for (var stride = ${VALUE_HIDDEN / 2}u; stride > 0u; stride >>= 1u) {
    if (d < stride) { hidden[d] += hidden[d + stride]; }
    workgroupBarrier();
  }
  if (d == 0u) { value[board] = hidden[0] + b2[0]; }
}`;

function halfTable() {
  const table = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = h & 0x8000 ? -1 : 1;
    const exponent = (h >> 10) & 31;
    const fraction = h & 1023;
    if (exponent === 0) table[h] = sign * fraction * 2 ** -24;
    else if (exponent === 31) table[h] = fraction ? NaN : sign * Infinity;
    else table[h] = sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
  }
  return table;
}

function parseWeights(bytes) {
  const header = new Uint32Array(bytes.buffer, bytes.byteOffset, HEADER_BYTES / 4);
  if (header[0] !== MAGIC) throw new Error('The weights file is not a Wren weights file.');
  const [, dim, layers, heads, ffn] = header;
  const halves = new Uint16Array(bytes.buffer.slice(bytes.byteOffset + HEADER_BYTES, bytes.byteOffset + bytes.byteLength));
  const table = halfTable();
  const data = new Float32Array(halves.length);
  for (let i = 0; i < halves.length; i++) data[i] = table[halves[i]];

  let offset = 0;
  const take = (size) => {
    const tensor = { offset: offset * 4, size: size * 4 };
    offset += Math.ceil(size / ALIGN) * ALIGN;
    return tensor;
  };
  const tensors = {
    piece: take(13 * dim), square: take(TOKENS * dim), ep: take((TOKENS + 1) * dim), castW: take(4 * dim), castB: take(dim),
    layers: Array.from({ length: layers }, () => ({
      ln1g: take(dim), ln1b: take(dim), qkvW: take(dim * 3 * dim), qkvB: take(3 * dim), projW: take(dim * dim), projB: take(dim),
      ln2g: take(dim), ln2b: take(dim), ff1W: take(dim * ffn), ff1B: take(ffn), ff2W: take(ffn * dim), ff2B: take(dim),
    })),
    normg: take(dim), normb: take(dim), qkW: take(dim * 2 * dim), qkB: take(2 * dim),
    promoW: take(dim * 3), promoB: take(3), v1W: take(dim * VALUE_HIDDEN), v1B: take(VALUE_HIDDEN), v2W: take(VALUE_HIDDEN), v2B: take(1),
  };
  if (offset !== data.length) throw new Error('The weights file does not match the network shape.');
  return { dim, heads, ffn, data, tensors };
}

/**
 * Runs Wren on the GPU for up to `maxBatch` boards a call. Throws when WebGPU is missing.
 * With `half`, matrix multiplies use float16 arithmetic on GPUs with the shader-f16 feature.
 */
export async function createGpuNetwork(bytes, maxBatch, { half = false } = {}) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('This browser has no WebGPU adapter.');
  const useHalf = half && adapter.features.has('shader-f16');
  const device = await adapter.requestDevice({ requiredFeatures: useHalf ? ['shader-f16'] : [] });
  const { dim, heads, ffn, data, tensors } = parseWeights(bytes);

  const STORAGE = GPUBufferUsage.STORAGE;
  const weights = device.createBuffer({ size: data.byteLength, usage: STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(weights, 0, data);
  const buffer = (floats, usage = STORAGE) => device.createBuffer({ size: floats * 4, usage });
  const tokens = maxBatch * TOKENS;
  const input = buffer(maxBatch * INPUT_WORDS, STORAGE | GPUBufferUsage.COPY_DST);
  const x = buffer(tokens * dim);
  const xn = buffer(tokens * dim);
  const wide = buffer(tokens * Math.max(3 * dim, ffn));
  const att = buffer(tokens * dim);
  const policy = buffer(maxBatch * NUM_MOVES, STORAGE | GPUBufferUsage.COPY_SRC);
  const value = buffer(maxBatch, STORAGE | GPUBufferUsage.COPY_SRC);
  // Two readback slots let one call compute while the previous call's results are read.
  const READ = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
  const slots = [0, 1].map(() => ({ policy: buffer(maxBatch * NUM_MOVES, READ), value: buffer(maxBatch, READ), done: Promise.resolve() }));
  let turn = 0;

  const pipelines = new Map();
  const pipeline = (code) => {
    if (!pipelines.has(code)) {
      pipelines.set(code, device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } }));
    }
    return pipelines.get(code);
  };
  const resource = (entry) => (entry instanceof GPUBuffer ? { buffer: entry } : { buffer: weights, offset: entry.offset, size: entry.size });
  // Each step is a pipeline, its bindings and its workgroup count as a function of the batch size.
  const steps = [];
  const step = (code, bindings, groups) => {
    const p = pipeline(code);
    const bindGroup = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bindings.map((entry, binding) => ({ binding, resource: resource(entry) })) });
    steps.push({ pipeline: p, bindGroup, groups });
  };
  const rows = (n) => [n * TOKENS];
  const matmul = (a, w, b, c, n, k, mode) => step(matmulShader(n, k, mode, useHalf), [a, w, b, c], (batch) => [n / 64, batch]);

  const t = tensors;
  step(embedShader(dim), [input, t.piece, t.square, t.ep, t.castW, t.castB, x], rows);
  for (const layer of t.layers) {
    step(layerNormShader(dim), [x, layer.ln1g, layer.ln1b, xn], rows);
    matmul(xn, layer.qkvW, layer.qkvB, wide, 3 * dim, dim, 0);
    step(attentionShader(dim, heads), [wide, att], (batch) => [batch * heads]);
    matmul(att, layer.projW, layer.projB, x, dim, dim, 2);
    step(layerNormShader(dim), [x, layer.ln2g, layer.ln2b, xn], rows);
    matmul(xn, layer.ff1W, layer.ff1B, wide, ffn, dim, 1);
    matmul(wide, layer.ff2W, layer.ff2B, x, dim, ffn, 2);
  }
  step(layerNormShader(dim), [x, t.normg, t.normb, xn], rows);
  matmul(xn, t.qkW, t.qkB, wide, 2 * dim, dim, 0);
  step(policyShader(dim), [wide, policy], (batch) => [batch * TOKENS]);
  step(promoShader(dim), [xn, t.promoW, t.promoB, policy], (batch) => [batch]);
  step(valueShader(dim), [xn, t.v1W, t.v1B, t.v2W, t.v2B, value], (batch) => [batch]);

  async function run(boards, slot) {
    const count = boards.length;
    if (count > maxBatch) throw new Error(`At most ${maxBatch} boards fit in one network call.`);
    const words = new Uint32Array(count * INPUT_WORDS);
    boards.forEach((board, i) => {
      words.set(board.pieces, i * INPUT_WORDS);
      words[i * INPUT_WORDS + 64] = board.castling;
      words[i * INPUT_WORDS + 65] = board.ep;
    });
    // Queue operations run in order, so the input and activation buffers are free once earlier submissions finish.
    device.queue.writeBuffer(input, 0, words);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const { pipeline: p, bindGroup, groups } of steps) {
      pass.setPipeline(p);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(...groups(count));
    }
    pass.end();
    const policyBytes = count * NUM_MOVES * 4;
    encoder.copyBufferToBuffer(policy, 0, slot.policy, 0, policyBytes);
    encoder.copyBufferToBuffer(value, 0, slot.value, 0, count * 4);
    device.queue.submit([encoder.finish()]);
    await Promise.all([slot.policy.mapAsync(GPUMapMode.READ, 0, policyBytes), slot.value.mapAsync(GPUMapMode.READ, 0, count * 4)]);
    const result = {
      policy: new Float32Array(slot.policy.getMappedRange(0, policyBytes).slice(0)),
      value: new Float32Array(slot.value.getMappedRange(0, count * 4).slice(0)),
    };
    slot.policy.unmap();
    slot.value.unmap();
    return result;
  }

  return {
    // Up to two calls overlap; a third waits for the readback slot it shares with the first.
    async run(boards) {
      const slot = slots[turn++ % slots.length];
      const previous = slot.done;
      let release;
      slot.done = new Promise((resolve) => (release = resolve));
      try {
        await previous;
        return await run(boards, slot);
      } finally {
        release();
      }
    },
  };
}
