// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Node.js port of the tensor, module, and optimizer pieces used by
// "Build a Large Language Model From Scratch".

import * as tf from "@tensorflow/tfjs";

let rngState = 123;
let recording = 0;
let paramId = 0;

export async function ready() {
  await tf.ready();
}

export function manualSeed(seed) {
  rngState = seed >>> 0;
}

export function rand() {
  rngState |= 0;
  rngState = (rngState + 0x6d2b79f5) | 0;
  let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function normalSample() {
  const u1 = Math.max(rand(), 1e-12);
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function numel(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

function uniformArray(lo, hi, shape) {
  const data = new Float32Array(numel(shape));
  for (let i = 0; i < data.length; i++) data[i] = lo + rand() * (hi - lo);
  return data;
}

function normalArray(mean, std, shape) {
  const data = new Float32Array(numel(shape));
  for (let i = 0; i < data.length; i++) data[i] = mean + normalSample() * std;
  return data;
}

function kaimingUniform(fanIn, shape) {
  const bound = 1 / Math.sqrt(fanIn);
  return uniformArray(-bound, bound, shape);
}

export function isRecording() {
  return recording > 0;
}

function beginRecording() {
  recording += 1;
}

function endRecording() {
  recording -= 1;
}

function unwrap(value) {
  if (value instanceof Tensor) return value.data;
  if (value instanceof Parameter) return value.data;
  return value;
}

export class Tensor {
  constructor(data) {
    this.data = data;
  }

  get shape() {
    return this.data.shape;
  }

  get dtype() {
    return this.data.dtype;
  }

  numel() {
    return numel(this.shape);
  }

  dispose() {
    if (this.data && !this.data.isDisposed) this.data.dispose();
  }

  dataSync() {
    return this.data.dataSync();
  }

  item() {
    return this.data.dataSync()[0];
  }

  tolist() {
    return Array.from(this.data.dataSync());
  }

  to() {
    return this;
  }

  clone() {
    return new Tensor(this.data.clone());
  }

  get T() {
    const rank = this.shape.length;
    if (rank < 2) throw new Error("T requires a tensor of rank 2 or higher");
    const perm = [...Array(rank).keys()];
    const i = rank - 2;
    const j = rank - 1;
    [perm[i], perm[j]] = [perm[j], perm[i]];
    return new Tensor(tf.transpose(this.data, perm));
  }

  transpose(dim0, dim1) {
    const perm = [...Array(this.shape.length).keys()];
    [perm[dim0], perm[dim1]] = [perm[dim1], perm[dim0]];
    return new Tensor(tf.transpose(this.data, perm));
  }

  permute(order) {
    return new Tensor(tf.transpose(this.data, order));
  }

  view(shape) {
    return new Tensor(tf.reshape(this.data, shape));
  }

  reshape(shape) {
    return this.view(shape);
  }

  matmul(other) {
    return new Tensor(tf.matMul(this.data, unwrap(other)));
  }

  add(other) {
    return new Tensor(tf.add(this.data, unwrap(other)));
  }

  sub(other) {
    return new Tensor(tf.sub(this.data, unwrap(other)));
  }

  mul(other) {
    return new Tensor(tf.mul(this.data, unwrap(other)));
  }

  div(other) {
    return new Tensor(tf.div(this.data, unwrap(other)));
  }

  softmax(dim = -1) {
    const axis = dim < 0 ? this.shape.length + dim : dim;
    return new Tensor(tf.softmax(this.data, axis));
  }

  max(dim = null, keepdim = false) {
    if (dim == null) return new Tensor(tf.max(this.data));
    const axis = dim < 0 ? this.shape.length + dim : dim;
    let reduced = tf.max(this.data, axis);
    if (keepdim) reduced = tf.expandDims(reduced, axis);
    return new Tensor(reduced);
  }

  lt(other) {
    if (other instanceof Tensor || other instanceof Parameter) {
      return new Tensor(tf.less(this.data, unwrap(other)));
    }
    return new Tensor(tf.tidy(() => tf.less(this.data, tf.scalar(other))));
  }

  maskedFill(mask, value) {
    const maskData = mask.data.dtype === "bool" ? mask.data : tf.cast(mask.data, "bool");
    return new Tensor(tf.tidy(() => tf.where(maskData, tf.fill(this.shape, value), this.data)));
  }

  slice(begin, size) {
    return new Tensor(this.data.slice(begin, size));
  }

  squeeze(dims) {
    return new Tensor(tf.squeeze(this.data, dims));
  }

  unsqueeze(dim) {
    return new Tensor(tf.expandDims(this.data, dim));
  }

  bool() {
    return new Tensor(tf.cast(this.data, "bool"));
  }

  flatten(start = 0, end = -1) {
    const rank = this.shape.length;
    const last = end < 0 ? rank + end : end;
    const outer = this.shape.slice(0, start);
    const inner = this.shape.slice(last + 1);
    const mid = numel(this.shape.slice(start, last + 1));
    return this.view([...outer, mid, ...inner]);
  }
}

export class Parameter {
  constructor(values, shape) {
    const initial = tf.tensor(values, shape, "float32");
    this.variable = tf.variable(initial, true, `p${paramId++}`);
    this.grad = null;
  }

  get shape() {
    return this.variable.shape;
  }

  get data() {
    return this.variable;
  }

  dataSync() {
    return this.variable.dataSync();
  }

  assign(values, shape = this.shape) {
    const next = tf.tensor(values, shape, "float32");
    this.variable.assign(next);
    next.dispose();
  }
}

export function applyForward(compute) {
  if (isRecording()) return compute();
  return new Tensor(tf.tidy(() => compute().data));
}

export class Module {
  constructor() {
    this.training = true;
    this.deviceName = "cpu";
    this._params = [];
    this._children = new Map();
  }

  addParam(name, param) {
    this._params.push([name, param]);
  }

  addChild(name, module) {
    this._children.set(name, module);
    this[name] = module;
  }

  setChild(name, module) {
    this._children.set(name, module);
    this[name] = module;
    if (/^\d+$/.test(name)) this[Number(name)] = module;
  }

  namedChildren() {
    return [...this._children.entries()];
  }

  parameters() {
    const out = this._params.map(([, param]) => param);
    for (const child of this._children.values()) out.push(...child.parameters());
    return out;
  }

  namedParameters(prefix = "") {
    const out = this._params.map(([name, param]) => [`${prefix}${name}`, param]);
    for (const [name, child] of this._children.entries()) {
      out.push(...child.namedParameters(`${prefix}${name}.`));
    }
    return out;
  }

  train() {
    this.training = true;
    for (const child of this._children.values()) child.train();
    return this;
  }

  eval() {
    this.training = false;
    for (const child of this._children.values()) child.eval();
    return this;
  }

  to(device) {
    this.deviceName = device;
    for (const child of this._children.values()) child.to(device);
    return this;
  }

  forward() {
    throw new Error(`${this.constructor.name} must implement forward()`);
  }
}

export class Linear extends Module {
  constructor(inFeatures, outFeatures, { bias = true } = {}) {
    super();
    this.inFeatures = inFeatures;
    this.outFeatures = outFeatures;
    this.weight = new Parameter(kaimingUniform(inFeatures, [outFeatures, inFeatures]), [outFeatures, inFeatures]);
    this.addParam("weight", this.weight);
    if (bias) {
      const bound = 1 / Math.sqrt(inFeatures);
      this.bias = new Parameter(uniformArray(-bound, bound, [outFeatures]), [outFeatures]);
      this.addParam("bias", this.bias);
    } else {
      this.bias = null;
    }
  }

  forward(x) {
    return applyForward(() => {
      const last = x.shape[x.shape.length - 1];
      const flat = tf.reshape(x.data, [-1, last]);
      let y = tf.matMul(flat, this.weight.data, false, true);
      if (this.bias) y = tf.add(y, this.bias.data);
      return new Tensor(tf.reshape(y, [...x.shape.slice(0, -1), this.outFeatures]));
    });
  }
}

export class Embedding extends Module {
  constructor(numEmbeddings, embeddingDim) {
    super();
    this.numEmbeddings = numEmbeddings;
    this.embeddingDim = embeddingDim;
    this.weight = new Parameter(normalArray(0, 1, [numEmbeddings, embeddingDim]), [numEmbeddings, embeddingDim]);
    this.addParam("weight", this.weight);
  }

  forward(indices) {
    return applyForward(() => new Tensor(tf.gather(this.weight.data, indices.data)));
  }
}

export class Dropout extends Module {
  constructor(p = 0.5) {
    super();
    this.p = p;
  }

  forward(x) {
    return applyForward(() => {
      if (!this.training || this.p === 0) return x;
      const keep = new Float32Array(x.numel());
      for (let i = 0; i < keep.length; i++) keep[i] = rand() >= this.p ? 1 : 0;
      const mask = tf.tensor(keep, x.shape, "float32");
      const scaled = tf.mul(tf.mul(x.data, mask), 1 / (1 - this.p));
      return new Tensor(scaled);
    });
  }
}

export class ReLU extends Module {
  forward(x) {
    return applyForward(() => new Tensor(tf.relu(x.data)));
  }
}

export class Sequential extends Module {
  constructor(layers) {
    super();
    this.layers = layers;
    this.length = layers.length;
    layers.forEach((layer, i) => {
      this[i] = layer;
      this.addChild(String(i), layer);
    });
  }

  forward(x) {
    return applyForward(() => {
      let y = x;
      for (let i = 0; i < this.length; i++) y = this[i].forward(y);
      return y;
    });
  }
}

export class ModuleList extends Module {
  constructor(modules) {
    super();
    this.length = modules.length;
    modules.forEach((module, i) => {
      this[i] = module;
      this.addChild(String(i), module);
    });
  }

  *[Symbol.iterator]() {
    for (let i = 0; i < this.length; i++) yield this[i];
  }
}

export function tensor(data, dtype = "float32") {
  if (data instanceof Tensor) return data;
  return new Tensor(tf.tensor(data, undefined, dtype));
}

export function zeros(shape) {
  return new Tensor(tf.zeros(shape));
}

export function ones(shape) {
  return new Tensor(tf.ones(shape));
}

export function randTensor(shape) {
  return new Tensor(tf.tensor(uniformArray(0, 1, shape), shape, "float32"));
}

export function arange(n) {
  return new Tensor(tf.range(0, n, 1, "int32"));
}

export function stack(tensors, axis = 0) {
  return new Tensor(tf.stack(tensors.map((t) => t.data), axis));
}

export function cat(tensors, dim = 0) {
  return new Tensor(tf.concat(tensors.map((t) => t.data), dim));
}

export function softmax(t, dim = -1) {
  return t.softmax(dim);
}

export function argmax(t, dim = -1, keepdim = false) {
  const axis = dim < 0 ? t.shape.length + dim : dim;
  let out = tf.argMax(t.data, axis);
  if (keepdim) out = tf.expandDims(out, axis);
  return new Tensor(out);
}

export function causalMask(n) {
  const data = new Uint8Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) data[i * n + j] = j > i ? 1 : 0;
  }
  return new Tensor(tf.tensor(data, [n, n], "bool"));
}

export function where(condition, a, b) {
  const cond = condition.data;
  const aa = a instanceof Tensor ? a.data : tf.cast(tf.fill(cond.shape, a), "float32");
  const bb = b instanceof Tensor ? b.data : tf.cast(tf.fill(cond.shape, b), "float32");
  const out = tf.where(cond, aa, bb);
  if (!(a instanceof Tensor)) aa.dispose();
  if (!(b instanceof Tensor)) bb.dispose();
  return new Tensor(out);
}

export function topk(t, k) {
  const values = t.dataSync();
  const last = t.shape[t.shape.length - 1];
  const rows = values.length / last;
  const out = new Float32Array(rows * k);
  for (let r = 0; r < rows; r++) {
    const row = Array.from(values.subarray(r * last, (r + 1) * last));
    row.sort((a, b) => b - a);
    for (let i = 0; i < k; i++) out[r * k + i] = row[i];
  }
  return new Tensor(tf.tensor(out, [...t.shape.slice(0, -1), k], "float32"));
}

export function multinomial(probs, numSamples = 1) {
  const data = probs.dataSync();
  const batch = probs.shape[0];
  const classes = probs.shape[1];
  const out = new Int32Array(batch * numSamples);
  for (let b = 0; b < batch; b++) {
    for (let s = 0; s < numSamples; s++) {
      let r = rand();
      let cum = 0;
      let pick = classes - 1;
      for (let c = 0; c < classes; c++) {
        cum += data[b * classes + c];
        if (r <= cum) {
          pick = c;
          break;
        }
      }
      out[b * numSamples + s] = pick;
    }
  }
  return new Tensor(tf.tensor(out, [batch, numSamples], "int32"));
}

export function equal(a, b) {
  return tf.all(tf.equal(a.data, b.data)).dataSync()[0] === 1;
}

export function noGrad(fn) {
  return fn();
}

function sparseCrossEntropy(logits, targets) {
  const vocab = logits.shape[logits.shape.length - 1];
  const flatLogits = tf.reshape(logits, [-1, vocab]);
  const flatTargets = tf.cast(tf.reshape(targets, [-1]), "int32");
  const ignore = tf.scalar(-100, "int32");
  const mask = tf.cast(tf.notEqual(flatTargets, ignore), "float32");
  const safe = tf.cast(tf.where(tf.equal(flatTargets, ignore), tf.zerosLike(flatTargets), flatTargets), "int32");
  const onehot = tf.oneHot(safe, vocab);
  const logProbs = tf.logSoftmax(flatLogits);
  const nll = tf.neg(tf.sum(tf.mul(onehot, logProbs), -1));
  const denom = tf.maximum(tf.sum(mask), tf.scalar(1));
  return tf.div(tf.sum(tf.mul(nll, mask)), denom);
}

export class Loss {
  constructor(replay, params) {
    this.replay = replay;
    this.params = params;
    this.value = null;
  }

  item() {
    if (this.value == null) {
      const scalar = tf.tidy(this.replay);
      this.value = scalar.dataSync()[0];
      scalar.dispose();
    }
    return this.value;
  }

  backward() {
    beginRecording();
    try {
      const { value, grads } = tf.variableGrads(this.replay);
      this.value = value.dataSync()[0];
      value.dispose();
      const used = new Set();
      for (const param of this.params) {
        const grad = grads[param.variable.name];
        if (!grad) continue;
        used.add(param.variable.name);
        if (param.grad) {
          const summed = tf.add(param.grad, grad);
          param.grad.dispose();
          grad.dispose();
          param.grad = summed;
        } else {
          param.grad = grad;
        }
      }
      for (const [name, grad] of Object.entries(grads)) {
        if (!used.has(name)) grad.dispose();
      }
    } finally {
      endRecording();
    }
  }
}

export function crossEntropy(logits, targets, params = []) {
  const replay = () => sparseCrossEntropy(logits.data, targets.data);
  return new Loss(replay, params);
}

export function crossEntropyFromModel(model, inputBatch, targetBatch) {
  const replay = () => {
    const logits = model.forward(inputBatch);
    return sparseCrossEntropy(logits.data, targetBatch.data);
  };
  return new Loss(replay, model.parameters());
}

export function crossEntropyFromModelLastToken(model, inputBatch, targetBatch) {
  const replay = () => {
    const logits = model.forward(inputBatch);
    const last = tf.squeeze(tf.slice(logits.data, [0, logits.shape[1] - 1, 0], [-1, 1, -1]), [1]);
    return sparseCrossEntropy(last, targetBatch.data);
  };
  return new Loss(replay, model.parameters());
}

export class AdamW {
  constructor(params, { lr = 1e-3, betas = [0.9, 0.999], eps = 1e-8, weightDecay = 0 } = {}) {
    this.params = [...params];
    this.paramGroups = [{ lr, params: this.params }];
    this.betas = betas;
    this.eps = eps;
    this.weightDecay = weightDecay;
    this.t = 0;
    this.state = new Map();
  }

  zeroGrad() {
    for (const param of this.params) {
      if (param.grad) {
        param.grad.dispose();
        param.grad = null;
      }
    }
  }

  step() {
    this.t += 1;
    const lr = this.paramGroups[0].lr;
    const [beta1, beta2] = this.betas;
    for (const param of this.params) {
      if (!param.grad) continue;
      if (!this.state.has(param)) {
        this.state.set(param, {
          m: tf.zeros(param.shape),
          v: tf.zeros(param.shape),
        });
      }
      const state = this.state.get(param);
      const grad = param.grad;
      const m = state.m.mul(beta1).add(grad.mul(1 - beta1));
      const v = state.v.mul(beta2).add(grad.square().mul(1 - beta2));
      const mhat = m.div(1 - beta1 ** this.t);
      const vhat = v.div(1 - beta2 ** this.t);
      const denom = vhat.sqrt().add(this.eps);
      let update = mhat.div(denom).mul(lr);
      if (this.weightDecay) update = update.add(param.variable.mul(lr * this.weightDecay));
      const next = param.variable.sub(update);
      param.variable.assign(next);
      state.m.dispose();
      state.v.dispose();
      mhat.dispose();
      vhat.dispose();
      denom.dispose();
      update.dispose();
      next.dispose();
      state.m = m;
      state.v = v;
    }
  }
}

export class Adam extends AdamW {}

export function clipGradNorm(params, maxNorm) {
  let sumSq = 0;
  for (const param of params) {
    if (!param.grad) continue;
    sumSq += param.grad.square().sum().dataSync()[0];
  }
  const norm = Math.sqrt(sumSq);
  const coef = maxNorm / (norm + 1e-6);
  if (coef < 1) {
    for (const param of params) {
      if (!param.grad) continue;
      const scaled = param.grad.mul(coef);
      param.grad.dispose();
      param.grad = scaled;
    }
  }
  return norm;
}

export function saveModel(model, filePath, fs) {
  const payload = {};
  for (const [name, param] of model.namedParameters()) {
    payload[name] = { shape: param.shape, data: Array.from(param.dataSync()) };
  }
  fs.writeFileSync(filePath, JSON.stringify(payload));
}

export function loadModel(model, filePath, fs) {
  const payload = JSON.parse(fs.readFileSync(filePath, "utf8"));
  for (const [name, param] of model.namedParameters()) {
    const entry = payload[name];
    if (!entry) throw new Error(`Missing parameter ${name}`);
    param.assign(Float32Array.from(entry.data), entry.shape);
  }
}

export function device(name = "cpu") {
  return name;
}

export function cudaIsAvailable() {
  return false;
}

export const nn = {
  Module,
  Linear,
  Embedding,
  Dropout,
  ReLU,
  Sequential,
  ModuleList,
  Parameter,
};

export const optim = { Adam, AdamW };
export const functional = { crossEntropy };
export { tf };
