import assert from "node:assert/strict";
import test from "node:test";

import { GPTDatasetV1 } from "../src/ch02.js";
import { MultiHeadAttention } from "../src/ch03.js";
import { GPTModel, generateTextSimple } from "../src/ch04.js";
import { calcLossBatch, loadWeightsIntoGpt } from "../src/ch05.js";
import { customCollateFn, formatInput } from "../src/ch07.js";
import { replaceLinearWithLora } from "../src/appendixE.js";
import { NeuralNetwork } from "../src/appendixA.js";
import { trimInputTensor } from "../src/generate.js";
import { AdamW, manualSeed, ready, tensor } from "../src/torch.js";
import { getGpt2Tokenizer } from "../src/tokenizer.js";

await ready();

const TINY = {
  vocabSize: 32,
  contextLength: 8,
  embDim: 16,
  nHeads: 4,
  nLayers: 2,
  dropRate: 0,
  qkvBias: true,
};

test("sliding window dataset yields shifted targets", () => {
  const tokenizer = getGpt2Tokenizer();
  const dataset = new GPTDatasetV1("The quick brown fox jumps over the lazy dog again and again.", tokenizer, 4, 2);
  assert.ok(dataset.length > 0);
  const [input, target] = dataset.get(0);
  assert.equal(input.length, 4);
  assert.deepEqual(target.slice(0, 3), input.slice(1));
});

test("causal attention does not use future tokens", () => {
  manualSeed(1);
  const attn = new MultiHeadAttention(8, 8, 4, 0, 2, false);
  attn.eval();
  const base = [];
  for (let i = 0; i < 32; i++) base.push((i % 7) / 7);
  const changed = base.slice();
  for (let i = 24; i < 32; i++) changed[i] += 0.5;
  const y1 = attn.forward(tensor([base.slice(0, 32)], "float32").view([1, 4, 8]));
  const y2 = attn.forward(tensor([changed], "float32").view([1, 4, 8]));
  const a = y1.dataSync();
  const b = y2.dataSync();
  for (let i = 0; i < 8; i++) {
    assert.ok(Math.abs(a[i] - b[i]) < 1e-5, `position 0 changed at ${i}`);
  }
  let laterDiff = 0;
  for (let i = 24; i < 32; i++) laterDiff += Math.abs(a[i] - b[i]);
  assert.ok(laterDiff > 1e-4);
});

test("GPT forward shape and generation length", () => {
  manualSeed(123);
  const model = new GPTModel(TINY);
  model.eval();
  const idx = tensor([[1, 2, 3, 4]], "int32");
  const logits = model.forward(idx);
  assert.deepEqual(logits.shape, [1, 4, TINY.vocabSize]);
  const out = generateTextSimple(model, idx, 3, TINY.contextLength);
  assert.deepEqual(out.shape, [1, 7]);
  logits.dispose();
  out.dispose();
  idx.dispose();
});

test("training step reduces loss on a repeated batch", () => {
  manualSeed(7);
  const model = new GPTModel(TINY);
  model.train();
  const optimizer = new AdamW(model.parameters(), { lr: 0.05, weightDecay: 0 });
  const inputs = tensor([[1, 2, 3, 4, 5, 6, 7, 8]], "int32");
  const targets = tensor([[2, 3, 4, 5, 6, 7, 8, 9]], "int32");
  let first = null;
  let last = null;
  for (let step = 0; step < 12; step++) {
    optimizer.zeroGrad();
    const loss = calcLossBatch(inputs, targets, model, "cpu");
    loss.backward();
    last = loss.item();
    if (first == null) first = last;
    optimizer.step();
  }
  assert.ok(Number.isFinite(first));
  assert.ok(last < first, `loss did not drop: ${first} -> ${last}`);
  inputs.dispose();
  targets.dispose();
});

test("instruction collate ignores later padding tokens", () => {
  const [inputs, targets] = customCollateFn([[1, 2], [3, 4, 5, 6]]);
  assert.deepEqual(inputs.shape, [2, 4]);
  assert.deepEqual(Array.from(targets.dataSync()), [2, 50256, -100, -100, 4, 5, 6, 50256]);
  inputs.dispose();
  targets.dispose();
});

test("format input includes instruction and optional input", () => {
  const text = formatInput({ instruction: "Summarize", input: "A story", output: "Short" });
  assert.match(text, /### Instruction:\nSummarize/);
  assert.match(text, /### Input:\nA story/);
});

test("LoRA replacement adds parameters", () => {
  manualSeed(3);
  const model = new GPTModel(TINY);
  const before = model.parameters().length;
  replaceLinearWithLora(model, 2, 4);
  assert.ok(model.parameters().length > before);
  model.eval();
  const logits = model.forward(tensor([[1, 2, 3]], "int32"));
  assert.deepEqual(logits.shape, [1, 3, TINY.vocabSize]);
  logits.dispose();
});

test("weight loading accepts GPT-2 shaped tensors", () => {
  manualSeed(4);
  const model = new GPTModel({ ...TINY, qkvBias: true });
  const emb = TINY.embDim;
  const vocab = TINY.vocabSize;
  const rand = (shape) => {
    const n = shape.reduce((a, b) => a * b, 1);
    return { shape, data: Float32Array.from({ length: n }, (_, i) => (i % 13) / 13) };
  };
  const params = {
    wte: rand([vocab, emb]),
    wpe: rand([TINY.contextLength, emb]),
    g: rand([emb]),
    b: rand([emb]),
    blocks: [{
      attn: {
        c_attn: { w: rand([emb, 3 * emb]), b: rand([3 * emb]) },
        c_proj: { w: rand([emb, emb]), b: rand([emb]) },
      },
      mlp: {
        c_fc: { w: rand([emb, 4 * emb]), b: rand([4 * emb]) },
        c_proj: { w: rand([4 * emb, emb]), b: rand([emb]) },
      },
      ln_1: { g: rand([emb]), b: rand([emb]) },
      ln_2: { g: rand([emb]), b: rand([emb]) },
    }],
  };
  // TINY has 2 layers; duplicate the block.
  params.blocks.push(structuredClone(params.blocks[0]));
  loadWeightsIntoGpt(model, params);
  assert.equal(model.tokEmb.weight.dataSync()[0], params.wte.data[0]);
});

test("MLP and context trim helpers", () => {
  const net = new NeuralNetwork(4, 3);
  const logits = net.forward(tensor([[0.1, 0.2, 0.3, 0.4]]));
  assert.deepEqual(logits.shape, [1, 3]);
  const trimmed = trimInputTensor(tensor([[1, 2, 3, 4, 5, 6]], "int32"), 4, 2);
  assert.deepEqual(trimmed.shape, [1, 3]);
  logits.dispose();
  trimmed.dispose();
});
