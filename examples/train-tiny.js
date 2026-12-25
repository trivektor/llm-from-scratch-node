import { createDataloaderV1 } from "../src/ch02.js";
import { GPTModel } from "../src/ch04.js";
import { trainModelSimple } from "../src/ch05.js";
import { getGpt2Tokenizer } from "../src/tokenizer.js";
import { AdamW, manualSeed, ready } from "../src/torch.js";

await ready();

const text = [
  "Every effort moves you.",
  "Every day holds a little better version of yourself.",
  "The effort is the point.",
  "You move, and the work moves with you.",
  "Every effort moves you forward, even when the work feels slow.",
  "A little better version of yourself comes from the effort you repeat.",
  "The point of the effort is that you keep moving.",
  "You move with the work, and the work moves you.",
].join(" ");

const cfg = {
  vocabSize: 50257,
  contextLength: 8,
  embDim: 32,
  nHeads: 4,
  nLayers: 1,
  dropRate: 0,
  qkvBias: false,
};

manualSeed(123);
const model = new GPTModel(cfg);
const optimizer = new AdamW(model.parameters(), { lr: 1e-3, weightDecay: 0.01 });
const split = Math.floor(text.length * 0.8);
const trainLoader = createDataloaderV1(text.slice(0, split), {
  batchSize: 2,
  maxLength: cfg.contextLength,
  stride: cfg.contextLength,
  shuffle: true,
  dropLast: true,
});
const valLoader = createDataloaderV1(text.slice(split), {
  batchSize: 2,
  maxLength: cfg.contextLength,
  stride: cfg.contextLength,
  shuffle: false,
  dropLast: false,
});

trainModelSimple(
  model,
  trainLoader,
  valLoader,
  optimizer,
  "cpu",
  2,
  1,
  1,
  "Every effort",
  getGpt2Tokenizer(),
);
