import { GPTModel, generateTextSimple } from "../src/ch04.js";
import { decodeIds, encodeText, getGpt2Tokenizer } from "../src/tokenizer.js";
import { manualSeed, ready, tensor } from "../src/torch.js";

await ready();

const cfg = {
  vocabSize: 50257,
  contextLength: 32,
  embDim: 32,
  nHeads: 4,
  nLayers: 2,
  dropRate: 0,
  qkvBias: false,
};

manualSeed(123);
const model = new GPTModel(cfg);
model.eval();

const tokenizer = getGpt2Tokenizer();
const start = "Hello, I am";
const idx = tensor([encodeText(tokenizer, start)], "int32");
const out = generateTextSimple(model, idx, 10, cfg.contextLength);

console.log("Input:", start);
console.log("Output tokens:", Array.from(out.dataSync()));
console.log("Output text:", decodeIds(tokenizer, out.dataSync()));

idx.dispose();
out.dispose();
