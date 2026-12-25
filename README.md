# LLM From Scratch (Node.js)

Node.js port of the main package code from Sebastian Raschka's [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch).

The original Python uses PyTorch. This port keeps the same chapter structure and implements the tensor, module, and optimizer pieces the GPT code needs on top of TensorFlow.js.

## What is included

- Chapter 2: GPT dataset and dataloader
- Chapter 3: self-attention and multi-head attention
- Chapter 4: GPT model and greedy generation
- Chapter 5: training, sampling, and GPT-2 weight loading
- Chapter 6: spam classification helpers
- Chapter 7: instruction dataset, collate, and Ollama scoring helpers
- Appendix A: toy neural network
- Appendix D: warmup and cosine learning-rate schedule
- Appendix E: LoRA

Notebook walkthroughs, Streamlit/Chainlit UIs, KV-cache variants, and the Llama 3 / Qwen3 bonus models are not ported.

Python names use `snake_case`. This port uses `camelCase` (`emb_dim` → `embDim`, `GPTDatasetV1`, `createDataloaderV1`).

## Setup

```bash
npm install
npm test
```

## Run

```bash
npm run demo
npm run train:tiny
```

`npm run demo` builds a small untrained GPT and prints generated tokens. `npm run train:tiny` trains that small model for two epochs on a short paragraph.

## Usage

```javascript
import {
  GPTModel,
  createDataloaderV1,
  generateTextSimple,
  getGpt2Tokenizer,
  manualSeed,
  ready,
  tensor,
} from "./src/index.js";
import { encodeText } from "./src/tokenizer.js";

await ready();
manualSeed(123);

const cfg = {
  vocabSize: 50257,
  contextLength: 32,
  embDim: 32,
  nHeads: 4,
  nLayers: 2,
  dropRate: 0.1,
  qkvBias: false,
};

const model = new GPTModel(cfg);
model.eval();
const tokenizer = getGpt2Tokenizer();
const idx = tensor([encodeText(tokenizer, "Hello, I am")], "int32");
const out = generateTextSimple(model, idx, 10, cfg.contextLength);
```

GPT-2 checkpoints are loaded from Hugging Face safetensors:

```javascript
import { GPTModel } from "./src/ch04.js";
import { downloadAndLoadGpt2, gptConfigFromSettings, loadWeightsIntoGpt } from "./src/ch05.js";

const { settings, params } = await downloadAndLoadGpt2("124M", "gpt2");
const model = new GPTModel(gptConfigFromSettings(settings));
loadWeightsIntoGpt(model, params);
```

The 124M download is large. The tests use a tiny random model and do not download weights.

## Notes

- Computation runs on the TensorFlow.js CPU backend.
- Weight initialization uses a seeded generator, so results are repeatable inside this port and will not match PyTorch bit-for-bit.
- `loss.backward()` recomputes the forward pass inside the gradient tape. Call `backward()` before `optimizer.step()`.
- Call `await ready()` before creating a model.

## License

Apache License 2.0. The original code is Copyright Sebastian Raschka.
