// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import fs from "node:fs";
import path from "node:path";

import { generateTextSimple } from "./ch04.js";
import { decodeIds, encodeText } from "./tokenizer.js";
import {
  Tensor,
  argmax,
  crossEntropyFromModel,
  multinomial,
  tensor,
  topk,
  where,
} from "./torch.js";
import { assign, downloadFile, loadSafetensors, splitLast, transpose2d } from "./weights.js";
import * as tf from "@tensorflow/tfjs";

function disposeBatch(inputBatch, targetBatch) {
  inputBatch?.dispose?.();
  targetBatch?.dispose?.();
}

export function generate(model, idx, maxNewTokens, contextSize, temperature = 0, topK = null, eosId = null) {
  let current = idx.data.clone();
  for (let step = 0; step < maxNewTokens; step++) {
    const next = sampleNext(model, current, contextSize, temperature, topK);
    if (eosId != null && next.dataSync().every((id) => id === eosId)) {
      next.dispose();
      break;
    }
    const updated = tf.concat([current, next.data], 1);
    next.dispose();
    current.dispose();
    current = updated;
  }
  return new Tensor(current);
}

function sampleNext(model, current, contextSize, temperature, topK) {
  const logits = tf.tidy(() => {
    const tLen = current.shape[1];
    const start = Math.max(0, tLen - contextSize);
    const cond = current.slice([0, start], [current.shape[0], tLen - start]);
    const all = model.forward(new Tensor(cond)).data;
    return tf.squeeze(tf.slice(all, [0, all.shape[1] - 1, 0], [-1, 1, -1]), [1]);
  });

  let filtered = new Tensor(logits);
  if (topK != null) {
    const topValues = topk(filtered, topK);
    const minVal = topValues.slice([0, topK - 1], [-1, 1]);
    filtered = where(filtered.lt(minVal), Number.NEGATIVE_INFINITY, filtered);
    topValues.dispose();
    minVal.dispose();
  }

  if (temperature > 0) {
    const scaled = filtered.div(temperature);
    const centered = scaled.sub(scaled.max(-1, true));
    const probs = centered.softmax(-1);
    const sampled = multinomial(probs, 1);
    logits.dispose();
    scaled.dispose();
    centered.dispose();
    probs.dispose();
    return sampled;
  }

  const sampled = argmax(filtered, -1, true);
  logits.dispose();
  return sampled;
}

export function trainModelSimple(model, trainLoader, valLoader, optimizer, device, numEpochs, evalFreq, evalIter, startContext, tokenizer) {
  const trainLosses = [];
  const valLosses = [];
  const trackTokensSeen = [];
  let tokensSeen = 0;
  let globalStep = -1;

  for (let epoch = 0; epoch < numEpochs; epoch++) {
    model.train();
    for (const [inputBatch, targetBatch] of trainLoader) {
      optimizer.zeroGrad();
      const loss = calcLossBatch(inputBatch, targetBatch, model, device);
      loss.backward();
      optimizer.step();
      tokensSeen += inputBatch.numel();
      globalStep += 1;

      if (globalStep % evalFreq === 0) {
        const [trainLoss, valLoss] = evaluateModel(model, trainLoader, valLoader, device, evalIter);
        trainLosses.push(trainLoss);
        valLosses.push(valLoss);
        trackTokensSeen.push(tokensSeen);
        console.log(
          `Ep ${epoch + 1} (Step ${String(globalStep).padStart(6, "0")}): `
          + `Train loss ${trainLoss.toFixed(3)}, Val loss ${valLoss.toFixed(3)}`,
        );
      }
      disposeBatch(inputBatch, targetBatch);
    }
    generateAndPrintSample(model, tokenizer, device, startContext);
  }

  return [trainLosses, valLosses, trackTokensSeen];
}

export function evaluateModel(model, trainLoader, valLoader, device, evalIter) {
  model.eval();
  const trainLoss = calcLossLoader(trainLoader, model, device, evalIter);
  const valLoss = calcLossLoader(valLoader, model, device, evalIter);
  model.train();
  return [trainLoss, valLoss];
}

export function generateAndPrintSample(model, tokenizer, device, startContext) {
  model.eval();
  const contextSize = model.posEmb.weight.shape[0];
  const encoded = textToTokenIds(startContext, tokenizer).to(device);
  const tokenIds = generateTextSimple(model, encoded, 50, contextSize);
  const decoded = tokenIdsToText(tokenIds, tokenizer);
  console.log(decoded.replaceAll("\n", " "));
  encoded.dispose();
  tokenIds.dispose();
  model.train();
}

export function assignWeight(left, right) {
  return assign(left, right);
}

export function loadWeightsIntoGpt(gpt, params) {
  assign(gpt.posEmb.weight, params.wpe);
  assign(gpt.tokEmb.weight, params.wte);

  for (let b = 0; b < params.blocks.length; b++) {
    const [qW, kW, vW] = splitLast(params.blocks[b].attn.c_attn.w, 3);
    assign(gpt.trfBlocks[b].att.WQuery.weight, transpose2d(qW));
    assign(gpt.trfBlocks[b].att.WKey.weight, transpose2d(kW));
    assign(gpt.trfBlocks[b].att.WValue.weight, transpose2d(vW));

    const [qB, kB, vB] = splitLast(params.blocks[b].attn.c_attn.b, 3);
    assign(gpt.trfBlocks[b].att.WQuery.bias, qB);
    assign(gpt.trfBlocks[b].att.WKey.bias, kB);
    assign(gpt.trfBlocks[b].att.WValue.bias, vB);

    assign(gpt.trfBlocks[b].att.outProj.weight, transpose2d(params.blocks[b].attn.c_proj.w));
    assign(gpt.trfBlocks[b].att.outProj.bias, params.blocks[b].attn.c_proj.b);

    assign(gpt.trfBlocks[b].ff.layers[0].weight, transpose2d(params.blocks[b].mlp.c_fc.w));
    assign(gpt.trfBlocks[b].ff.layers[0].bias, params.blocks[b].mlp.c_fc.b);
    assign(gpt.trfBlocks[b].ff.layers[2].weight, transpose2d(params.blocks[b].mlp.c_proj.w));
    assign(gpt.trfBlocks[b].ff.layers[2].bias, params.blocks[b].mlp.c_proj.b);

    assign(gpt.trfBlocks[b].norm1.scale, params.blocks[b].ln_1.g);
    assign(gpt.trfBlocks[b].norm1.shift, params.blocks[b].ln_1.b);
    assign(gpt.trfBlocks[b].norm2.scale, params.blocks[b].ln_2.g);
    assign(gpt.trfBlocks[b].norm2.shift, params.blocks[b].ln_2.b);
  }

  assign(gpt.finalNorm.scale, params.g);
  assign(gpt.finalNorm.shift, params.b);
  assign(gpt.outHead.weight, params.wte);
}

export function textToTokenIds(text, tokenizer) {
  return tensor([encodeText(tokenizer, text)], "int32");
}

export function tokenIdsToText(tokenIds, tokenizer) {
  return decodeIds(tokenizer, tokenIds.dataSync());
}

export function calcLossBatch(inputBatch, targetBatch, model, device) {
  const inputs = inputBatch.to(device);
  const targets = targetBatch.to(device);
  return crossEntropyFromModel(model, inputs, targets);
}

export function calcLossLoader(dataLoader, model, device, numBatches = null) {
  if (dataLoader.length === 0) return Number.NaN;
  let limit = numBatches == null ? dataLoader.length : Math.min(numBatches, dataLoader.length);
  let total = 0;
  let i = 0;
  for (const [inputBatch, targetBatch] of dataLoader) {
    if (i < limit) {
      total += calcLossBatch(inputBatch, targetBatch, model, device).item();
    }
    disposeBatch(inputBatch, targetBatch);
    i += 1;
    if (i >= limit) break;
  }
  return total / limit;
}

export function plotLosses(epochsSeen, tokensSeen, trainLosses, valLosses, filePath = "loss-plot.svg") {
  void tokensSeen;
  writeLossSvg(filePath, epochsSeen, trainLosses, valLosses);
  console.log(`Saved ${filePath}`);
}

function writeLossSvg(filePath, xs, train, val) {
  const width = 640;
  const height = 360;
  const pad = 48;
  const all = [...train, ...val];
  const minY = Math.min(...all);
  const maxY = Math.max(...all);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const xScale = (x) => pad + ((x - minX) / Math.max(maxX - minX, 1e-9)) * (width - 2 * pad);
  const yScale = (y) => height - pad - ((y - minY) / Math.max(maxY - minY, 1e-9)) * (height - 2 * pad);
  const line = (values, color, dash) => {
    const points = values.map((y, i) => `${xScale(xs[i]).toFixed(1)},${yScale(y).toFixed(1)}`).join(" ");
    return `<polyline fill="none" stroke="${color}" stroke-width="2" ${dash ? 'stroke-dasharray="6 4"' : ""} points="${points}" />`;
  };
  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="100%" height="100%" fill="#fff"/>
  <text x="${width / 2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="16">Loss</text>
  ${line(train, "#1f4e79", false)}
  ${line(val, "#c0392b", true)}
  <text x="${pad}" y="${height - 16}" font-family="sans-serif" font-size="12">Epochs</text>
  <text x="${width - 180}" y="${height - 16}" font-family="sans-serif" font-size="12" fill="#1f4e79">Training loss</text>
  <text x="${width - 90}" y="${height - 16}" font-family="sans-serif" font-size="12" fill="#c0392b">Validation loss</text>
</svg>
`;
  fs.writeFileSync(filePath, svg);
}

const GPT2_REPOS = {
  "124M": "openai-community/gpt2",
  "355M": "openai-community/gpt2-medium",
  "774M": "openai-community/gpt2-large",
  "1558M": "openai-community/gpt2-xl",
};

export async function downloadAndLoadGpt2(modelSize, modelsDir) {
  if (!(modelSize in GPT2_REPOS)) {
    throw new Error(`Model size not in ${Object.keys(GPT2_REPOS)}`);
  }
  const modelDir = path.join(modelsDir, modelSize);
  fs.mkdirSync(modelDir, { recursive: true });
  const repo = GPT2_REPOS[modelSize];
  const configPath = path.join(modelDir, "config.json");
  const weightsPath = path.join(modelDir, "model.safetensors");
  await downloadFile(`https://huggingface.co/${repo}/resolve/main/config.json`, configPath);
  await downloadFile(`https://huggingface.co/${repo}/resolve/main/model.safetensors`, weightsPath);

  const config = JSON.parse(fs.readFileSync(configPath, "utf8"));
  const settings = {
    n_vocab: config.vocab_size,
    n_ctx: config.n_positions,
    n_embd: config.n_embd,
    n_head: config.n_head,
    n_layer: config.n_layer,
  };
  const params = paramsFromSafetensors(loadSafetensors(weightsPath), settings.n_layer);
  return { settings, params };
}

export function gptConfigFromSettings(settings) {
  return {
    vocabSize: settings.n_vocab,
    contextLength: settings.n_ctx,
    embDim: settings.n_embd,
    nHeads: settings.n_head,
    nLayers: settings.n_layer,
    dropRate: 0,
    qkvBias: true,
  };
}

function paramsFromSafetensors(tensors, nLayer) {
  const prefix = Object.keys(tensors).some((name) => name.startsWith("transformer.")) ? "transformer." : "";
  const get = (name) => {
    const entry = tensors[`${prefix}${name}`] ?? tensors[name];
    if (!entry) throw new Error(`Missing weight ${name}`);
    return entry;
  };
  const params = {
    wte: get("wte.weight"),
    wpe: get("wpe.weight"),
    blocks: [],
    g: get("ln_f.weight"),
    b: get("ln_f.bias"),
  };
  for (let i = 0; i < nLayer; i++) {
    params.blocks.push({
      attn: {
        c_attn: { w: get(`h.${i}.attn.c_attn.weight`), b: get(`h.${i}.attn.c_attn.bias`) },
        c_proj: { w: get(`h.${i}.attn.c_proj.weight`), b: get(`h.${i}.attn.c_proj.bias`) },
      },
      mlp: {
        c_fc: { w: get(`h.${i}.mlp.c_fc.weight`), b: get(`h.${i}.mlp.c_fc.bias`) },
        c_proj: { w: get(`h.${i}.mlp.c_proj.weight`), b: get(`h.${i}.mlp.c_proj.bias`) },
      },
      ln_1: { g: get(`h.${i}.ln_1.weight`), b: get(`h.${i}.ln_1.bias`) },
      ln_2: { g: get(`h.${i}.ln_2.weight`), b: get(`h.${i}.ln_2.bias`) },
    });
  }
  return params;
}
