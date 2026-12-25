// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

import { encodeText } from "./tokenizer.js";
import { argmax, crossEntropyFromModelLastToken, tensor } from "./torch.js";
import * as tf from "@tensorflow/tfjs";

function localRng(seed) {
  let state = seed >>> 0;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleRows(rows, n, seed) {
  const indices = rows.map((_, i) => i);
  const rand = localRng(seed);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  return indices.slice(0, n).map((i) => rows[i]);
}

export function parseCsv(text) {
  const rows = [];
  let row = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQuotes) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cur += c;
      }
    } else if (c === '"') {
      inQuotes = true;
    } else if (c === ",") {
      row.push(cur);
      cur = "";
    } else if (c === "\n") {
      row.push(cur);
      rows.push(row);
      row = [];
      cur = "";
    } else if (c !== "\r") {
      cur += c;
    }
  }
  if (cur.length || row.length) {
    row.push(cur);
    rows.push(row);
  }
  const headers = rows[0];
  return rows.slice(1)
    .filter((r) => r.some((cell) => cell.length > 0))
    .map((r) => Object.fromEntries(headers.map((h, i) => [h, r[i] ?? ""])));
}

export async function downloadAndUnzipSpamData(url, zipPath, extractedPath, dataFilePath) {
  if (fs.existsSync(dataFilePath)) {
    console.log(`${dataFilePath} already exists. Skipping download and extraction.`);
    return;
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to download ${url}: ${response.status}`);
  fs.writeFileSync(zipPath, Buffer.from(await response.arrayBuffer()));
  fs.mkdirSync(extractedPath, { recursive: true });
  execFileSync("unzip", ["-o", zipPath, "-d", extractedPath]);
  const original = path.join(extractedPath, "SMSSpamCollection");
  fs.renameSync(original, dataFilePath);
  console.log(`File downloaded and saved as ${dataFilePath}`);
}

export function createBalancedDataset(rows) {
  const spam = rows.filter((row) => row.Label === "spam");
  const ham = rows.filter((row) => row.Label === "ham");
  return [...sampleRows(ham, spam.length, 123), ...spam];
}

export function randomSplit(rows, trainFrac, validationFrac) {
  const shuffled = sampleRows(rows, rows.length, 123);
  const trainEnd = Math.floor(shuffled.length * trainFrac);
  const validationEnd = trainEnd + Math.floor(shuffled.length * validationFrac);
  return [
    shuffled.slice(0, trainEnd),
    shuffled.slice(trainEnd, validationEnd),
    shuffled.slice(validationEnd),
  ];
}

export class SpamDataset {
  constructor(csvFile, tokenizer, maxLength = null, padTokenId = 50256) {
    this.data = parseCsv(fs.readFileSync(csvFile, "utf8"));
    this.encodedTexts = this.data.map((row) => encodeText(tokenizer, row.Text));

    if (maxLength == null) {
      this.maxLength = Math.max(...this.encodedTexts.map((ids) => ids.length), 0);
    } else {
      this.maxLength = maxLength;
      this.encodedTexts = this.encodedTexts.map((ids) => ids.slice(0, this.maxLength));
    }

    this.encodedTexts = this.encodedTexts.map((ids) => [
      ...ids,
      ...Array(this.maxLength - ids.length).fill(padTokenId),
    ]);
  }

  get length() {
    return this.data.length;
  }

  get(index) {
    return [this.encodedTexts[index], Number(this.data[index].Label)];
  }
}

export function calcAccuracyLoader(dataLoader, model, device, numBatches = null) {
  model.eval();
  let correct = 0;
  let examples = 0;
  const limit = numBatches == null ? dataLoader.length : Math.min(numBatches, dataLoader.length);
  let i = 0;
  for (const [inputBatch, targetBatch] of dataLoader) {
    if (i < limit) {
      const predicted = tf.tidy(() => {
        const logits = model.forward(inputBatch.to(device)).data;
        const last = tf.squeeze(tf.slice(logits, [0, logits.shape[1] - 1, 0], [-1, 1, -1]), [1]);
        return tf.argMax(last, -1);
      });
      const pred = predicted.dataSync();
      const target = targetBatch.to(device).dataSync();
      for (let j = 0; j < pred.length; j++) {
        if (pred[j] === target[j]) correct += 1;
      }
      examples += pred.length;
      predicted.dispose();
    }
    inputBatch.dispose();
    targetBatch.dispose();
    i += 1;
    if (i >= limit) break;
  }
  return examples === 0 ? Number.NaN : correct / examples;
}

export function calcLossBatch(inputBatch, targetBatch, model, device) {
  return crossEntropyFromModelLastToken(model, inputBatch.to(device), targetBatch.to(device));
}

export function calcLossLoader(dataLoader, model, device, numBatches = null) {
  if (dataLoader.length === 0) return Number.NaN;
  const limit = numBatches == null ? dataLoader.length : Math.min(numBatches, dataLoader.length);
  let total = 0;
  let i = 0;
  for (const [inputBatch, targetBatch] of dataLoader) {
    if (i < limit) total += calcLossBatch(inputBatch, targetBatch, model, device).item();
    inputBatch.dispose();
    targetBatch.dispose();
    i += 1;
    if (i >= limit) break;
  }
  return total / limit;
}

export function evaluateModel(model, trainLoader, valLoader, device, evalIter) {
  model.eval();
  const trainLoss = calcLossLoader(trainLoader, model, device, evalIter);
  const valLoss = calcLossLoader(valLoader, model, device, evalIter);
  model.train();
  return [trainLoss, valLoss];
}

export function trainClassifierSimple(model, trainLoader, valLoader, optimizer, device, numEpochs, evalFreq, evalIter) {
  const trainLosses = [];
  const valLosses = [];
  const trainAccs = [];
  const valAccs = [];
  let examplesSeen = 0;
  let globalStep = -1;

  for (let epoch = 0; epoch < numEpochs; epoch++) {
    model.train();
    for (const [inputBatch, targetBatch] of trainLoader) {
      optimizer.zeroGrad();
      const loss = calcLossBatch(inputBatch, targetBatch, model, device);
      loss.backward();
      optimizer.step();
      examplesSeen += inputBatch.shape[0];
      globalStep += 1;

      if (globalStep % evalFreq === 0) {
        const [trainLoss, valLoss] = evaluateModel(model, trainLoader, valLoader, device, evalIter);
        trainLosses.push(trainLoss);
        valLosses.push(valLoss);
        console.log(
          `Ep ${epoch + 1} (Step ${String(globalStep).padStart(6, "0")}): `
          + `Train loss ${trainLoss.toFixed(3)}, Val loss ${valLoss.toFixed(3)}`,
        );
      }
      inputBatch.dispose();
      targetBatch.dispose();
    }

    const trainAccuracy = calcAccuracyLoader(trainLoader, model, device, evalIter);
    const valAccuracy = calcAccuracyLoader(valLoader, model, device, evalIter);
    console.log(`Training accuracy: ${(trainAccuracy * 100).toFixed(2)}% | Validation accuracy: ${(valAccuracy * 100).toFixed(2)}%`);
    trainAccs.push(trainAccuracy);
    valAccs.push(valAccuracy);
  }

  return [trainLosses, valLosses, trainAccs, valAccs, examplesSeen];
}

export function plotValues(epochsSeen, examplesSeen, trainValues, valValues, label = "loss", filePath = null) {
  void examplesSeen;
  const out = filePath ?? `${label}-plot.svg`;
  const width = 640;
  const height = 360;
  const pad = 48;
  const all = [...trainValues, ...valValues];
  const minY = Math.min(...all);
  const maxY = Math.max(...all);
  const minX = Math.min(...epochsSeen);
  const maxX = Math.max(...epochsSeen);
  const xScale = (x) => pad + ((x - minX) / Math.max(maxX - minX, 1e-9)) * (width - 2 * pad);
  const yScale = (y) => height - pad - ((y - minY) / Math.max(maxY - minY, 1e-9)) * (height - 2 * pad);
  const line = (values, color, dash) => {
    const points = values.map((y, i) => `${xScale(epochsSeen[i]).toFixed(1)},${yScale(y).toFixed(1)}`).join(" ");
    return `<polyline fill="none" stroke="${color}" stroke-width="2" ${dash ? 'stroke-dasharray="6 4"' : ""} points="${points}" />`;
  };
  fs.writeFileSync(out, `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">
  <rect width="100%" height="100%" fill="#fff"/>
  ${line(trainValues, "#1f4e79", false)}
  ${line(valValues, "#c0392b", true)}
</svg>
`);
  console.log(`Saved ${out}`);
}

export function classifyReview(text, model, tokenizer, device, maxLength = null, padTokenId = 50256) {
  model.eval();
  let inputIds = encodeText(tokenizer, text);
  const supported = model.posEmb.weight.shape[0];
  inputIds = inputIds.slice(0, Math.min(maxLength ?? inputIds.length, supported));
  inputIds = [...inputIds, ...Array(maxLength - inputIds.length).fill(padTokenId)];
  const inputTensor = tensor([inputIds], "int32").to(device);
  const predicted = tf.tidy(() => {
    const logits = model.forward(inputTensor).data;
    const last = tf.squeeze(tf.slice(logits, [0, logits.shape[1] - 1, 0], [-1, 1, -1]), [1]);
    return tf.argMax(last, -1).dataSync()[0];
  });
  inputTensor.dispose();
  return predicted === 1 ? "spam" : "not spam";
}

void argmax;
