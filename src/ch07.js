// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import fs from "node:fs";
import { execSync } from "node:child_process";

import { encodeText } from "./tokenizer.js";
import { tensor } from "./torch.js";

export async function downloadAndLoadFile(filePath, url) {
  if (!fs.existsSync(filePath)) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Failed to download ${url}: ${response.status}`);
    fs.writeFileSync(filePath, await response.text());
  }
  return JSON.parse(fs.readFileSync(filePath, "utf8"));
}

export function formatInput(entry) {
  const instructionText = (
    "Below is an instruction that describes a task. "
    + "Write a response that appropriately completes the request."
    + `\n\n### Instruction:\n${entry.instruction}`
  );
  const inputText = entry.input ? `\n\n### Input:\n${entry.input}` : "";
  return instructionText + inputText;
}

export class InstructionDataset {
  constructor(data, tokenizer) {
    this.data = data;
    this.encodedTexts = data.map((entry) => {
      const fullText = `${formatInput(entry)}\n\n### Response:\n${entry.output}`;
      return encodeText(tokenizer, fullText);
    });
  }

  get length() {
    return this.data.length;
  }

  get(index) {
    return this.encodedTexts[index];
  }
}

export function customCollateDraft1(batch, padTokenId = 50256, device = "cpu") {
  void device;
  const batchMaxLength = Math.max(...batch.map((item) => item.length + 1));
  const inputs = batch.map((item) => {
    const padded = [...item, padTokenId, ...Array(batchMaxLength - (item.length + 1)).fill(padTokenId)];
    return padded.slice(0, -1);
  });
  return tensor(inputs, "int32");
}

export function customCollateDraft2(batch, padTokenId = 50256, device = "cpu") {
  void device;
  const batchMaxLength = Math.max(...batch.map((item) => item.length + 1));
  const inputs = [];
  const targets = [];
  for (const item of batch) {
    const padded = [...item, padTokenId, ...Array(batchMaxLength - (item.length + 1)).fill(padTokenId)];
    inputs.push(padded.slice(0, -1));
    targets.push(padded.slice(1));
  }
  return [tensor(inputs, "int32"), tensor(targets, "int32")];
}

export function customCollateFn(batch, {
  padTokenId = 50256,
  ignoreIndex = -100,
  allowedMaxLength = null,
  device = "cpu",
} = {}) {
  void device;
  const batchMaxLength = Math.max(...batch.map((item) => item.length + 1));
  const inputs = [];
  const targets = [];
  for (const item of batch) {
    const padded = [...item, padTokenId, ...Array(batchMaxLength - (item.length + 1)).fill(padTokenId)];
    let input = padded.slice(0, -1);
    let target = padded.slice(1);
    const indices = [];
    for (let i = 0; i < target.length; i++) {
      if (target[i] === padTokenId) indices.push(i);
    }
    if (indices.length > 1) {
      for (const index of indices.slice(1)) target[index] = ignoreIndex;
    }
    if (allowedMaxLength != null) {
      input = input.slice(0, allowedMaxLength);
      target = target.slice(0, allowedMaxLength);
    }
    inputs.push(input);
    targets.push(target);
  }
  return [tensor(inputs, "int32"), tensor(targets, "int32")];
}

export function checkIfRunning(processName) {
  try {
    const out = execSync("ps -ax -o comm=", { encoding: "utf8" });
    return out.split("\n").some((line) => line.includes(processName));
  } catch {
    return false;
  }
}

export async function queryModel(prompt, model = "llama3", url = "http://localhost:11434/api/chat") {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: prompt }],
      options: { seed: 123, temperature: 0, num_ctx: 2048 },
    }),
  });
  if (!response.ok) throw new Error(`Ollama request failed: ${response.status}`);
  const text = await response.text();
  let content = "";
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    const payload = JSON.parse(line);
    if (payload.message?.content) content += payload.message.content;
  }
  return content;
}

export async function generateModelScores(jsonData, jsonKey, model = "llama3") {
  const scores = [];
  for (const entry of jsonData) {
    const prompt = (
      `Given the input \`${formatInput(entry)}\` `
      + `and correct output \`${entry.output}\`, `
      + `score the model response \`${entry[jsonKey]}\``
      + " on a scale from 0 to 100, where 100 is the best score. "
      + "Respond with the integer number only."
    );
    const score = await queryModel(prompt, model);
    const parsed = Number.parseInt(score, 10);
    if (Number.isNaN(parsed)) {
      console.log(`Could not convert score: ${score}`);
      continue;
    }
    scores.push(parsed);
  }
  return scores;
}
