// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import { DataLoader } from "./data.js";
import { encodeText, getGpt2Tokenizer } from "./tokenizer.js";

export class GPTDatasetV1 {
  constructor(txt, tokenizer, maxLength, stride) {
    this.tokenizer = tokenizer;
    this.inputIds = [];
    this.targetIds = [];

    const tokenIds = encodeText(tokenizer, txt);

    for (let i = 0; i < tokenIds.length - maxLength; i += stride) {
      this.inputIds.push(tokenIds.slice(i, i + maxLength));
      this.targetIds.push(tokenIds.slice(i + 1, i + maxLength + 1));
    }
  }

  get length() {
    return this.inputIds.length;
  }

  get(idx) {
    return [this.inputIds[idx], this.targetIds[idx]];
  }
}

export function createDataloaderV1(txt, {
  batchSize = 4,
  maxLength = 256,
  stride = 128,
  shuffle = true,
  dropLast = true,
  numWorkers = 0,
} = {}) {
  void numWorkers;
  const tokenizer = getGpt2Tokenizer();
  const dataset = new GPTDatasetV1(txt, tokenizer, maxLength, stride);
  return new DataLoader(dataset, { batchSize, shuffle, dropLast });
}
