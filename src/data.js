// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).

import { tensor } from "./torch.js";

function shuffleInPlace(items, seed = null) {
  let state = seed == null ? null : seed >>> 0;
  const next = () => {
    if (state == null) return Math.random();
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
}

function stackLists(lists, dtype) {
  return tensor(lists, dtype);
}

export function defaultCollate(rows) {
  const first = rows[0];
  if (!Array.isArray(first) || first.length !== 2) {
    throw new Error("Default collate expects [input, target] pairs");
  }
  const inputs = stackLists(rows.map((row) => row[0]), "int32");
  const targetSample = first[1];
  const targets = typeof targetSample === "number"
    ? tensor(rows.map((row) => row[1]), "int32")
    : stackLists(rows.map((row) => row[1]), "int32");
  return [inputs, targets];
}

export class DataLoader {
  constructor(dataset, {
    batchSize = 1,
    shuffle = false,
    dropLast = false,
    collateFn = null,
    seed = null,
  } = {}) {
    this.dataset = dataset;
    this.batchSize = batchSize;
    this.shuffle = shuffle;
    this.dropLast = dropLast;
    this.collateFn = collateFn;
    this.seed = seed;
  }

  get length() {
    const n = this.dataset.length;
    if (this.dropLast) return Math.floor(n / this.batchSize);
    return Math.ceil(n / this.batchSize);
  }

  *batches() {
    const n = this.dataset.length;
    const indices = [...Array(n).keys()];
    if (this.shuffle) shuffleInPlace(indices, this.seed);
    for (let b = 0; b < this.length; b++) {
      const slice = indices.slice(b * this.batchSize, (b + 1) * this.batchSize);
      const rows = slice.map((i) => this.dataset.get(i));
      yield this.collateFn ? this.collateFn(rows) : defaultCollate(rows);
    }
  }

  [Symbol.iterator]() {
    return this.batches();
  }
}
