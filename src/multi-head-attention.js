"use strict";

/*
  Multi-head causal self-attention in plain Node.js
  Companion to Sebastian Raschka's Chapter 3, sections 3.6.1 and 3.6.2.

  node multi-head-attention.js          Run both book examples
  node multi-head-attention.js journey  Trace one token through both heads
  node multi-head-attention.js --check  Run the numerical tests

  Matrices use [input width][output width], exactly like x @ W.
  forward accepts one sentence. forwardBatch accepts an array of sentences.
  This implements the forward pass. No optimizer or automatic differentiation.
*/

// 1. Basic vector operations
function dot(a, b) {
  return a.reduce((sum, x, i) => sum + x * b[i], 0);
}

function softmax(scores) {
  const max = Math.max(...scores); // keeps the exponentials small
  const exp = scores.map((s) => Math.exp(s - max));
  const total = exp.reduce((sum, x) => sum + x, 0);
  return exp.map((x) => x / total);
}

function project(x, W, bias) {
  // Each output coordinate reads every input coordinate.
  const out = bias ? bias.slice() : Array(W[0].length).fill(0);
  for (let i = 0; i < x.length; i++) {
    for (let j = 0; j < out.length; j++) {
      out[j] += x[i] * W[i][j];
    }
  }
  return out;
}

function weightedSum(weights, values) {
  // A weighted sum of rows is also a vector-matrix product.
  return project(weights, values);
}

function randomMatrix(rows, columns) {
  const limit = 1 / Math.sqrt(rows);
  return Array.from({ length: rows }, () =>
    Array.from({ length: columns }, () => (2 * Math.random() - 1) * limit),
  );
}

// 2. One head. Q, K and V each contain one vector per token.
// Only the optional trace retains the attention weights for inspection.
function attention(Q, K, V, dropout = 0, trace) {
  const scale = Math.sqrt(Q[0].length);
  return Q.map((query, i) => {
    const scores = K.map((key, j) =>
      j > i ? -Infinity : dot(query, key) / scale,
    );
    const weights = softmax(scores);
    const used =
      dropout === 0
        ? weights
        : weights.map((w) => (Math.random() < dropout ? 0 : w / (1 - dropout)));
    const context = weightedSum(used, V);
    if (trace)
      trace.push({
        query,
        key: K[i],
        value: V[i],
        scores,
        weights,
        used,
        context,
      });
    return context;
  });
}

// 3. Section 3.6.1. Each head owns separate W_query, W_key and W_value.
// Output width = number of heads * width of each head (4 on page 85).
function multiHeadWrapper(inputs, heads) {
  const results = heads.map((head) => {
    const Q = inputs.map((x) => project(x, head.W_query));
    const K = inputs.map((x) => project(x, head.W_key));
    const V = inputs.map((x) => project(x, head.W_value));
    return attention(Q, K, V);
  });
  // Concatenate across heads for the SAME token.
  return inputs.map((_, i) => results.flatMap((head) => head[i]));
}

// 4. Section 3.6.2. One wide projection for each of Q, K and V.
// Example: [6 tokens][4 numbers] -> [2 heads][6 tokens][2 numbers].
function splitHeads(matrix, numHeads) {
  const width = matrix[0].length / numHeads;
  return Array.from({ length: numHeads }, (_, h) => {
    const start = h * width;
    return matrix.map((row) => row.slice(start, start + width));
  });
}

function checkMatrix(matrix, rows, cols, name) {
  if (
    !Array.isArray(matrix) ||
    matrix.length !== rows ||
    matrix.some(
      (row) =>
        !Array.isArray(row) ||
        row.length !== cols ||
        !row.every(Number.isFinite),
    )
  ) {
    throw new Error(
      name +
        " must have shape [" +
        rows +
        ", " +
        cols +
        "] with finite numbers",
    );
  }
}

class MultiHeadAttention {
  constructor({ dIn, dOut, numHeads, dropout = 0, weights = {} }) {
    if (
      ![dIn, dOut, numHeads].every((n) => Number.isInteger(n) && n > 0) ||
      dOut % numHeads !== 0
    ) {
      throw new Error(
        "Use positive integer dimensions. dOut must be divisible by numHeads.",
      );
    }
    if (!Number.isFinite(dropout) || dropout < 0 || dropout >= 1) {
      throw new Error("dropout must be in [0, 1).");
    }
    this.dIn = dIn;
    this.dOut = dOut;
    this.numHeads = numHeads;
    this.headDim = dOut / numHeads;
    this.dropout = dropout;

    // Initialize ONCE. Every token uses the same matrices.
    // Each group of headDim columns belongs to a different head.
    this.W_query = weights.W_query ?? randomMatrix(dIn, dOut);
    this.W_key = weights.W_key ?? randomMatrix(dIn, dOut);
    this.W_value = weights.W_value ?? randomMatrix(dIn, dOut);
    this.W_output = weights.W_output ?? randomMatrix(dOut, dOut);
    this.bias = weights.bias ?? Array(dOut).fill(0);

    for (const name of ["W_query", "W_key", "W_value"]) {
      checkMatrix(this[name], dIn, dOut, name);
    }
    checkMatrix(this.W_output, dOut, dOut, "W_output");
    checkMatrix([this.bias], 1, dOut, "output bias");
  }

  forward(inputs, { training = false, trace } = {}) {
    // inputs[token][coordinate]
    checkMatrix(inputs, inputs.length, this.dIn, "inputs");
    if (!inputs.length) throw new Error("Supply at least one token.");

    // Step A. Project the full input, then split the projected coordinates.
    const Q = splitHeads(
      inputs.map((x) => project(x, this.W_query)),
      this.numHeads,
    );
    const K = splitHeads(
      inputs.map((x) => project(x, this.W_key)),
      this.numHeads,
    );
    const V = splitHeads(
      inputs.map((x) => project(x, this.W_value)),
      this.numHeads,
    );

    // Step B. Each head computes its own attention weights.
    const p = training ? this.dropout : 0;
    if (trace) trace.heads = Q.map(() => []);
    const heads = Q.map((queries, h) =>
      attention(queries, K[h], V[h], p, trace?.heads[h]),
    );

    // Step C. Join all heads at each position, then mix their coordinates.
    const joined = inputs.map((_, i) => heads.flatMap((head) => head[i]));
    if (trace) trace.joined = joined;
    return joined.map((row) => project(row, this.W_output, this.bias));
  }

  forwardBatch(batch, { training = false } = {}) {
    return batch.map((sentence) => this.forward(sentence, { training }));
  }
}

// 5. Reproducible example. The book uses different initializations in 3.4
// and 3.6. These are the linear-layer values for the section 3.6 examples.
const words = ["Your", "journey", "starts", "with", "one", "step"];
const inputs = [
  [0.43, 0.15, 0.89], // Your
  [0.55, 0.87, 0.66], // journey
  [0.57, 0.85, 0.64], // starts
  [0.22, 0.58, 0.33], // with
  [0.77, 0.25, 0.1], // one
  [0.05, 0.8, 0.55], // step
];

const bookWeights = {
  W_query: [
    [-0.2354296511, 0.2177266273],
    [0.0191244771, -0.4919342256],
    [-0.2867459554, 0.4232230982],
  ],
  W_key: [
    [-0.4196414184, 0.2614781816],
    [-0.4590176658, -0.2133264057],
    [-0.3648201747, 0.2160521714],
  ],
  W_value: [
    [-0.4900141314, -0.1134607204],
    [-0.350292072, -0.440439388],
    [-0.2119891947, 0.378043621],
  ],
  W_output: [
    [-0.1667577993, 0.500025996],
    [0.2269725803, 0.1317382358],
  ],
  bias: [0.1933588671, 0.6825409848],
};

// Only the wrapper needs a second independent set of 3 x 2 matrices.
// The packed example above already contains both of its 1-wide heads.
const secondHead = {
  W_query: [
    [-0.136157173, 0.1075638191],
    [0.1853223358, 0.1578768539],
    [0.4082695161, 0.5572923804],
  ],
  W_key: [
    [-0.2603903943, 0.4126031836],
    [0.1828764147, 0.4611045243],
    [-0.2568724469, -0.532300941],
  ],
  W_value: [
    [0.4928526333, 0.2376805896],
    [0.2756930594, 0.4799507398],
    [0.2515902263, -0.076233068],
  ],
};

function demo(arg) {
  const model = new MultiHeadAttention({
    dIn: 3,
    dOut: 2,
    numHeads: 2,
    weights: bookWeights,
  });
  const trace = {};
  const result = model.forward(inputs, { trace });
  const wrapper = multiHeadWrapper(inputs, [bookWeights, secondHead]);
  if (arg === "--check") return check(model, result, wrapper, trace);

  const fmt = (v) => "[" + v.map((x) => x.toFixed(4)).join(", ") + "]";
  if (arg) {
    const i = words.findIndex((w) => w.toLowerCase() === arg.toLowerCase());
    if (i < 0) throw new Error("Choose one word from " + words.join(", "));
    console.log("Section 3.6.2. Input for", words[i], fmt(inputs[i]));
    console.log("Weight columns follow", words.join(" "));
    trace.heads.forEach((head, h) => {
      console.log("\nHead", h + 1);
      for (const key of [
        "query",
        "key",
        "value",
        "scores",
        "weights",
        "context",
      ]) {
        console.log(key.padEnd(10), fmt(head[i][key]));
      }
    });
    console.log("\nJoined", fmt(trace.joined[i]));
    console.log("Output", fmt(result[i]));
    return;
  }
  console.table(
    words.map((word, i) => ({
      word,
      "3.6.1 (2 per head)": fmt(wrapper[i]),
      "3.6.2 (2 total)": fmt(result[i]),
    })),
  );
}

function check(model, result, wrapper, trace) {
  const assert = require("node:assert/strict");
  function match(rows, expected) {
    assert.equal(rows.flat().length, expected.length);
    rows
      .flat()
      .forEach((v, i) =>
        assert.ok(
          Math.abs(v - expected[i]) < 0.000051,
          v + " vs " + expected[i],
        ),
      );
  }
  match(
    wrapper,
    [
      -0.4519, 0.2216, 0.4772, 0.1063, -0.5874, 0.0058, 0.5891, 0.3257, -0.63,
      -0.0632, 0.6202, 0.386, -0.5675, -0.0843, 0.5478, 0.3589, -0.5526,
      -0.0981, 0.5321, 0.3428, -0.5299, -0.1081, 0.5077, 0.3493,
    ],
  );
  match(
    result,
    [
      0.319, 0.4858, 0.2943, 0.3897, 0.2856, 0.3593, 0.2693, 0.3873, 0.2639,
      0.3928, 0.2575, 0.4028,
    ],
  );
  assert.deepEqual(model.forwardBatch([inputs, inputs]), [result, result]);
  for (let i = 0; i < inputs.length; i++) {
    assert.deepEqual(model.forward(inputs.slice(0, i + 1))[i], result[i]);
    for (const head of trace.heads) {
      const w = head[i].weights;
      assert.ok(w.slice(i + 1).every((x) => x === 0));
      assert.ok(Math.abs(w.reduce((a, b) => a + b) - 1) < 1e-12);
    }
  }
  // Same weights and widths, with the output layer set to the identity.
  const packed = {};
  for (const key of ["W_query", "W_key", "W_value"]) {
    packed[key] = bookWeights[key].map((row, i) => [
      ...row,
      ...secondHead[key][i],
    ]);
  }
  packed.W_output = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  const equivalent = new MultiHeadAttention({
    dIn: 3,
    dOut: 4,
    numHeads: 2,
    weights: packed,
  });
  assert.deepEqual(equivalent.forward(inputs), wrapper);
  console.log(
    "Passed both book examples, batch, masking, normalization and head equivalence.",
  );
}

module.exports = {
  MultiHeadAttention,
  multiHeadWrapper,
  bookWeights,
  secondHead,
  inputs,
  words,
};
if (require.main === module) demo(process.argv[2]);
