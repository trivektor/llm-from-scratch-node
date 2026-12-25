// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import { MultiHeadAttention, ScaledDotProductAttention } from "./ch03.js";
import {
  Module,
  Linear,
  Embedding,
  Dropout,
  Sequential,
  Parameter,
  Tensor,
  applyForward,
  arange,
} from "./torch.js";
import * as tf from "@tensorflow/tfjs";

export class LayerNorm extends Module {
  constructor(embDim) {
    super();
    this.eps = 1e-5;
    this.scale = new Parameter(new Float32Array(embDim).fill(1), [embDim]);
    this.shift = new Parameter(new Float32Array(embDim).fill(0), [embDim]);
    this.addParam("scale", this.scale);
    this.addParam("shift", this.shift);
  }

  forward(x) {
    return applyForward(() => {
      const mean = tf.mean(x.data, -1, true);
      const diff = tf.sub(x.data, mean);
      const variance = tf.mean(tf.square(diff), -1, true);
      const norm = tf.div(diff, tf.sqrt(tf.add(variance, this.eps)));
      return new Tensor(tf.add(tf.mul(norm, this.scale.data), this.shift.data));
    });
  }
}

export class GELU extends Module {
  forward(x) {
    return applyForward(() => {
      const c = Math.sqrt(2 / Math.PI);
      const inner = tf.mul(c, tf.add(x.data, tf.mul(0.044715, tf.pow(x.data, 3))));
      return new Tensor(tf.mul(0.5, tf.mul(x.data, tf.add(1, tf.tanh(inner)))));
    });
  }
}

export class FeedForward extends Module {
  constructor(cfg) {
    super();
    this.layers = new Sequential([
      new Linear(cfg.embDim, 4 * cfg.embDim),
      new GELU(),
      new Linear(4 * cfg.embDim, cfg.embDim),
    ]);
    this.addChild("layers", this.layers);
  }

  forward(x) {
    return this.layers.forward(x);
  }
}

export class TransformerBlock extends Module {
  constructor(cfg) {
    super();
    this.att = new MultiHeadAttention(
      cfg.embDim,
      cfg.embDim,
      cfg.contextLength,
      cfg.dropRate,
      cfg.nHeads,
      cfg.qkvBias,
    );
    this.ff = new FeedForward(cfg);
    this.norm1 = new LayerNorm(cfg.embDim);
    this.norm2 = new LayerNorm(cfg.embDim);
    this.dropResid = new Dropout(cfg.dropRate);
    this.addChild("att", this.att);
    this.addChild("ff", this.ff);
    this.addChild("norm1", this.norm1);
    this.addChild("norm2", this.norm2);
    this.addChild("dropResid", this.dropResid);
  }

  forward(x) {
    return applyForward(() => {
      let shortcut = x;
      let y = this.norm1.forward(x);
      y = this.att.forward(y);
      y = this.dropResid.forward(y);
      y = y.add(shortcut);

      shortcut = y;
      y = this.norm2.forward(y);
      y = this.ff.forward(y);
      y = this.dropResid.forward(y);
      return y.add(shortcut);
    });
  }
}

export class GPTModel extends Module {
  constructor(cfg) {
    super();
    this.tokEmb = new Embedding(cfg.vocabSize, cfg.embDim);
    this.posEmb = new Embedding(cfg.contextLength, cfg.embDim);
    this.dropEmb = new Dropout(cfg.dropRate);
    this.trfBlocks = new Sequential(
      Array.from({ length: cfg.nLayers }, () => new TransformerBlock(cfg)),
    );
    this.finalNorm = new LayerNorm(cfg.embDim);
    this.outHead = new Linear(cfg.embDim, cfg.vocabSize, { bias: false });

    this.addChild("tokEmb", this.tokEmb);
    this.addChild("posEmb", this.posEmb);
    this.addChild("dropEmb", this.dropEmb);
    this.addChild("trfBlocks", this.trfBlocks);
    this.addChild("finalNorm", this.finalNorm);
    this.addChild("outHead", this.outHead);
  }

  forward(inIdx) {
    return applyForward(() => {
      const seqLen = inIdx.shape[1];
      const tokEmbeds = this.tokEmb.forward(inIdx);
      const posEmbeds = this.posEmb.forward(arange(seqLen));
      let x = tokEmbeds.add(posEmbeds);
      x = this.dropEmb.forward(x);
      x = this.trfBlocks.forward(x);
      x = this.finalNorm.forward(x);
      return this.outHead.forward(x);
    });
  }
}

export function generateTextSimple(model, idx, maxNewTokens, contextSize) {
  let current = idx.data.clone();
  let owned = true;
  for (let step = 0; step < maxNewTokens; step++) {
    const next = tf.tidy(() => {
      const tLen = current.shape[1];
      const start = Math.max(0, tLen - contextSize);
      const cond = current.slice([0, start], [current.shape[0], tLen - start]);
      const logits = model.forward(new Tensor(cond)).data;
      const last = tf.squeeze(
        tf.slice(logits, [0, logits.shape[1] - 1, 0], [-1, 1, -1]),
        [1],
      );
      return tf.expandDims(tf.argMax(last, -1), -1);
    });
    const updated = tf.concat([current, next], 1);
    next.dispose();
    if (owned) current.dispose();
    current = updated;
    owned = true;
  }
  return new Tensor(current);
}

export class FeedForwardFast extends Module {
  constructor(cfg) {
    super();
    this.layers = new Sequential([
      new Linear(cfg.embDim, 4 * cfg.embDim),
      new GELU(),
      new Linear(4 * cfg.embDim, cfg.embDim),
    ]);
    this.addChild("layers", this.layers);
  }

  forward(x) {
    return this.layers.forward(x);
  }
}

export class TransformerBlockFast extends Module {
  constructor(cfg) {
    super();
    this.att = new ScaledDotProductAttention(
      cfg.embDim,
      cfg.embDim,
      cfg.nHeads,
      cfg.dropRate,
      cfg.qkvBias,
    );
    this.ff = new FeedForwardFast(cfg);
    this.norm1 = new LayerNorm(cfg.embDim);
    this.norm2 = new LayerNorm(cfg.embDim);
    this.dropShortcut = new Dropout(cfg.dropRate);
    this.addChild("att", this.att);
    this.addChild("ff", this.ff);
    this.addChild("norm1", this.norm1);
    this.addChild("norm2", this.norm2);
    this.addChild("dropShortcut", this.dropShortcut);
  }

  forward(x) {
    return applyForward(() => {
      let shortcut = x;
      let y = this.norm1.forward(x);
      y = this.att.forward(y);
      y = this.dropShortcut.forward(y);
      y = y.add(shortcut);

      shortcut = y;
      y = this.norm2.forward(y);
      y = this.ff.forward(y);
      y = this.dropShortcut.forward(y);
      return y.add(shortcut);
    });
  }
}

export class GPTModelFast extends Module {
  constructor(cfg) {
    super();
    this.tokEmb = new Embedding(cfg.vocabSize, cfg.embDim);
    this.posEmb = new Embedding(cfg.contextLength, cfg.embDim);
    this.dropEmb = new Dropout(cfg.dropRate);
    this.trfBlocks = new Sequential(
      Array.from({ length: cfg.nLayers }, () => new TransformerBlockFast(cfg)),
    );
    this.finalNorm = new LayerNorm(cfg.embDim);
    this.outHead = new Linear(cfg.embDim, cfg.vocabSize, { bias: false });

    this.addChild("tokEmb", this.tokEmb);
    this.addChild("posEmb", this.posEmb);
    this.addChild("dropEmb", this.dropEmb);
    this.addChild("trfBlocks", this.trfBlocks);
    this.addChild("finalNorm", this.finalNorm);
    this.addChild("outHead", this.outHead);
  }

  forward(inIdx) {
    return applyForward(() => {
      const seqLen = inIdx.shape[1];
      const tokEmbeds = this.tokEmb.forward(inIdx);
      const posEmbeds = this.posEmb.forward(arange(seqLen));
      let x = tokEmbeds.add(posEmbeds);
      x = this.dropEmb.forward(x);
      x = this.trfBlocks.forward(x);
      x = this.finalNorm.forward(x);
      return this.outHead.forward(x);
    });
  }
}
