// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import {
  Module,
  ModuleList,
  Linear,
  Dropout,
  Parameter,
  Tensor,
  applyForward,
  cat,
  causalMask,
  randTensor,
  softmax,
} from "./torch.js";
import * as tf from "@tensorflow/tfjs";

export class SelfAttentionV1 extends Module {
  constructor(dIn, dOut) {
    super();
    this.WQuery = new Parameter(randTensor([dIn, dOut]).dataSync(), [dIn, dOut]);
    this.WKey = new Parameter(randTensor([dIn, dOut]).dataSync(), [dIn, dOut]);
    this.WValue = new Parameter(randTensor([dIn, dOut]).dataSync(), [dIn, dOut]);
    this.addParam("WQuery", this.WQuery);
    this.addParam("WKey", this.WKey);
    this.addParam("WValue", this.WValue);
  }

  forward(x) {
    return applyForward(() => {
      const keys = x.matmul(this.WKey);
      const queries = x.matmul(this.WQuery);
      const values = x.matmul(this.WValue);
      const attnScores = queries.matmul(keys.T);
      const attnWeights = softmax(attnScores.div(Math.sqrt(keys.shape.at(-1))), -1);
      return attnWeights.matmul(values);
    });
  }
}

export class SelfAttentionV2 extends Module {
  constructor(dIn, dOut, qkvBias = false) {
    super();
    this.WQuery = new Linear(dIn, dOut, { bias: qkvBias });
    this.WKey = new Linear(dIn, dOut, { bias: qkvBias });
    this.WValue = new Linear(dIn, dOut, { bias: qkvBias });
    this.addChild("WQuery", this.WQuery);
    this.addChild("WKey", this.WKey);
    this.addChild("WValue", this.WValue);
  }

  forward(x) {
    return applyForward(() => {
      const keys = this.WKey.forward(x);
      const queries = this.WQuery.forward(x);
      const values = this.WValue.forward(x);
      const attnScores = queries.matmul(keys.T);
      const attnWeights = softmax(attnScores.div(Math.sqrt(keys.shape.at(-1))), -1);
      return attnWeights.matmul(values);
    });
  }
}

export class CausalAttention extends Module {
  constructor(dIn, dOut, contextLength, dropout, qkvBias = false) {
    super();
    this.dOut = dOut;
    this.WQuery = new Linear(dIn, dOut, { bias: qkvBias });
    this.WKey = new Linear(dIn, dOut, { bias: qkvBias });
    this.WValue = new Linear(dIn, dOut, { bias: qkvBias });
    this.dropout = new Dropout(dropout);
    this.mask = causalMask(contextLength);
    this.addChild("WQuery", this.WQuery);
    this.addChild("WKey", this.WKey);
    this.addChild("WValue", this.WValue);
    this.addChild("dropout", this.dropout);
  }

  forward(x) {
    return applyForward(() => {
      const [, numTokens] = x.shape;
      const keys = this.WKey.forward(x);
      const queries = this.WQuery.forward(x);
      const values = this.WValue.forward(x);

      let attnScores = queries.matmul(keys.transpose(1, 2));
      const mask = this.mask.slice([0, 0], [numTokens, numTokens]);
      attnScores = attnScores.maskedFill(mask, Number.NEGATIVE_INFINITY);
      let attnWeights = softmax(attnScores.div(Math.sqrt(keys.shape.at(-1))), -1);
      attnWeights = this.dropout.forward(attnWeights);
      return attnWeights.matmul(values);
    });
  }
}

export class MultiHeadAttentionWrapper extends Module {
  constructor(dIn, dOut, contextLength, dropout, numHeads, qkvBias = false) {
    super();
    this.heads = new ModuleList(
      Array.from({ length: numHeads }, () => new CausalAttention(dIn, dOut, contextLength, dropout, qkvBias)),
    );
    this.addChild("heads", this.heads);
  }

  forward(x) {
    return applyForward(() => cat([...this.heads].map((head) => head.forward(x)), -1));
  }
}

export class MultiHeadAttention extends Module {
  constructor(dIn, dOut, contextLength, dropout, numHeads, qkvBias = false) {
    super();
    if (dOut % numHeads !== 0) throw new Error("dOut must be divisible by numHeads");

    this.dOut = dOut;
    this.numHeads = numHeads;
    this.headDim = dOut / numHeads;

    this.WQuery = new Linear(dIn, dOut, { bias: qkvBias });
    this.WKey = new Linear(dIn, dOut, { bias: qkvBias });
    this.WValue = new Linear(dIn, dOut, { bias: qkvBias });
    this.outProj = new Linear(dOut, dOut);
    this.dropout = new Dropout(dropout);
    this.mask = causalMask(contextLength);

    this.addChild("WQuery", this.WQuery);
    this.addChild("WKey", this.WKey);
    this.addChild("WValue", this.WValue);
    this.addChild("outProj", this.outProj);
    this.addChild("dropout", this.dropout);
  }

  forward(x) {
    return applyForward(() => {
      const [b, numTokens] = x.shape;

      let keys = this.WKey.forward(x);
      let queries = this.WQuery.forward(x);
      let values = this.WValue.forward(x);

      keys = keys.view([b, numTokens, this.numHeads, this.headDim]);
      values = values.view([b, numTokens, this.numHeads, this.headDim]);
      queries = queries.view([b, numTokens, this.numHeads, this.headDim]);

      keys = keys.transpose(1, 2);
      queries = queries.transpose(1, 2);
      values = values.transpose(1, 2);

      let attnScores = queries.matmul(keys.transpose(2, 3));
      const mask = this.mask.slice([0, 0], [numTokens, numTokens]);
      attnScores = attnScores.maskedFill(mask, Number.NEGATIVE_INFINITY);

      let attnWeights = softmax(attnScores.div(Math.sqrt(keys.shape.at(-1))), -1);
      attnWeights = this.dropout.forward(attnWeights);

      let contextVec = attnWeights.matmul(values).transpose(1, 2);
      contextVec = contextVec.reshape([b, numTokens, this.dOut]);
      return this.outProj.forward(contextVec);
    });
  }
}

export class ScaledDotProductAttention extends Module {
  constructor(dIn, dOut, numHeads, dropout = 0, qkvBias = false) {
    super();
    if (dOut % numHeads !== 0) throw new Error("dOut is indivisible by numHeads");

    this.numHeads = numHeads;
    this.headDim = dOut / numHeads;
    this.dOut = dOut;
    this.qkv = new Linear(dIn, 3 * dOut, { bias: qkvBias });
    this.proj = new Linear(dOut, dOut);
    this.dropout = dropout;
    this.addChild("qkv", this.qkv);
    this.addChild("proj", this.proj);
  }

  forward(x) {
    return applyForward(() => {
      const [batchSize, numTokens] = x.shape;
      let qkv = this.qkv.forward(x);
      qkv = qkv.view([batchSize, numTokens, 3, this.numHeads, this.headDim]);
      qkv = qkv.permute([2, 0, 3, 1, 4]);

      const parts = tf.split(qkv.data, 3, 0).map((part) => new Tensor(tf.squeeze(part, [0])));
      const [queries, keys, values] = parts;

      let attnScores = queries.matmul(keys.transpose(2, 3));
      const mask = causalMask(numTokens);
      attnScores = attnScores.maskedFill(mask, Number.NEGATIVE_INFINITY);
      let attnWeights = softmax(attnScores.div(Math.sqrt(keys.shape.at(-1))), -1);

      if (this.training && this.dropout > 0) {
        const drop = new Dropout(this.dropout);
        drop.train();
        attnWeights = drop.forward(attnWeights);
      }

      let contextVec = attnWeights.matmul(values).transpose(1, 2);
      contextVec = contextVec.reshape([batchSize, numTokens, this.dOut]);
      return this.proj.forward(contextVec);
    });
  }
}
