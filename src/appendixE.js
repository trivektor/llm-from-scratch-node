// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import { Linear, Module, Parameter, Tensor, applyForward } from "./torch.js";
import * as tf from "@tensorflow/tfjs";

function kaimingUniform(fanIn, shape) {
  // Match torch.nn.init.kaiming_uniform_ with a=sqrt(5): bound = 1/sqrt(fan_in).
  const bound = 1 / Math.sqrt(fanIn);
  const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
  // Use a local sequence so LoRA init is stable without consuming the global seed twice.
  let state = 123;
  const rand = () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < data.length; i++) data[i] = -bound + rand() * 2 * bound;
  void fanIn;
  return data;
}

export class LoRALayer extends Module {
  constructor(inDim, outDim, rank, alpha) {
    super();
    this.A = new Parameter(kaimingUniform(inDim, [inDim, rank]), [inDim, rank]);
    this.B = new Parameter(new Float32Array(rank * outDim), [rank, outDim]);
    this.alpha = alpha;
    this.rank = rank;
    this.addParam("A", this.A);
    this.addParam("B", this.B);
  }

  forward(x) {
    return applyForward(() => {
      const last = x.shape[x.shape.length - 1];
      const flat = tf.reshape(x.data, [-1, last]);
      const hidden = tf.matMul(flat, this.A.data);
      const out = tf.reshape(tf.matMul(hidden, this.B.data), [...x.shape.slice(0, -1), this.B.shape[1]]);
      return new Tensor(tf.mul(out, this.alpha / this.rank));
    });
  }
}

export class LinearWithLoRA extends Module {
  constructor(linear, rank, alpha) {
    super();
    this.linear = linear;
    this.lora = new LoRALayer(linear.inFeatures, linear.outFeatures, rank, alpha);
    this.addChild("linear", this.linear);
    this.addChild("lora", this.lora);
  }

  forward(x) {
    return applyForward(() => this.linear.forward(x).add(this.lora.forward(x)));
  }
}

export function replaceLinearWithLora(model, rank, alpha) {
  for (const [name, module] of model.namedChildren()) {
    if (module instanceof Linear) {
      model.setChild(name, new LinearWithLoRA(module, rank, alpha));
    } else {
      replaceLinearWithLora(module, rank, alpha);
    }
  }
}
