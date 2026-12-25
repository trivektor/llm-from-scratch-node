// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import { Module, Linear, ReLU, Sequential } from "./torch.js";

export class NeuralNetwork extends Module {
  constructor(numInputs, numOutputs) {
    super();
    this.layers = new Sequential([
      new Linear(numInputs, 30),
      new ReLU(),
      new Linear(30, 20),
      new ReLU(),
      new Linear(20, numOutputs),
    ]);
    this.addChild("layers", this.layers);
  }

  forward(x) {
    return this.layers.forward(x);
  }
}

export class ToyDataset {
  constructor(features, labels) {
    this.features = features;
    this.labels = labels;
  }

  get length() {
    return this.labels.length;
  }

  get(index) {
    return [this.features[index], this.labels[index]];
  }
}
