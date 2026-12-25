// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Source for "Build a Large Language Model From Scratch"

import { calcLossBatch, evaluateModel, generateAndPrintSample } from "./ch05.js";
import { clipGradNorm } from "./torch.js";

export function findHighestGradient(model) {
  let maxGrad = null;
  for (const param of model.parameters()) {
    if (param.grad == null) continue;
    const values = param.grad.dataSync();
    let localMax = values[0];
    for (let i = 1; i < values.length; i++) {
      if (values[i] > localMax) localMax = values[i];
    }
    if (maxGrad == null || localMax > maxGrad) maxGrad = localMax;
  }
  return maxGrad;
}

export function trainModel(
  model,
  trainLoader,
  valLoader,
  optimizer,
  device,
  nEpochs,
  evalFreq,
  evalIter,
  startContext,
  tokenizer,
  warmupSteps,
  initialLr = 3e-5,
  minLr = 1e-6,
  origBookVersion = false,
) {
  const trainLosses = [];
  const valLosses = [];
  const trackTokensSeen = [];
  const trackLrs = [];
  let tokensSeen = 0;
  let globalStep = -1;

  const peakLr = optimizer.paramGroups[0].lr;
  const totalTrainingSteps = trainLoader.length * nEpochs;
  const lrIncrement = (peakLr - initialLr) / warmupSteps;

  for (let epoch = 0; epoch < nEpochs; epoch++) {
    model.train();
    for (const [inputBatch, targetBatch] of trainLoader) {
      optimizer.zeroGrad();
      globalStep += 1;

      let lr;
      if (globalStep < warmupSteps) {
        lr = initialLr + globalStep * lrIncrement;
      } else {
        const progress = (globalStep - warmupSteps) / (totalTrainingSteps - warmupSteps);
        lr = minLr + (peakLr - minLr) * 0.5 * (1 + Math.cos(Math.PI * progress));
      }
      optimizer.paramGroups[0].lr = lr;
      trackLrs.push(lr);

      const loss = calcLossBatch(inputBatch, targetBatch, model, device);
      loss.backward();

      if (origBookVersion) {
        if (globalStep > warmupSteps) clipGradNorm(model.parameters(), 1);
      } else if (globalStep >= warmupSteps) {
        clipGradNorm(model.parameters(), 1);
      }

      optimizer.step();
      tokensSeen += inputBatch.numel();

      if (globalStep % evalFreq === 0) {
        const [trainLoss, valLoss] = evaluateModel(model, trainLoader, valLoader, device, evalIter);
        trainLosses.push(trainLoss);
        valLosses.push(valLoss);
        trackTokensSeen.push(tokensSeen);
        console.log(
          `Ep ${epoch + 1} (Iter ${String(globalStep).padStart(6, "0")}): `
          + `Train loss ${trainLoss.toFixed(3)}, Val loss ${valLoss.toFixed(3)}`,
        );
      }
      inputBatch.dispose();
      targetBatch.dispose();
    }
    generateAndPrintSample(model, tokenizer, device, startContext);
  }

  return [trainLosses, valLosses, trackTokensSeen, trackLrs];
}
