// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).
// Additional utility and helper functions for text generation.

export function trimInputTensor(inputIds, contextLen, maxNewTokens) {
  if (maxNewTokens > contextLen) {
    throw new Error("maxNewTokens must not exceed contextLen.");
  }
  const keepLen = Math.max(1, contextLen - Math.max(0, maxNewTokens - 1));
  if (inputIds.shape[1] > keepLen) {
    return inputIds.slice([0, inputIds.shape[1] - keepLen], [-1, keepLen]);
  }
  return inputIds;
}
