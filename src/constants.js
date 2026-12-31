// These matrices are updated during training
// Stage:
// Initialization: Assigned random numbers
// Forward pass:	Used to calculate Q, K and V
// Backpropagation: Gradients are calculated
// Optimizer step: Matrix values are updated
// Inference: Matrix values remain fixed
export const W_QUERY = [
  [0.296112, 0.516562],
  [0.251671, 0.688557],
  [0.073972, 0.866522],
];

export const W_KEY = [
  [0.13658, 0.102479],
  [0.184056, 0.726447],
  [0.315254, 0.687107],
];

export const W_VALUE = [
  [0.075635, 0.196638],
  [0.316412, 0.40174],
  [0.118568, 0.827395],
];
