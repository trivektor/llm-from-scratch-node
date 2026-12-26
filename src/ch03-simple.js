import BigNumber from "bignumber.js";

const inputs = [
  [0.43, 0.15, 0.89], // Your
  [0.55, 0.87, 0.66], // journey
  [0.57, 0.85, 0.64], // starts
  [0.22, 0.58, 0.33], // with
  [0.77, 0.25, 0.1], // one
  [0.05, 0.8, 0.55], // step
];

const query = inputs[1]; // journey

function dotProduct(a, b) {
  return BigNumber.sum(
    ...a.map((value, i) => new BigNumber(value).times(b[i])),
  ).toNumber();
}

function softmax(scores) {
  const max = Math.max(...scores);
  const exp = scores.map((x) => Math.exp(x - max));
  const sum = BigNumber.sum(...exp).toNumber();

  return exp.map((x) => new BigNumber(x).div(sum).toNumber());
}

const scores = inputs.map((input) => dotProduct(input, query));
const weights = softmax(scores);

const contextVector = [0, 0, 0];

for (let i = 0; i < inputs.length; i++) {
  for (let j = 0; j < 3; j++) {
    contextVector[j] = new BigNumber(contextVector[j])
      .plus(new BigNumber(inputs[i][j]).times(weights[i]))
      .decimalPlaces(4)
      .toNumber();
  }
}

console.log({ scores, weights, contextVector });

const attentionScores = [];

inputs.forEach((input1) => {
  attentionScores.push(
    inputs.map((input2) => {
      return dotProduct(input1, input2);
    }),
  );
});

console.log({ attentionScores });

const attentionWeights = attentionScores.map((row) => softmax(row));

console.log({ attentionWeights });
