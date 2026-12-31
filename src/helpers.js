import BigNumber from "bignumber.js";

export function dotProduct(a, b) {
  return BigNumber.sum(
    ...a.map((value, i) => new BigNumber(value).times(b[i])),
  ).toNumber();
}

export function softmax(scores) {
  const max = Math.max(...scores);
  const exp = scores.map((x) => Math.exp(x - max));
  const sum = BigNumber.sum(...exp).toNumber();

  return exp.map((x) => new BigNumber(x).div(sum).toNumber());
}

export function weightedSum(weights, vectors) {
  const result = Array(vectors[0].length).fill(0);

  for (let i = 0; i < vectors.length; i++) {
    for (let j = 0; j < result.length; j++) {
      result[j] += weights[i] * vectors[i][j];
    }
  }

  return result;
}
