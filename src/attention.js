import { project, dotProduct, softmax, weightedSum } from "./helpers.js";
import BigNumber from "bignumber.js";

export class SelfAttention {
  constructor(W_query, W_key, W_value) {
    this.W_query = W_query;
    this.W_key = W_key;
    this.W_value = W_value;
  }

  forward(inputs) {
    const queries = inputs.map((input) => project(input, this.W_query));
    const keys = inputs.map((input) => project(input, this.W_key));
    const values = inputs.map((input) => project(input, this.W_value));

    return queries.map((query) => {
      const scores = keys.map((key) => dotProduct(query, key));
      const scaled = scores.map((score) =>
        new BigNumber(score).div(new BigNumber(query.length).sqrt()).toNumber(),
      );
      const weights = softmax(scaled);

      return weightedSum(weights, values);
    });
  }
}
