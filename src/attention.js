import {
  project,
  dotProduct,
  softmax,
  weightedSum,
  dropout,
} from "./helpers.js";
import BigNumber from "bignumber.js";

export class SelfAttention {
  constructor(W_query, W_key, W_value) {
    this.W_query = W_query;
    this.W_key = W_key;
    this.W_value = W_value;
  }

  forward(inputs) {
    const queryLinearProjection = new Linear(this.W_query);
    const keyLinearProjection = new Linear(this.W_key);
    const valueLinearProjection = new Linear(this.W_value);

    const queries = queryLinearProjection.forward(inputs);
    const keys = keyLinearProjection.forward(inputs);
    const values = valueLinearProjection.forward(inputs);

    return queries.map((query, queryIndex) => {
      const scores = keys.map((key) => dotProduct(query, key));
      const scaledScores = scores.map((score) =>
        new BigNumber(score).div(new BigNumber(query.length).sqrt()).toNumber(),
      );

      const maskedScores = scaledScores.map((score, keyIndex) => {
        if (keyIndex > queryIndex) {
          return -Infinity;
        }

        return score;
      });

      const weights = softmax(maskedScores);

      const contextVector = weightedSum(weights, values);

      return contextVector;
    });
  }
}

class Linear {
  constructor(weights) {
    this.weights = weights;
  }

  forward(inputs) {
    return inputs.map((input) => project(input, this.weights));
  }
}

export class CausalAttention extends SelfAttention {
  forward(inputs, training = false) {
    const queries = inputs.map((input) => project(input, this.W_query));
    const keys = inputs.map((input) => project(input, this.W_key));
    const values = inputs.map((input) => project(input, this.W_value));

    console.log({ queries, keys, values });

    return queries.map((query, queryIndex) => {
      const scores = keys.map((key, keyIndex) => {
        if (keyIndex > queryIndex) {
          return -Infinity;
        }

        return new BigNumber(dotProduct(query, key))
          .div(new BigNumber(query.length).sqrt())
          .toNumber();
      });

      let weights = softmax(scores);

      if (!training) {
        weights = dropout(weights, 0.5);
      }

      const contextVector = weightedSum(weights, values);

      return contextVector;
    });
  }
}

export class MultiHeadAttentionWrapper {
  constructor(heads) {
    this.heads = heads;
  }

  forward(inputs) {
    const outputs = this.heads.map((head) => head.forward(inputs));

    return inputs.map((_, tokenIndex) => {
      return outputs.flatMap((output) => output[tokenIndex]);
    });
  }
}
