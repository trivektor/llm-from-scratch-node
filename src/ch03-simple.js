import BigNumber from "bignumber.js";
import {
  dotProduct,
  softmax,
  weightedSum,
  project,
  dropout,
} from "./helpers.js";
import { W_QUERY, W_KEY, W_VALUE } from "./constants.js";
import { SelfAttention, CausalAttention } from "./attention.js";

const inputs = [
  [0.43, 0.15, 0.89], // Your
  [0.55, 0.87, 0.66], // journey
  [0.57, 0.85, 0.64], // starts
  [0.22, 0.58, 0.33], // with
  [0.77, 0.25, 0.1], // one
  [0.05, 0.8, 0.55], // step
];

const query = inputs[1]; // journey

// Calculating attention scores for the second token (journey) only
const journeyScores = inputs.map((input) => dotProduct(input, query));
const journeyWeights = softmax(journeyScores);

const journeyContextVector = [0, 0, 0];

for (let i = 0; i < inputs.length; i++) {
  for (let j = 0; j < 3; j++) {
    journeyContextVector[j] = new BigNumber(journeyContextVector[j])
      .plus(new BigNumber(inputs[i][j]).times(journeyWeights[i]))
      .decimalPlaces(4)
      .toNumber();
  }
}

// Calculating attention scores for all tokens
const attentionScores = [];

inputs.forEach((input1) => {
  attentionScores.push(
    inputs.map((input2) => {
      return dotProduct(input1, input2);
    }),
  );
});

const attentionWeights = attentionScores.map(softmax);

const contextVectors = attentionWeights.map((weights) =>
  weightedSum(weights, inputs),
);

// Teach the attention mechanism to learn which relationships are useful for predicting the next token.
// In other words, give the LLM the ability to learn how tokens should interact with each other.
// This is done by projecting the input tokens into a new space where the relationships are more visible.
// Calculating the query, key and value for the "journey" token
const journeyQuery = project(query, W_QUERY);
const journeyKey = project(query, W_KEY);
const journeyValue = project(query, W_VALUE);

// console.log({ journeyQuery, journeyKey, journeyValue });

const selfAttention = new SelfAttention(W_QUERY, W_KEY, W_VALUE);

const output = selfAttention.forward(inputs);

//console.log({ output });

const causalAttention = new CausalAttention(W_QUERY, W_KEY, W_VALUE);

const causalOutput = causalAttention.forward(inputs, false);

console.log({ inputs, causalOutput });

// const head1 = new CausalAttention(W_query_1, W_key_1, W_value_1);

// const head2 = new CausalAttention(W_query_2, W_key_2, W_value_2);
