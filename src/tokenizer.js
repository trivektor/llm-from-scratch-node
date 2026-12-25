// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).

import tiktoken from "tiktoken";

let encoding = null;
const decoder = new TextDecoder();

export function getGpt2Tokenizer() {
  if (!encoding) encoding = tiktoken.get_encoding("gpt2");
  return encoding;
}

export function encodeText(tokenizer, text) {
  return Array.from(tokenizer.encode(text, ["<|endoftext|>"]));
}

export function decodeIds(tokenizer, ids) {
  const bytes = tokenizer.decode(Uint32Array.from(ids));
  return decoder.decode(bytes);
}
