// Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE).

import fs from "node:fs";

export function splitLast(entry, parts) {
  const last = entry.shape[entry.shape.length - 1];
  if (last % parts !== 0) throw new Error(`Last axis ${last} is not divisible by ${parts}`);
  const chunk = last / parts;
  const outer = entry.data.length / last;
  const result = [];
  for (let p = 0; p < parts; p++) {
    const data = new Float32Array(outer * chunk);
    for (let o = 0; o < outer; o++) {
      data.set(entry.data.subarray(o * last + p * chunk, o * last + (p + 1) * chunk), o * chunk);
    }
    result.push({ data, shape: [...entry.shape.slice(0, -1), chunk] });
  }
  return result;
}

export function transpose2d(entry) {
  const [rows, cols] = entry.shape;
  const data = new Float32Array(entry.data.length);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) data[j * rows + i] = entry.data[i * cols + j];
  }
  return { data, shape: [cols, rows] };
}

export function assign(param, right) {
  const shape = right.shape;
  if (shape.length !== param.shape.length || shape.some((dim, i) => dim !== param.shape[i])) {
    throw new Error(`Shape mismatch. Left: ${param.shape}, Right: ${shape}`);
  }
  param.assign(right.data, shape);
  return param;
}

export function loadSafetensors(filePath) {
  const buf = fs.readFileSync(filePath);
  const headerLen = Number(buf.readBigUInt64LE(0));
  const header = JSON.parse(buf.subarray(8, 8 + headerLen).toString("utf8"));
  const dataOffset = 8 + headerLen;
  const tensors = {};
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (info.dtype !== "F32") throw new Error(`Unsupported dtype ${info.dtype} for ${name}`);
    const start = dataOffset + info.data_offsets[0];
    const end = dataOffset + info.data_offsets[1];
    const bytes = buf.subarray(start, end);
    const aligned = bytes.byteOffset % 4 === 0
      ? new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
      : new Float32Array(bytes);
    tensors[name] = { shape: info.shape, data: Float32Array.from(aligned) };
  }
  return tensors;
}

export async function downloadFile(url, destination, backups = []) {
  const urls = [url, ...backups].filter(Boolean);
  let lastError = null;
  for (let i = 0; i < urls.length; i++) {
    const downloadUrl = urls[i];
    try {
      const response = await fetch(downloadUrl, {
        headers: {
          "User-Agent": "llm-from-scratch-node",
          "Accept-Encoding": "identity",
        },
      });
      if (!response.ok) throw new Error(`HTTP ${response.status} for ${downloadUrl}`);
      const fileSize = Number(response.headers.get("content-length") || 0);
      if (fileSize && fs.existsSync(destination) && fs.statSync(destination).size === fileSize) {
        console.log(`File already exists and is up-to-date: ${destination}`);
        return;
      }
      const tmp = `${destination}.partial`;
      const file = fs.createWriteStream(tmp);
      const reader = response.body.getReader();
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        file.write(Buffer.from(value));
        received += value.length;
      }
      await new Promise((resolve, reject) => {
        file.end((err) => (err ? reject(err) : resolve()));
      });
      if (fileSize && received !== fileSize) throw new Error(`Incomplete download from ${downloadUrl}`);
      fs.renameSync(tmp, destination);
      return;
    } catch (err) {
      lastError = err;
      if (i + 1 === urls.length) {
        if (fs.existsSync(destination)) {
          console.log(`Could not verify the download online. Using local file: ${destination}`);
          return;
        }
        throw err;
      }
      console.log(`Download from ${downloadUrl} failed. Trying ${urls[i + 1]}.`);
    }
  }
  throw lastError;
}
