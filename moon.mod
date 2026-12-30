name = "moonbitstack/moongguf"

version = "0.3.0"

readme = "README.md"

repository = "https://github.com/moonbitstack/moongguf"

license = "Apache-2.0"

keywords = [
  "gguf",
  "ggufv3",
  "ggml",
  "gguf-parser",
  "gguf-writer",
  "model-file",
  "model-weights",
  "weights",
  "tensor-index",
  "tensor-metadata",
  "quantization",
  "quantized-tensors",
  "block-size",
  "metadata",
  "llm",
  "llama",
  "mamba",
  "qwen",
  "inference",
  "ai",
  "model",
  "binary-format",
  "little-endian",
  "mmap",
  "imatrix",
  "sharding",
  "safetensors",
  "bitnet",
  "microscaling",
  "mxfp4",
  "mxfp6",
  "mxfp8",
  "k-quants",
  "i-quants",
]

description = "GGUF model files for MoonBit: metadata, the tensor index and the weights, read and written."

source = "src"

import {
  "moonbitstack/moonvar@0.6.0",
  "moonbitstack/moonjson@0.8.1",
  "moonbitstack/moonknob@0.5.1",
  "moonbitstack/moonnum@0.7.1",
  "moonbitstack/moonsft@0.3.0",
}
