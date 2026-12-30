# Changelog

All notable changes to this project are documented in this file.

## [0.1.0] - 2026-12-30

### Added

- `tokenizer`: byte-level BPE `train(text, vocab_size)`, `encode`, `decode`, vocabulary JSON
  (`tokens`, `merge_a`, `merge_b`), deterministic tie-breaking; 6 tests.
- `dataset`: JSONL validation with line numbers, token counts + length histogram, deterministic
  hash-based train/val `split`, round-robin `shards`; 5 tests.
- `vector`: Ollama `/api/embed` client, cosine similarity, JSONL index, stable top-k `search`;
  4 tests including an HTTP stub reply.
- `eval`: exact match, token-level F1, add-one unigram perplexity proxy, JSONL case runner; 6 tests.
- `kernels`: stable softmax, log-softmax, cross-entropy, analytic gradient, finite-difference
  gradient check, LoRA parameter count / scale / merge; 6 tests.
- CLI `blast` with `train-bpe`, `encode`, `decode`, `stats`, `split`, `embed`, `search`, `eval`,
  `kernels`; real run on the Blood README (1.77 bytes/token, byte-identical decode) and on local
  Ollama `nomic-embed-text`.
- MIT license (NovaTerra Ventures LLC), README, banner, logo, screenshot, examples.
