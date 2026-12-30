# blast — train and use small local models, in Blood

<div align="center">

<img src="docs/banner.svg" alt="blast — train and use small local models, in Blood." width="100%">

[![version](https://img.shields.io/badge/version-0.1.0-fb923c?style=flat-square)](CHANGELOG.md)
[![license](https://img.shields.io/badge/license-MIT-fb923c?style=flat-square)](LICENSE)
[![language](https://img.shields.io/badge/language-Blood-fb923c?style=flat-square)](https://github.com/anomalyco/blood)
[![tests](https://img.shields.io/badge/tests-27%20passed-2ea043?style=flat-square)](#tests)

**Train and use small local models, in Blood.**

</div>

`blast` is a model-building toolkit written in [Blood](https://github.com/anomalyco/blood) for the
small local models you run on Apple hardware (Ollama, MLX-class small language models) — the parts
that make sense in a fast native language with no Python ecosystem. One binary:

| Piece | What it does |
| --- | --- |
| **Tokenizer** | Byte-level BPE: train merges from a corpus, encode text to ids, decode back to bytes, JSON vocabulary file. |
| **Dataset tools** | Validate a JSONL training file (`{"text": "..."}` per line), count tokens, histogram record lengths, deterministic train/val split with shards. |
| **Vector store** | Embed a corpus through a local Ollama endpoint (`127.0.0.1:11434/api/embed`), store the vectors in a JSONL index, cosine top-k search. |
| **Eval scorer** | Exact match, token-level F1, and a unigram-model perplexity proxy over JSONL cases. |
| **Numeric kernels** | Softmax, log-softmax, cross-entropy and its gradient, a finite-difference gradient check, a LoRA rank helper and merge. |

No paid API, no keys, no network beyond the local Ollama endpoint.

## Build and run

Requires Blood 0.0.26 or newer.

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood pkg lock
blood check
blood test
blood build blood_blast_cli.main -o blast
```

## Usage

```sh
./blast train-bpe FILE VOCAB_SIZE OUT.json
./blast encode VOCAB.json FILE [IDS_OUT]
./blast decode VOCAB.json IDS_FILE OUT
./blast stats FILE.jsonl VOCAB.json [BUCKET_WIDTH]
./blast split FILE.jsonl VAL_PERCENT OUT_DIR [SHARDS]
./blast embed INDEX.jsonl MODEL DOCS.txt [ENDPOINT]
./blast search INDEX.jsonl MODEL QUERY [TOP_K] [ENDPOINT]
./blast eval FILE.jsonl
./blast kernels
```

Real runs on 2026-12-30 (Blood 0.0.26, macOS arm64):

```text
$ ./blast train-bpe ~/Dev/active/blood/README.md 420 vocab.json
tokens: 420 (256 bytes + 164 merges)
corpus bytes: 10100
corpus tokens: 5712  bytes/token: 1.7682
vocab: vocab.json

$ ./blast encode vocab.json README.md ids.txt
bytes: 10100  tokens: 5712  bytes/token: 1.7682
ids: ids.txt

$ ./blast decode vocab.json ids.txt back.md
decoded 5712 tokens -> 10100 bytes          # cmp README.md back.md: identical

$ ./blast stats examples/sample.jsonl vocab.json 4
lines: 12  records: 12  blanks: 0  invalid: 0
bytes: 768  tokens: 491  min: 27  max: 52  mean: 40.9167
length histogram (bucket width 4):
  24-27: 1 #
  28-31: 2 ##
  ...
  52-55: 2 ##

$ ./blast split examples/sample.jsonl 25 /tmp/blast-split 2
train: 7  val: 5  (25% validation)
shards: 2 train + 2 val

$ ./blast embed index.jsonl nomic-embed-text docs.txt
embedded: 4  index records: 4  model: nomic-embed-text

$ ./blast search index.jsonl nomic-embed-text "how do tokens convert back to text?" 2
0.7535  doc-0  The tokenizer turns text into token ids.
0.4538  doc-3  Datasets are split into train and validation shards.

$ ./blast eval examples/cases.jsonl
c1  exact  token-F1 1.0000
c2         token-F1 0.8571
c3         token-F1 0.3333
c4         token-F1 0.9091
cases: 4  exact: 1  mean token-F1: 0.7749  unigram perplexity: 13.8219

$ ./blast kernels
softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.000986]
cross-entropy(logits, target 0) = 0.4170
cross-entropy(logits, target 2) = 2.3170
gradient check (max |analytic - numeric|) = 2.105761121029559e-10
LoRA rank 8 on 512x512: 8192 trainable params, scale 2.0000
```

Dataset record format (one JSON object per line, extra fields ignored):

```json
{"text": "The tokenizer turns text into ids and back again."}
```

Evaluation case format:

```json
{"id": "c1", "expected": "the cat sat on the mat", "actual": "the cat sat on the mat"}
```

![blast running in a terminal](docs/screenshot.png)

## Tests

```sh
$ blood check
ok: check

$ blood test
ok listed=0 picked=27 executed=6 passed=27 failed=0 skipped=0 refused=0 cached=21

$ blood build blood_blast_cli.main -o blast
ok: built blood_blast_cli.main -> blast
```

27 tests cover: byte-token round trips, BPE training on a known string, encode/decode identity for
ASCII and UTF-8, vocabulary JSON round trip, JSONL validation with line numbers, token stats and
histogram, deterministic split and sharding, softmax/log-softmax/cross-entropy against known
values (ln 2, ln 4), the analytic gradient against finite differences (max error 2.1e-10), LoRA
parameter count/scale/merge, cosine search ranking, index JSONL round trip, and an Ollama
`/api/embed` response parsed through the HTTP stub.

## Layout

```text
tokenizer.blood   byte-level BPE, vocab JSON
dataset.blood     JSONL validate / stats / split / shards
vector.blood      Ollama /api/embed, cosine search, JSONL index
eval.blood        exact match, token F1, unigram perplexity
kernels.blood     softmax, cross-entropy, gradient check, LoRA
cli/main.blood    the blast binary
examples/         sample.jsonl, cases.jsonl
```

## What this is not

Blood 0.0.26 has no ML framework, no tensor/autograd runtime and no GPU/MLX binding, and `pkg/gguf`
reads GGUF metadata rather than running inference. `blast` is therefore the honest shell around
those: preprocessing, data hygiene, a retrieval index, scoring and kernels a real trainer would
call — **not** a trainer. A real gradient-descent loop over model weights is not something this
toolkit fakes.

## Originality

Checked the Blood repo (`pkg/`, `apps/`, `std/`) and the published team repos: no tokenizer/BPE,
no dataset splitter, no embedding index, no softmax/cross-entropy/LoRA kernels. `assay` scores
exact/contains/prefix; `blast` adds token F1 and unigram perplexity. `trail` is an agent-loop
journal. The unusual bit is the whole pre-training/data path in one native Blood binary, no
Python.

## License

MIT © NovaTerra Ventures LLC. See [LICENSE](LICENSE).
