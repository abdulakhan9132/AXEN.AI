# GitHub Transformer lesson set for AXEN

Source: https://github.com/Someshdiwan/How-Transformer-LLMs-Work

Pinned commit: `888a2e2c9c10a5ae0bdf3c0fba9647f1e8eebf0e`.

The source repository is an educational explanation/demo project. It is not a
large, validated conversation corpus. It includes a Phi-3 inspection workflow,
an encoder-decoder translation example, and a four-pair toy translation dataset.
No Phi-3 weights, foreign model checkpoints, tokenizers, dependency installers,
notebooks or upstream Python programs were executed or integrated into AXEN.
AXEN keeps its own decoder-only Transformer, BPE, agent and training interface.

## Dataset

48 assistant-authored, reviewed adaptations of source concepts:

| Split | Examples | Concept groups |
| --- | ---: | ---: |
| Train | 36 | 18 |
| Validation | 6 | 3 |
| Test | 6 | 3 |

Two paraphrases of each concept stay in one split. The validation/test concepts
are excluded from instruction updates, although related background knowledge
occurs across concepts and in the existing pretrained weights. This does not
prove semantic independence. The existing separate 32-case broader benchmark is
unchanged, with exact-prompt overlap checked before export.

Labels cover tokens, embeddings, attention, masking, feed-forward layers,
next-token prediction and training. The material is too small and specialized
to establish general coding, reasoning or fluent conversation. Labels have
assistant review, not independent human verification. All source-specific
dimensions/token IDs and broad intelligence claims were omitted. The attention
demo is not causal and uses unstabilized NumPy softmax; it was not substituted
for AXEN attention. Sinusoidal position encodings were not described as inherently
relative. All toy translation pairs were excluded, including an English/Hindi
pair that does not preserve the original meaning.

`manifest.json` records source paths, commit, snapshot checksums, split checksums
and review notes. `upstream/` retains a small reference snapshot. Whitespace was
normalized when storing those text files; hashes refer to the local snapshots.
Three stdlib-only tests passed, covering concept-split integrity, deliberate
leakage rejection, and source/license availability. Upstream code was not run.

## Attribution and license

Source project: Someshdiwan/How-Transformer-LLMs-Work, by its contributors.
The upstream Apache License 2.0 is preserved in `upstream/LICENSE`; retain it and
this attribution when redistributing these adaptations. No upstream NOTICE file
was present in the inspected tree. No endorsement by the repository author is
implied. Changes: selected short educational concepts, corrected/simplified
some descriptions, wrote question/answer lessons, grouped/split them, and added
provenance. The original source snapshot remains reference data.

## Windows training command

Run from the AXEN project folder when enough RAM is free:

```powershell
.\.venv\Scripts\python.exe main.py training start --config configs/native_training_github_transformer.json --foreground
```

This creates a separate candidate initialized from the earlier 3.48M-parameter
AXEN checkpoint. It uses the RTX 3050 through CUDA, FP16, batch size one,
accumulation four, context 128, learning rate 0.0001 and up to 128 updates.
It evaluates held-out lessons and the unchanged broader benchmark. It does not
overwrite or deploy the live model. A passing candidate still requires review.
The preset has been prepared; no completed training run from this dataset is
claimed. The latest initial memory check showed only 89 MB free and 98.9% usage,
so training was not launched during preparation. CUDA also needs system RAM.

Rebuild/check the version and run the lightweight data tests:

```powershell
.\.venv\Scripts\python.exe scripts/build_github_transformer_lessons.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_github_transformer_dataset.py -v
```
