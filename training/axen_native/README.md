# AXEN native instruction starter v1

This is an original CC0-1.0 starter curriculum: 310 records covering short English
corrections, basic explanations, AXEN identity, integer arithmetic, runnable Python
demonstrations and code-output questions. No external model, scraped corpus or
third-party code was used to create it. The builder executes only its own authored
Python recipes and checks their exact printed results. This verifies the example
demonstrations, not generated model code or every possible edge case.

- `train.jsonl`: 248 records used for gradient updates.
- `validation.jsonl`: 31 records excluded from training.
- `test.jsonl`: 31 records excluded from training and epoch decisions.
- `manifest.json`: generation seed, split policy, counts and SHA-256 checksums.

Related code demonstrations, output questions and paraphrases share a recipe
group and stay in one split. Creator-name variants are also grouped. The loader
rejects duplicate IDs, cross-split prompt duplicates and shared groups. All
assistant tokens are supervised through successive masked windows, including
answers longer than the current 64-token context; this does not increase the
model's context capacity. Training and serving use the same prompt prefix.

Rebuild deterministically from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/build_axen_instruction_data.py
```

Train a separate candidate using the existing native BPE checkpoint:

```powershell
.\.venv\Scripts\python.exe scripts/finetune_aexn_gpt.py --dataset-dir training/axen_native --epochs 5 --batch-size 4 --device auto
```

The default output is
`checkpoints/aexn_gpt/candidates/instruction_starter_v1.pt`, with a matching
`.report.json` containing baseline/candidate validation and test losses, generation
samples, dataset hashes and the exact base/tokenizer hashes. The active checkpoint
is not overwritten. For a short pipeline check, add `--max-steps 8 --epochs 1` and
choose another candidate filename with `--output-checkpoint`.

This small dataset cannot establish broad language or programming competence.
More training on these records can overfit them. Assess unseen generations and
execute generated programs in the configured sandbox before considering an
upgrade. No improvement claim is made merely because training ran or loss fell.
