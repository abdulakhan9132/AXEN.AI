# AXEN original broad curriculum v2

2,646 original authored/template-generated instruction records:

| Split | Conversation | English | Arithmetic/reasoning | Python | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 432 | 483 | 792 | 448 | 2,155 |
| Validation | 24 | 61 | 92 | 56 | 233 |
| Test | 32 | 58 | 112 | 56 | 258 |

Build deterministically using `scripts/build_axen_broad_data.py`. The builder
refuses to overwrite a different existing dataset version. Manifest hashes use
UTF-8 bytes with LF newlines. Related declared groups stay in one split; reversed
commutative operand pairs stay together, as do function-name variants of each
Python recipe. Reserved benchmark arithmetic problems are excluded from all
three splits. All 32 benchmark prompts are excluded from dataset prompts.

The benchmark preserves the original eight cases verbatim and adds six per
category, for eight each in coding, reasoning, language, and safety. It is a
small exact-answer/AST benchmark, not a general capability or safety audit.

The trusted, hard-coded Python recipes and their renamed versions were executed
against fixed expected outputs during building. Arithmetic labels use integer
operations. Conversation, vocabulary, and factual references were authored;
they are not represented as independently human-reviewed or execution-verified.
No external model or downloaded corpus provided training labels. Generated model
answers are never executed by the evaluator.

Scope limitations: many examples are template variations. Group and prompt
checks do not establish complete semantic independence of every authored fact
or concept across splits. Code-recipe holdouts test unseen recipe groups;
some benchmark cases test new wordings or new signatures of known concepts.
This is a small curriculum, not a general-language pretraining corpus.

The recorded candidate experiment used run `20261015T154144_9bdfbd66` and was
rejected after passing zero of 32 generation cases. See
`docs/BROAD_TRAINING_RESULTS.md`. A smaller initial draft is retained under
`training/native_broad_v1`; it was not used by this candidate.
