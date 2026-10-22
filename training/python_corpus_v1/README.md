# AXEN technical pretraining corpus v1

This corpus contains 26 whole documentation files from CPython's pinned
`v3.13.0` tag. Source URLs, original SHA256 hashes, tokenizer hash and processed
binary hashes are in `manifest.json`. Downloads are cached in `raw/`.

| Split | Documents | Characters | BPE tokens |
| --- | ---: | ---: | ---: |
| Train | 22 | 905,797 | 443,389 |
| Validation | 2 | 47,006 | 22,969 |
| Test | 2 | 84,836 | 38,437 |

Validation contains the exceptions tutorial and JSON documentation. Test contains
the classes tutorial and collections documentation. Neither split is used for
gradient updates. Exact paragraphs of at least 80 normalized characters are
deduplicated with test/validation priority. Whole-document separation does not
guarantee semantic independence: Python concepts recur across chapters.

The material is English technical prose, Python examples and reference material.
It is broader than Shakespeare for programming purposes; it is **not** a large
general language/world-knowledge corpus. Some reStructuredText markup remains.
The existing 2,048-token AXEN byte-level BPE tokenizer is reused; it was trained on
Shakespeare and is not optimized for this corpus. Text is treated as data and is
never executed. No agent logs, private uploads or arbitrary repository files are
included.

## License and transformation notice

Copyright (c) 2001 Python Software Foundation; All Rights Reserved.
Python documentation is licensed under PSF License Version 2. Documentation code
examples are also available under the Zero-Clause BSD license. Complete upstream
license and copyright records are retained in:

- `raw/LICENSE`
- `raw/Doc__license.rst`
- `raw/Doc__copyright.rst`

Changes made by AXEN: strip some RST roles/directive lines, deduplicate exact long
paragraphs, assign entire source documents to splits, and tokenize with the
existing BPE tokenizer. Raw upstream files remain unmodified.

Rebuild/check cached artifacts from the project folder:

```powershell
.\.venv\Scripts\python.exe scripts/build_native_corpus.py
```

An existing manifest is reused only after binary/source/tokenizer integrity
checks. Do not edit a version in place; use a new directory/version for changes.
