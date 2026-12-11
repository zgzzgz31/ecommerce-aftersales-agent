# ch04 Retrieval Evaluation Set

`retrieval-v1.jsonl` is the fixed 50-case retrieval dataset for chapter 4. It
contains ten cases in each of these buckets: `A_policy`, `B_model`,
`C_colloquial`, `D_unknown`, and `E_multi`.

Each JSONL row has these fields:

- `id`: stable case ID from `A01` through `E10`.
- `bucket`: retrieval scenario bucket.
- `difficulty`: `easy`, `medium`, or `hard`.
- `query`: the user query evaluated by the retrieval runner.
- `ground_truth`: selectors resolved against authoritative ingested chunks.
- `answerable`: whether the knowledge source asserts an answer.
- `expected_facts`: facts that a supported answer must cover.

A ground-truth selector has exactly `section_path_suffix` and
`answer_contains`. A selector matches a chunk only when the persisted section
path ends in the suffix and the chunk answer contains the stated text. This
keeps the dataset independent of database-generated chunk IDs. Unknown cases
have `answerable: false`, an empty `ground_truth` list, and no expected facts.

Run `python -m pytest tests/unit/test_ch04_dataset.py -q` to validate the
dataset shape, balance, and selector resolution after real Markdown ingestion.
