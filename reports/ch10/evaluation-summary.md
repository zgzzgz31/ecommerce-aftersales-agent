# Ch10 training and evaluation checkpoint

Status2026-11-13: actual trained model, evaluation completed and human labels/errors reviewed. Runtime, batch persistence, admin page and final acceptance remain to be implemented. No live classifier activation or original-service deployment yet.

Model `hfl/chinese-roberta-wwm-ext`, full parameter fine-tuning102280721/102280721. Original model download timed out; user authorized the named same-model mirror, source identity and hashes in model-source-evidence.md. Training data2587, validation161, test161. Original augmented split provenance cannot be independently reconstructed, holdout bytes remain original. Five near-duplicate training rows quarantined after user review, no further augmentation.

Training8epochs, seed42, BF16, batch4×accumulation4, max_length128. Bestepoch6, elapsed283.147seconds, peakallocatedGPU1885870592bytes. BestweightSHA256 `92f5cb2cde8fa58184530a4af8416fa1ff7476436bf695ffc21aeb986d636663`.

| Evaluation | Samples | Macro-F1 | Micro-F1 | Exact label-set match |
|---|---:|---:|---:|---:|
| Validation at0.5 baseline | 161 | 0.962589 | See local report | See local report |
| Validation-selected0.30 threshold | 161 | 0.966819 | See local report | See local report |
| Frozen uploaded test at0.30 | 161 | 0.971399 | 0.972527 | 154/161 =95.65% |
| Confirmed LCQ records | 10 | 3 supported classes only | 0.909091 | 8/10 |
| Confirmed unique LCQ phrases | 7 | 3 supported classes only | 0.875000 | 5/7 |
| Confirmed synthetic challenges | 6 | 9 supported classes only | 0.960000 | 5/6 |

Test fallback0 and truncated0. Each uploaded test category has9–14positives, so high aggregate scores do not establish robust production accuracy. The low-confidence pool has unknown source provenance except positively identified script sessions; the10records above exclude21known scripted rows. All-17macro-F1 including zero-support classes is0.17647for the small LCQ sample and0.52941for challenges; neither is a17-class real-domain estimate.

Seven test mismatches were shown to the user, who answered “可以按照原标”; all retained as model errors with original ground truth. Actual synthetic challenge labels were shown and confirmed, and one challenge missed quality issue while predicting repair. Two LCQ phrases about returning cancelled orders incorrectly added order modification. Neither model weights, threshold nor frozen test labels were changed after seeing these errors.

Detailed local artifacts: baseline-eval/validation-thresholds.json, test-report.json, test-errors.jsonl, test-errors-reviewed.jsonl, test-error-review.json, test-confusion-matrices.png, real-domain-review.json, unseen-challenge-report.json. Question-level files stay local rather than being committed as public data. The17subplotPNG was visually checked with readable Chinese headings. Test reportSHA256 `f2b19dcf04950d24a14756de2b404f10a80a2ddebcb1a6c444127ebc866a262a`.

Local artifact `.models/ch10/topic-v1`, model_id `ch10-topic-92f5cb2cde8fa581`, genuinelytrained and human-reviewed candidate; `production_ready=false` pending integration validation. Formalcode-review verdict is separately recorded in dev-notes/ch10.md. This checkpoint does not claim the whole chapter complete.
