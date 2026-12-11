import json
import zipfile

import pytest

from scripts.prepare_ch10_dataset import prepare


@pytest.mark.parametrize("bad_train", [
    [{"text": "同一原话", "labels": ["运费"]}, {"text": "同一原话", "labels": ["价保"]}],
    [{"text": "运费谁付", "labels": ["运费", "运费"]}],
    [{"text": "运费谁付", "labels": ["not-a-topic"]}],
])
def test_prepare_rejects_conflict_duplicate_or_unknown_labels(tmp_path, bad_train):
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for split in ("train", "val", "test"):
            rows = bad_train if split == "train" else [{"text": f"{split}独立问题", "labels": ["运费"]}]
            archive.writestr(f"{split}.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    with pytest.raises(ValueError):
        prepare(source, tmp_path / "prepared", tmp_path / "report.json")
    assert not (tmp_path / "prepared").exists()
