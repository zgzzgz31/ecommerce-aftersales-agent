"""Prepare a non-destructive, traceable derivative of the supplied JSONL zip.

No model calls, augmentation, relabeling or split reshuffling. Near duplicates
are review candidates, never automatically declared leakage or deleted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from difflib import get_close_matches, SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import zipfile

from app.knowledge.privacy import redact_pii, contains_pii


TAXONOMY_PATH = Path('configs/ch10/topic-taxonomy.json')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized(text: str) -> str:
    return re.sub(r'[^\u4e00-\u9fffA-Za-z0-9]', '', unicodedata.normalize('NFKC', text)).lower()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path: Path, rows) -> None:
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def prepare(source: Path, output: Path, report_path: Path) -> dict:
    # A fresh output directory prevents accidental replacement of an earlier
    # human-reviewed derivative. The original archive is read only.
    if output.exists() or report_path.exists():
        raise ValueError('Output already exists; use a new version directory/report path')
    taxonomy_bytes = TAXONOMY_PATH.read_bytes()
    taxonomy = json.loads(taxonomy_bytes)
    labels = [item['name'] for item in taxonomy['labels']]
    assert len(labels) == len(set(labels)) == 17
    source_bytes = source.read_bytes()
    raw, splits, groups = {}, {}, {}
    for_split = ('train', 'val', 'test')
    with zipfile.ZipFile(source) as archive:
        if set(archive.namelist()) != {name + '.jsonl' for name in for_split}:
            raise ValueError('Expected only train.jsonl, val.jsonl and test.jsonl')
        if sum(info.file_size for info in archive.infolist()) > 20_000_000:
            raise ValueError('Archive is larger than the approved dataset')
        for name in for_split:
            raw[name] = archive.read(name + '.jsonl')
            entries = []
            for number, line in enumerate(raw[name].decode('utf-8-sig').splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                text, assigned = row.get('text'), row.get('labels')
                if (set(row) != {'text', 'labels'} or not isinstance(text, str) or not text.strip()
                    or not isinstance(assigned, list) or not assigned
                    or any(not isinstance(label, str) or label not in labels for label in assigned)
                    or len(assigned) != len(set(assigned))):
                    raise ValueError(f'Invalid record at {name}:{number}')
                entries.append({'source_split': name, 'source_line': number,
                    'record_id': digest(f'{name}:{number}:{text}'.encode()),
                    'text': text, 'labels': assigned, 'normalized_key': normalized(text)})
            splits[name] = entries
            grouped = defaultdict(list)
            for row in entries:
                grouped[row['normalized_key']].append(row)
            groups[name] = grouped
    conflicts = [f'{name}:{rows[0]["source_line"]}' for name in for_split
                 for rows in groups[name].values() if len({tuple(sorted(r['labels'])) for r in rows}) > 1]
    if conflicts:
        raise ValueError(f'Conflicting labels need review first: {conflicts}')
    cross_exact = {f'{left}:{right}': len(set(groups[left]) & set(groups[right]))
                   for left, right in (('train','val'), ('train','test'), ('val','test'))}
    if any(cross_exact.values()):
        raise ValueError('Cross-split exact duplicates need review before preparing data')

    retained, removed = [], []
    seen = {}
    for row in splits['train']:
        key = row['normalized_key']
        if key in seen:
            removed.append({'source_line': row['source_line'], 'retained_source_line': seen[key],
                'reason': 'same_normalized_training_text_and_labels', 'record_id': row['record_id']})
        else:
            seen[key] = row['source_line']
            retained.append(row)
    privacy_flags = []
    for name, rows in splits.items():
        for row in rows:
            if contains_pii(row['text']):
                privacy_flags.append({'split':name, 'source_line':row['source_line'],
                    'redacted_preview':redact_pii(row['text']), 'review_status':'pending',
                    'instruction':'疑似地址/标识符匹配，人工核对后在新版本脱敏；过宽的规则可能吞掉诉求，不自动改写。'})

    near = []
    train_keys = list(groups['train'])
    for name in ('val', 'test'):
        for key, rows in groups[name].items():
            for match in get_close_matches(key, train_keys, n=1, cutoff=.92):
                if match == key:
                    continue
                row, training = rows[0], groups['train'][match][0]
                near.append({'evaluation_split': name, 'evaluation_source_line': row['source_line'],
                    'evaluation_text': row['text'], 'evaluation_labels': row['labels'],
                    'training_source_lines': [r['source_line'] for r in groups['train'][match]],
                    'training_text': training['text'], 'training_labels': training['labels'],
                    'similarity': round(SequenceMatcher(None,key,match).ratio(),6),
                    'review_status':'pending', 'decision':None,
                    'instruction':'人工核对是否为同源增强；不自动认定泄漏，不移动验证/测试记录。'})
    audit_rows, selected = [], set()
    for label in labels:
        candidates = [r for r in splits['val'] if label in r['labels']]
        candidates.sort(key=lambda r:r['record_id'])
        for row in candidates[:3]:
            if row['record_id'] not in selected:
                selected.add(row['record_id'])
                audit_rows.append(row)
    # Independent real-user review should not be replaced with automated
    # inspection. This file is explicitly pending, never marked approved.
    audit_rows = [{**{k:r[k] for k in ('record_id','source_split','source_line','text')},
                   'proposed_labels':r['labels'], 'reviewed_labels':None,
                   'review_status':'pending','reviewer':None} for r in audit_rows]
    counts = {}
    for name in for_split:
        data = retained if name == 'train' else splits[name]
        frequency = Counter(label for row in data for label in row['labels'])
        if any(frequency[label] == 0 for label in labels):
            raise ValueError(f'Missing label coverage in {name}')
        counts[name] = {'input_rows':len(splits[name]), 'output_rows':len(data),
            'positive_labels':{label:frequency[label] for label in labels},
            'label_cardinality':dict(Counter(len(row['labels']) for row in data))}
    manifest = {'status':'prepared_pending_human_review', 'ready_for_training':False,
        'source_archive':str(source.resolve()), 'source_sha256':digest(source_bytes),
        'taxonomy_version':taxonomy['version'], 'taxonomy_sha256':digest(taxonomy_bytes),
        'split_policy':'preserve_user_splits_no_new_augmentation',
        'source_origin':'user_provided_real_or_synthetic_unknown',
        'source_augmentation':'user_reports_train_already_augmented_original_lineage_unavailable',
        'counts':counts, 'removed_training_duplicates':removed,
        'cross_split_exact_overlap':cross_exact,
        'privacy_review_candidates':len(privacy_flags),
        'near_duplicate_candidates':len(near), 'human_audit_rows':len(audit_rows),
        'cautions':['增强前80/10/10和源问题分组无元数据，不能独立核实。',
                    '近重复只作候选，短句相似不证明同源。',
                    '买大了想退已在训练集，不作为未见测试成功证明。',
                    '测试集每类正例支持量有限，必须随指标披露。',
                    '人工抽审文件尚未审核；不能将模型复标算成人工。',
                    '当前不追加增强或模拟数据；真实问题池另做脱敏评估。']}
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'train.jsonl', ({'text':r['text'],'labels':r['labels']} for r in retained))
    # Byte-identical frozen holdouts. No typo correction or relabeling here.
    for name in ('val','test'):
        (output/f'{name}.jsonl').write_bytes(raw[name])
        assert (output/f'{name}.jsonl').read_bytes() == raw[name]
    write_jsonl(output/'lineage.jsonl', ({k:r[k] for k in ('record_id','source_split','source_line')}
        for name in for_split for r in (retained if name=='train' else splits[name])))
    write_json(output/'near-duplicate-review.json',near)
    write_json(output/'privacy-review.json',privacy_flags)
    write_jsonl(output/'annotation-review.jsonl',audit_rows)
    manifest['output_sha256']={name:digest((output/f'{name}.jsonl').read_bytes()) for name in for_split}
    write_json(output/'manifest.json',manifest)
    report_path.parent.mkdir(parents=True,exist_ok=True)
    write_json(report_path,manifest)
    assert source.read_bytes()==source_bytes
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    result=prepare(args.source,args.output,args.report)
    print(json.dumps({'status':result['status'], 'counts':{name:info['output_rows'] for name,info in result['counts'].items()},
        'near_duplicate_candidates':result['near_duplicate_candidates'],
        'privacy_review_candidates':result['privacy_review_candidates'],
        'human_audit_rows':result['human_audit_rows']},ensure_ascii=False))
