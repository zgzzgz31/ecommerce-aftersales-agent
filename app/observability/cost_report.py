"""Persist an operator-requested Langfuse report; viewing never queries upstream."""

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

from app.observability.metrics import _validate_range

REPORT_PATH = Path(__file__).resolve().parents[2] / 'reports/ch09/intent-cost-report.json'
_refresh_lock = asyncio.Lock()


class CostReportService:
    def __init__(self, path: Path = REPORT_PATH):
        self.path = path

    def read(self) -> dict:
        try:
            report = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(report, dict):
                raise ValueError('Invalid cost report')
            return report
        except (FileNotFoundError, ValueError):
            return {'status': 'not_generated', 'items': []}

    async def rebuild(self, client, start: datetime, end: datetime) -> dict:
        _validate_range(start, end)
        async with _refresh_lock:
            items = await client.aggregate_usage(start, end, detailed=True)
            total_tokens = sum(item['total_tokens'] for item in items)
            items = sorted(items, key=lambda item: -item['total_tokens'])
            for item in items:
                item['average_tokens'] = item['total_tokens'] / item['requests'] if item.get('requests') else 0
                item['token_share'] = item['total_tokens'] / total_tokens if total_tokens else 0
            report = {
                'status': 'ok', 'source': 'self_hosted_langfuse',
                'generated_at': datetime.now(timezone.utc).isoformat(),
                'range': {'from': start.isoformat(), 'to': end.isoformat()}, 'items': items,
                'summary': {
                    'requests': sum(item.get('requests', 0) for item in items),
                    'llm_calls': sum(item.get('llm_calls', 0) for item in items),
                    'total_tokens': total_tokens, 'intent_count': len(items),
                    'highest_intent': items[0]['intent'] if items else None,
                    'highest_label': items[0].get('label', items[0]['intent']) if items else None,
                    'cost': sum(item['cost'] for item in items) if all(item.get('cost') is not None for item in items) else None,
                },
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, suffix='.tmp', delete=False) as file:
                    temporary = file.name
                    json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(temporary, self.path)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
            return report


def confidence_configuration(config) -> dict:
    path = Path(__file__).resolve().parents[2] / 'evals/ch09/confidence-threshold-v1.json'
    try:
        calibration = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        calibration = {}
    return {
        'current': {'rerank_min_score': config.knowledge_rerank_min_score,
                    'top1_min_score': config.knowledge_confidence_top1_min_score,
                    'min_evidence_count': config.knowledge_confidence_min_evidence_count,
                    'min_score_margin': config.knowledge_confidence_min_score_margin},
        'source': 'evals/ch09/confidence-threshold-v1.json',
        'calibration': {key: calibration.get(key) for key in ('case_count', 'answerable_recall', 'unknown_refusal_rate', 'selected_configuration', 'dataset_sha256')},
    }
