"""Fake-runtime integration coverage for the complete ch04 evaluator."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path

from langchain_core.messages import AIMessage
import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.evaluation.faithfulness import FaithfulnessJudge, FaithfulnessJudgeError
from app.evaluation.runner import (
    EvaluationInfrastructureError,
    EvaluationRunner,
    evaluate_to_directory,
    load_dataset,
)
from app.evaluation.schemas import EvaluationDatasetCase, ModelNames
from app.knowledge.schemas import QueryUnderstanding
from app.models.db_models import FaithCase, KnowledgeChunk
from app.repositories.faith_case_repo import FaithCaseRepository
from knowledge_runtime.schemas import KnowledgeFilter, SearchHit
from scripts.evaluate_ch04 import parse_args
import scripts.evaluate_ch04 as evaluate_cli


PROJECT_ROOT = Path(__file__).parents[2]


class RecordingUnderstanding:
    def __init__(self):
        self.calls: list[str] = []

    async def understand(self, raw_query, allowed):
        self.calls.append(raw_query)
        return QueryUnderstanding(
            canonical_query=f"canonical {raw_query}",
            synonyms=("shared synonym",),
            filters=KnowledgeFilter(category="policy", content_type="faq"),
        )


class FailingUnderstanding:
    async def understand(self, raw_query, allowed):
        raise RuntimeError("provider timeout with sensitive details")


class RecordingRuntime:
    def __init__(self, answer_chunk_id: int, *, fail_at: int | None = None):
        self.answer_chunk_id = answer_chunk_id
        self.fail_at = fail_at
        self.requests = []
        self._scores = {
            "dense": 0.80,
            "bm25": 0.75,
            "hybrid": 0.90,
            "hybrid_rerank": 0.95,
        }

    async def search(self, request):
        self.requests.append(request)
        if self.fail_at == len(self.requests):
            raise RuntimeError("external failure with potentially sensitive details")
        if "unknown" in request.dense_query:
            return []
        return [
            SearchHit(id=self.answer_chunk_id, score=self._scores[request.strategy])
        ]


class FixedModel:
    def __init__(self, content: str):
        self.content = content
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.content)


class ScoreAwareJudge:
    def __init__(self):
        self.calls = []

    async def judge(self, raw_query, answer, evidence):
        self.calls.append((raw_query, answer, evidence))
        score = evidence[0].score if evidence else None
        faithful = score not in {0.80, 0.95}
        return {
            "faithful": faithful,
            "reason": "fixture false" if not faithful else "fixture true",
        }


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as db_session:
        yield db_session
    await engine.dispose()


@pytest_asyncio.fixture
async def seeded_chunk(session):
    row = KnowledgeChunk(
        category="policy",
        questions="return window",
        answer="Returns are accepted within seven days.",
        section_path="Policy > Return window",
        content_type="faq",
        vectorize_status="done",
    )
    session.add(row)
    await session.commit()
    return row


def _cases():
    return [
        EvaluationDatasetCase.model_validate(
            {
                "id": "A01",
                "bucket": "A_policy",
                "difficulty": "easy",
                "query": "raw answerable",
                "ground_truth": [
                    {
                        "section_path_suffix": "Return window",
                        "answer_contains": "seven days",
                    }
                ],
                "answerable": True,
                "expected_facts": ["seven days"],
            }
        ),
        EvaluationDatasetCase.model_validate(
            {
                "id": "D01",
                "bucket": "D_unknown",
                "difficulty": "hard",
                "query": "raw unknown",
                "ground_truth": [],
                "answerable": False,
                "expected_facts": [],
            }
        ),
    ]


def _models():
    return ModelNames(
        embedding="BAAI/bge-m3",
        reranker="BAAI/bge-reranker-v2-m3",
        llm="deepseek-flash",
        judge="deepseek-flash",
    )


def _runner(session, runtime, understanding, judge, self_check=None, answer=None):
    return EvaluationRunner(
        session=session,
        runtime=runtime,
        understanding=understanding,
        self_check_model=self_check or FixedModel(
            '{"useful": true, "reason": "evidence is useful"}'
        ),
        answer_model=answer or FixedModel("Supported answer [1]"),
        judge=judge,
        faith_cases=FaithCaseRepository(session),
        dense_top_k=50,
        bm25_top_k=50,
        top_k=10,
    )


def test_dataset_loader_validates_all_rows_and_hashes_exact_bytes():
    path = PROJECT_ROOT / "evals" / "ch04" / "retrieval-v1.jsonl"

    cases, digest = load_dataset(path)

    assert len(cases) == 50
    assert cases[0].case_id == "A01"
    assert cases[-1].case_id == "E10"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_requires_explicit_dataset_and_output_paths():
    args = parse_args(
        [
            "--dataset", "evals/ch04/retrieval-v1.jsonl",
            "--output", "reports/ch04",
        ]
    )

    assert args.dataset == Path("evals/ch04/retrieval-v1.jsonl")
    assert args.output == Path("reports/ch04")


@pytest.mark.asyncio
async def test_cli_disposes_database_engine_after_evaluation_failure(
    monkeypatch, tmp_path
):
    class FakeEngine:
        disposed = False

        async def dispose(self):
            self.disposed = True

    class FakeContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def rollback(self):
            return None

    class FailingRunner:
        def __init__(self, **_kwargs):
            pass

        async def evaluate(self, *_args, **_kwargs):
            raise RuntimeError("sanitized fixture failure")

    class FakeRuntimeSettings:
        bge_model_name = "BAAI/bge-m3"
        reranker_model_name = "BAAI/bge-reranker-v2-m3"

    fake_engine = FakeEngine()
    understanding_options = []
    monkeypatch.setattr(evaluate_cli, "engine", fake_engine, raising=False)
    monkeypatch.setattr(evaluate_cli, "load_dataset", lambda _path: ([], "d" * 64))
    monkeypatch.setattr(evaluate_cli, "RuntimeSettings", FakeRuntimeSettings)
    monkeypatch.setattr(evaluate_cli, "KnowledgeRuntimeClient", lambda *_a, **_k: FakeContext())
    monkeypatch.setattr(evaluate_cli, "AsyncSessionLocal", lambda: FakeContext())
    monkeypatch.setattr(evaluate_cli, "EvaluationRunner", FailingRunner)
    monkeypatch.setattr(
        evaluate_cli,
        "QueryUnderstandingService",
        lambda **options: understanding_options.append(options) or object(),
    )
    monkeypatch.setattr(evaluate_cli, "FaithCaseRepository", lambda _session: object())
    monkeypatch.setattr(evaluate_cli, "FaithfulnessJudge", lambda _model: object())
    monkeypatch.setattr(evaluate_cli, "_chat_model", lambda **_kwargs: object())

    with pytest.raises(RuntimeError, match="sanitized fixture failure"):
        await evaluate_cli._run(
            evaluate_cli.parse_args(
                ["--dataset", "dataset.jsonl", "--output", str(tmp_path)]
            )
        )

    assert fake_engine.disposed is True
    assert understanding_options == [{"fail_on_error": True}]


@pytest.mark.asyncio
async def test_runner_understands_once_shares_inputs_and_persists_only_false_production_case(
    session, seeded_chunk
):
    understanding = RecordingUnderstanding()
    runtime = RecordingRuntime(seeded_chunk.id)
    judge = ScoreAwareJudge()
    runner = _runner(session, runtime, understanding, judge)

    report = await runner.evaluate(
        _cases(),
        dataset_path="evals/ch04/retrieval-v1.jsonl",
        dataset_sha256="b" * 64,
        models=_models(),
        started_at=datetime(2026, 9, 20, tzinfo=timezone.utc),
    )
    await session.commit()

    assert understanding.calls == ["raw answerable", "raw unknown"]
    assert len(runtime.requests) == 8
    for offset in (0, 4):
        requests = runtime.requests[offset:offset + 4]
        assert [request.strategy for request in requests] == [
            "dense", "bm25", "hybrid", "hybrid_rerank"
        ]
        shared = []
        for request in requests:
            payload = request.model_dump()
            payload.pop("strategy")
            shared.append(payload)
        assert shared == [shared[0]] * 4

    assert set(report.strategies) == {
        "dense", "bm25", "hybrid", "hybrid_rerank"
    }
    assert len(judge.calls) == 8
    assert all(
        result.faithfulness.reason
        for case in report.cases
        for result in case.strategies.values()
    )
    persisted = list((await session.scalars(select(FaithCase))).all())
    assert [(row.eval_id, row.strategy, row.reason) for row in persisted] == [
        ("A01", "hybrid_rerank", "fixture false")
    ]


@pytest.mark.asyncio
async def test_infrastructure_failure_aborts_without_zero_filled_report(
    session, seeded_chunk, tmp_path, caplog
):
    runner = _runner(
        session,
        RecordingRuntime(seeded_chunk.id, fail_at=3),
        RecordingUnderstanding(),
        ScoreAwareJudge(),
    )

    with pytest.raises(EvaluationInfrastructureError, match="runtime search failed"):
        await evaluate_to_directory(
            runner,
            _cases(),
            dataset_path="evals/ch04/retrieval-v1.jsonl",
            dataset_sha256="b" * 64,
            models=_models(),
            output_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []
    assert "raw answerable" not in caplog.text
    assert "external failure" not in caplog.text


@pytest.mark.asyncio
async def test_query_understanding_failure_aborts_without_report(
    session, seeded_chunk, tmp_path
):
    runner = _runner(
        session,
        RecordingRuntime(seeded_chunk.id),
        FailingUnderstanding(),
        ScoreAwareJudge(),
    )

    with pytest.raises(
        EvaluationInfrastructureError, match="query understanding failed"
    ):
        await evaluate_to_directory(
            runner,
            _cases(),
            dataset_path="evals/ch04/retrieval-v1.jsonl",
            dataset_sha256="b" * 64,
            models=_models(),
            output_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_answerable_selector_resolving_to_nothing_aborts(session, seeded_chunk):
    case = EvaluationDatasetCase.model_validate(
        {
            "id": "A01",
            "bucket": "A_policy",
            "difficulty": "easy",
            "query": "raw answerable",
            "ground_truth": [
                {
                    "section_path_suffix": "missing",
                    "answer_contains": "missing",
                }
            ],
            "answerable": True,
            "expected_facts": ["missing"],
        }
    )
    runner = _runner(
        session,
        RecordingRuntime(seeded_chunk.id),
        RecordingUnderstanding(),
        ScoreAwareJudge(),
    )

    with pytest.raises(ValueError, match="A01.*resolved to no chunks"):
        await runner.evaluate(
            [case, _cases()[1]],
            dataset_path="dataset.jsonl",
            dataset_sha256="c" * 64,
            models=_models(),
        )


@pytest.mark.asyncio
async def test_faithfulness_judge_strictly_validates_json_and_receives_complete_evidence(
    seeded_chunk,
):
    invalid_model = FixedModel(
        '{"faithful": "yes", "reason": "coerced", "extra": true}'
    )
    judge = FaithfulnessJudge(invalid_model)
    evidence = (
        {
            "citation": 1,
            "chunk_id": seeded_chunk.id,
            "score": 0.9,
            "section_path": seeded_chunk.section_path,
            "content_type": seeded_chunk.content_type,
            "question": seeded_chunk.questions,
            "answer": seeded_chunk.answer,
        },
    )

    with pytest.raises(FaithfulnessJudgeError):
        await judge.judge("raw query", "generated answer", evidence)

    prompt = invalid_model.calls[0][-1].content
    assert "raw query" in prompt
    assert "generated answer" in prompt
    assert str(seeded_chunk.id) in prompt
    assert seeded_chunk.answer in prompt
