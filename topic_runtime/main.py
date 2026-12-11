"""Standalone FastAPI entrypoint for the CPU classifier."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from topic_runtime.schemas import TopicClassificationRequest, TopicClassificationResponse


_DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / ".models/ch10/topic-v1-bound"


def create_app(predictor_factory=None) -> FastAPI:
    predict_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from topic_runtime.predictor import ArtifactError

        factory = predictor_factory
        if factory is None:
            from topic_runtime.predictor import TopicPredictor
            factory = TopicPredictor
        model_dir = Path(os.environ.get("TOPIC_MODEL_DIR") or _DEFAULT_ARTIFACT)
        try:
            app.state.predictor = await run_in_threadpool(factory, model_dir)
            app.state.error_code = None
        except ArtifactError as exc:
            app.state.predictor = None
            app.state.error_code = exc.code
        except Exception:
            app.state.predictor = None
            app.state.error_code = "MODEL_LOAD_FAILED"
        yield
        app.state.predictor = None

    app = FastAPI(lifespan=lifespan)

    def unavailable():
        return JSONResponse(status_code=503, content={
            "ready": False, "error_code": app.state.error_code or "MODEL_NOT_READY"})

    @app.get("/health")
    async def health():
        predictor = app.state.predictor
        if predictor is None:
            return unavailable()
        return {"ready": True, "model_id": predictor.model_id,
                "taxonomy_version": predictor.taxonomy_version,
                "taxonomy_sha256": predictor.taxonomy_sha256,
                "weights_sha256": predictor.weights_sha256,
                "artifact_status": predictor.artifact_status,
                "production_ready": predictor.production_ready}

    @app.post("/v1/topics/classify", response_model=TopicClassificationResponse)
    async def classify(request: TopicClassificationRequest):
        predictor = app.state.predictor
        if predictor is None:
            return unavailable()
        def run_batch():
            with predict_lock:
                return predictor.predict(request.items)

        try:
            predictions = await run_in_threadpool(run_batch)
        except Exception:
            return JSONResponse(status_code=503, content={
                "ready": False, "error_code": "INFERENCE_FAILED"})
        try:
            if [item["question_id"] for item in predictions] != [
                    item.question_id for item in request.items]:
                raise ValueError("Prediction IDs differ from request IDs")
            result = TopicClassificationResponse(
                model_id=predictor.model_id,
                taxonomy_version=predictor.taxonomy_version,
                items=predictions)
        except (KeyError, TypeError, ValueError):
            return JSONResponse(status_code=503, content={
                "ready": False, "error_code": "MODEL_OUTPUT_INVALID"})
        return result

    return app


app = create_app()
