"""FastAPI 应用入口"""
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from app.api.routes import router
from app.api.admin_routes import router as admin_router
from app.config import settings
from app.prompts import get_system_message
from app.services.context_observability import (
    configure_context_file_logging,
    validate_startup_budget,
)
from app.services.token_budget import TokenEstimator
from app.observability.langfuse import flush_langfuse


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Configure durable context logs and validate one-turn capacity."""

    configure_context_file_logging(settings.context_log_path)
    estimator = TokenEstimator(
        ascii_chars_per_token=settings.tokenizer_ascii_chars_per_token,
        cjk_chars_per_token=settings.tokenizer_cjk_chars_per_token,
        json_chars_per_token=settings.tokenizer_json_chars_per_token,
    )
    validate_startup_budget(
        model_context_window=settings.model_context_window,
        max_output_tokens=settings.max_output_tokens,
        context_safety_margin=settings.context_safety_margin,
        system_tokens=estimator.estimate_text(get_system_message()),
        current_user_tokens=settings.max_user_input_tokens,
        evidence_tokens=0,
        summary_tokens=0,
        react_peak_tokens=settings.workflow_max_agent_tokens,
    )
    try:
        yield
    finally:
        flush_langfuse()

# 创建 FastAPI 应用
app = FastAPI(
    title="MewHelp AI Assistant",
    description="电商智能客服系统",
    version="0.1.0",
    debug=settings.debug,
    lifespan=lifespan,
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router)
app.include_router(admin_router)


@app.get("/admin", include_in_schema=False)
async def admin_console():
    return FileResponse(Path(__file__).parent / "static" / "admin.html", media_type="text/html")


@app.get("/")
async def root():
    """健康检查"""
    return {
        "status": "ok",
        "service": "MewHelp AI Assistant",
        "version": "0.1.0"
    }

# 静态文件托管
from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug
    )
