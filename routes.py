from __future__ import annotations

from functools import partial

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict

from fuckclassroom.web.responses import task_started_response
from fuckclassroom.plugins.processing.desktop import PipelineRoute, register_pipeline_rpc
from fuckclassroom.plugins.processing.extraction import ExtractionError
from fuckclassroom.plugins.processing.services import task_payload
from .engine import LocalTranscriptionService
from .errors import LocalTranscriptionError
from .services import start_model_task, transcription_status


class _ModelOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: str | None = None


class _StatusParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _model_name(model):
    try:
        return LocalTranscriptionService._validate_managed_model(model)
    except LocalTranscriptionError as exc:
        raise ExtractionError("不支持管理该语音模型") from exc


def _start_download(context, model=None):
    model_name = _model_name(context.config.asr_model if model is None else model)
    return task_payload(context, start_model_task(context, model_name))


def register_rpc(context):
    register_pipeline_rpc(
        context, "transcription.status", _StatusParams, partial(transcription_status, context),
    )
    register_pipeline_rpc(
        context, "transcription.download_model", _ModelOptions, partial(_start_download, context),
    )


def build_router(context) -> APIRouter:
    router = APIRouter()
    @router.post("/settings/transcription/models/{model_name}/download")
    def download_model(request: Request, model_name: str) -> Response:
        return task_started_response(request, start_model_task(context, model_name), "/settings#transcription")

    @router.post("/settings/transcription/models/{model_name}/delete")
    def delete_model(request: Request, model_name: str) -> Response:
        task = start_model_task(context, model_name, delete=True)
        return task_started_response(request, task, "/settings#transcription")

    desktop = APIRouter(prefix="/api/v1/plugins/transcription", route_class=PipelineRoute)

    @desktop.get("/status")
    def status():
        return transcription_status(context)

    @desktop.post("/models/download")
    def download(options: _ModelOptions | None = None):
        return _start_download(context, options.model if options else None)

    @desktop.delete("/models/{model_name:path}")
    def delete(model_name: str):
        name = _model_name(model_name)
        try:
            result = context.services.get("transcription_service").delete_model(name)
        except LocalTranscriptionError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not result["deleted"]:
            raise HTTPException(404, "本地语音模型不存在")
        return {"ok": True, **result}

    router.include_router(desktop)
    return router


__all__ = ["build_router"]
