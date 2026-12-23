from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import LocalTranscriptionError
from .environment import build_settings_context
from fuckclassroom.core.plugins import PluginContext
from fuckclassroom.plugins.process_runtime import ProcessPluginError, ProcessPluginHost
from fuckclassroom.plugins.rpc import PLUGIN_RPC_API_VERSION


@dataclass(frozen=True)
class RemoteTranscriptionResult:
    path: Path
    text: str
    cached: bool
    duration_seconds: float | None = None
    export_path: Path | None = None


class TranscriptionProcessProxy:
    def __init__(self, host: ProcessPluginHost) -> None:
        self.host = host

    def model_statuses(self) -> list[dict[str, object]]:
        try:
            payload = self.host.call_sync(
                "transcription.model_statuses",
                {},
                timeout=60,
            )
        except ProcessPluginError as exc:
            raise LocalTranscriptionError(str(exc)) from exc
        if not isinstance(payload, list):
            raise LocalTranscriptionError("语音模型状态返回格式错误")
        return [dict(item) for item in payload if isinstance(item, dict)]

    def download_model(self, model_name: str, progress=None) -> dict[str, object]:
        try:
            payload = self.host.call_sync(
                "transcription.download_model",
                {"model": model_name},
                progress=progress,
                timeout=8 * 60 * 60,
            )
        except ProcessPluginError as exc:
            raise LocalTranscriptionError(str(exc)) from exc
        if not isinstance(payload, dict):
            raise LocalTranscriptionError("语音模型下载返回格式错误")
        return dict(payload)

    def delete_model(self, model_name: str, progress=None) -> dict[str, object]:
        try:
            payload = self.host.call_sync(
                "transcription.delete_model",
                {"model": model_name},
                progress=progress,
                timeout=120,
            )
        except ProcessPluginError as exc:
            raise LocalTranscriptionError(str(exc)) from exc
        if not isinstance(payload, dict):
            raise LocalTranscriptionError("语音模型删除返回格式错误")
        return dict(payload)

    def prefetch_audio(self, url, path, duration, check, report, *, max_concurrent: int = 1):
        from .lesson_audio import download, download_turn

        with download_turn(check, max_concurrent=max_concurrent):
            download(url, path, duration, check, report)

    def transcribe_url(
        self,
        video_url: str,
        output_path: Path,
        progress=None,
        *,
        force: bool = False,
        duration_hint_seconds: float | None = None,
    ) -> RemoteTranscriptionResult:
        try:
            payload = self.host.call_sync(
                "transcription.transcribe_url",
                {
                    "video_url": video_url,
                    "output_path": str(output_path),
                    "force": bool(force),
                    "duration_hint_seconds": duration_hint_seconds,
                },
                progress=progress,
                timeout=8 * 60 * 60,
            )
        except ProcessPluginError as exc:
            raise LocalTranscriptionError(str(exc)) from exc

        if not isinstance(payload, dict):
            raise LocalTranscriptionError("语音转写子进程返回格式错误")
        export_path = str(payload.get("export_path") or "")
        duration = payload.get("duration_seconds")
        return RemoteTranscriptionResult(
            path=Path(str(payload.get("path") or output_path)),
            text=str(payload.get("text") or ""),
            cached=bool(payload.get("cached")),
            duration_seconds=float(duration) if duration is not None else None,
            export_path=Path(export_path) if export_path else None,
        )


def setup_services(context: PluginContext) -> None:
    host = ProcessPluginHost(
        plugin_id="transcription",
        root=Path(__file__).resolve().parent,
        entry="worker.py",
        data_dir=Path(context.config.data_dir),
        rpc_registry=context.services.get("plugin_rpc"),
        rpc_api_version=PLUGIN_RPC_API_VERSION,
        rpc_permissions=(),
    )
    context.services.add("transcription_process_host", host)
    context.services.add("transcription_service", TranscriptionProcessProxy(host))
    from .routes import register_rpc

    register_rpc(context)


_DOWNLOAD_TITLE = "下载语音模型 · "
_DELETE_TITLE = "删除语音模型 · "


def start_model_task(context, model, *, delete=False):
    services = context.services
    transcription = services.get("transcription_service")
    operation = transcription.delete_model if delete else transcription.download_model

    def worker(progress):
        operation(model, progress=progress)
        return "/settings#transcription"

    return services.get("task_manager").start((_DELETE_TITLE if delete else _DOWNLOAD_TITLE) + model, worker)


def transcription_status(context):
    config = context.config
    services = context.services
    settings = build_settings_context(services, None)
    runtime = settings["asr_runtime"]
    models = settings["asr_model_statuses"]
    active_tasks = [
        task for task in services.get("task_manager").list_for_overview()
        if task.status in {"queued", "running"} and task.title.startswith(_DOWNLOAD_TITLE)
    ]
    return {
        "model": config.asr_model, "device": config.asr_device, "compute_type": config.asr_compute_type,
        "cpu_available": bool(runtime["ctranslate2_version"]),
        **runtime,
        "models": models,
        "installed_models": [model["model"] for model in models if model["installed"]],
        "model_status_error": settings["asr_model_status_error"],
        "active_download_tasks": [
            {"id": task.id, "model": task.title.removeprefix(_DOWNLOAD_TITLE),
             "status": task.status, "progress": task.progress}
            for task in active_tasks
        ],
    }


async def startup(context: PluginContext) -> None:
    await context.services.get("transcription_process_host").start()


async def shutdown(context: PluginContext) -> None:
    await context.services.get("transcription_process_host").stop()


__all__ = [
    "RemoteTranscriptionResult",
    "TranscriptionProcessProxy",
    "setup_services",
    "shutdown",
    "startup",
]
