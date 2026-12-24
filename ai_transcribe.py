"""多模型录音转写与会议摘要引擎（零第三方依赖，基于标准库 urllib）。

支持的推理模式：
1. ``gemini`` — Google Gemini 原生音频多模态（支持 <=18MB 内联 Base64 与 >18MB Files API 分片上传）
2. ``openai_audio`` — OpenAI 兼容单步多模态音频直传（``chat/completions`` + ``input_audio``，适配 gpt-4o-audio / qwen-omni / OpenRouter / NewAPI 等）
3. ``openai_whisper`` — OpenAI 兼容两步模式（Step 1 ``audio/transcriptions`` 转写 + Step 2 ``chat/completions`` 摘要，适配 OpenAI Whisper / Groq / 硅基流动 / DeepSeek / 通义千问 / 本地 faster-whisper + vLLM/Ollama）
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

# ----------------------------------------------------------------------------
# 常量与默认模板
# ----------------------------------------------------------------------------

PROVIDER_GEMINI = "gemini"
PROVIDER_OPENAI_AUDIO = "openai_audio"
PROVIDER_OPENAI_WHISPER = "openai_whisper"

PROVIDER_LABELS: dict[str, str] = {
    PROVIDER_GEMINI: "Google Gemini（原生音频）",
    PROVIDER_OPENAI_AUDIO: "OpenAI 兼容（多模态音频直传）",
    PROVIDER_OPENAI_WHISPER: "OpenAI 兼容（Whisper 转写 + LLM 摘要）",
}

DEFAULT_MODELS: dict[str, list[str]] = {
    PROVIDER_GEMINI: [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.0-flash",
    ],
    PROVIDER_OPENAI_AUDIO: [
        "gpt-4o-audio-preview",
        "gpt-4o-mini-audio-preview",
        "qwen-omni-turbo",
        "google/gemini-2.5-flash",
    ],
    PROVIDER_OPENAI_WHISPER: [
        "gpt-4o-mini",
        "deepseek-chat",
        "qwen-plus",
        "llama-3.3-70b-versatile",
    ],
}

DEFAULT_ASR_MODELS: list[str] = [
    "whisper-1",
    "gpt-4o-mini-transcribe",
    "whisper-large-v3-turbo",
    "FunAudioLLM/SenseVoiceSmall",
]

DEFAULT_PROMPT = (
    "请仔细聆听这段录音，并按以下 Markdown 结构输出中文结果：\n"
    "1. **核心摘要**：3~5 条要点概括本次录音的核心内容。\n"
    "2. **待办与结论**：如有明确行动项、时间节点或结论请列出；没有则写「无」。\n"
    "3. **带时间戳逐字稿**：按说话人（如 说话人A / 说话人B）与大致时间戳（[MM:SS]）整理完整对话内容。"
)

DEFAULT_SUMMARY_PROMPT = (
    "以下是一段录音的原始转写文本，请整理为清晰的 Markdown 会议纪要：\n"
    "1. **核心摘要**（3~5 条要点）\n"
    "2. **待办与结论**\n"
    "3. **整理后的可读文稿**（修正明显口语/同音错别字，保留原意）。\n\n"
    "原始转写文本：\n"
)

#: Gemini 内联音频大小上限（字节）：小于等于 18MB 走 inline_data，大于则走 Files API 上传
GEMINI_INLINE_LIMIT_BYTES = 18 * 1024 * 1024


@dataclass
class AiConfig:
    """本地持久化的 AI 转写配置（保存在 ai_config.json，已加入 .gitignore）。"""

    provider: str = PROVIDER_GEMINI
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    gemini_model: str = "gemini-2.5-flash"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-audio-preview"

    whisper_api_key: str = ""
    whisper_base_url: str = "https://api.openai.com/v1"
    whisper_asr_model: str = "whisper-1"
    whisper_llm_model: str = "gpt-4o-mini"
    whisper_llm_base_url: str = ""  # 留空则复用 whisper_base_url
    whisper_llm_api_key: str = ""   # 留空则复用 whisper_api_key

    proxy_url: str = ""             # 可选 HTTP/HTTPS 代理，如 http://127.0.0.1:7890
    custom_prompt: str = DEFAULT_PROMPT

    def current_model(self) -> str:
        if self.provider == PROVIDER_GEMINI:
            return self.gemini_model
        if self.provider == PROVIDER_OPENAI_AUDIO:
            return self.openai_model
        return self.whisper_llm_model

    def set_current_model(self, model: str) -> None:
        m = model.strip()
        if not m:
            return
        if self.provider == PROVIDER_GEMINI:
            self.gemini_model = m
        elif self.provider == PROVIDER_OPENAI_AUDIO:
            self.openai_model = m
        else:
            self.whisper_llm_model = m


def load_config(path: Path) -> AiConfig:
    if not path.exists():
        return AiConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AiConfig()
        valid = {k: v for k, v in raw.items() if k in AiConfig.__dataclass_fields__}
        return AiConfig(**valid)
    except Exception:  # noqa: BLE001
        return AiConfig()


def save_config(path: Path, cfg: AiConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------
# HTTP 辅助
# ----------------------------------------------------------------------------

def _build_opener(proxy_url: str) -> urllib.request.OpenerDirector:
    p = (proxy_url or "").strip()
    if p:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": p, "https": p}))
    return urllib.request.build_opener()


def _http_request(
    url: str,
    *,
    method: str = "POST",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    proxy_url: str = "",
    timeout: float = 180.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    opener = _build_opener(proxy_url)
    try:
        with opener.open(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), hdrs, resp.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} 请求失败：{body[:500]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"网络连接失败（如在国内调用 Gemini 请配置 HTTP 代理）：{e.reason}") from e


def _guess_mime_and_fmt(audio_path: Path) -> tuple[str, str]:
    ext = audio_path.suffix.lower().lstrip(".")
    mapping = {
        "wav": ("audio/wav", "wav"),
        "ogg": ("audio/ogg", "ogg"),
        "opus": ("audio/ogg", "ogg"),
        "mp3": ("audio/mpeg", "mp3"),
        "m4a": ("audio/mp4", "m4a"),
        "flac": ("audio/flac", "flac"),
    }
    return mapping.get(ext, ("audio/wav", "wav"))


def _build_multipart(fields: dict[str, str], file_field: str, filename: str, mime: str, file_bytes: bytes) -> tuple[bytes, str]:
    boundary = f"----FiilPodsBoundary{uuid.uuid4().hex}"
    body = bytearray()
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        body.extend(f"{v}\r\n".encode("utf-8"))
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
    )
    body.extend(file_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


# ----------------------------------------------------------------------------
# Provider 1: Google Gemini（原生音频 + Files API 大文件上传）
# ----------------------------------------------------------------------------

def _transcribe_gemini(
    audio_path: Path,
    cfg: AiConfig,
    on_progress: Callable[[str], None],
) -> str:
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("未配置 Gemini API Key（可在「API 配置」中填写或设置环境变量 GEMINI_API_KEY）")
    base = (cfg.gemini_base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    model = (cfg.gemini_model or "gemini-2.5-flash").strip()
    prompt = (cfg.custom_prompt or DEFAULT_PROMPT).strip()
    mime, _fmt = _guess_mime_and_fmt(audio_path)
    raw_bytes = audio_path.read_bytes()

    if len(raw_bytes) <= GEMINI_INLINE_LIMIT_BYTES:
        on_progress(f"正在调用 Gemini ({model}) 解析音频（内联 {len(raw_bytes) / 1024:.1f} KB）…")
        audio_part: dict[str, Any] = {
            "inline_data": {
                "mime_type": mime,
                "data": base64.b64encode(raw_bytes).decode("ascii"),
            }
        }
    else:
        on_progress(f"音频较大（{len(raw_bytes) / (1024 * 1024):.1f} MB），正在通过 Gemini Files API 上传…")
        init_url = f"{base}/upload/v1beta/files?key={urllib.parse.quote(api_key)}"
        meta = json.dumps({"file": {"display_name": audio_path.name}}).encode("utf-8")
        _st, hdrs, _body = _http_request(
            init_url,
            headers={
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(raw_bytes)),
                "X-Goog-Upload-Header-Content-Type": mime,
                "Content-Type": "application/json",
            },
            data=meta,
            proxy_url=cfg.proxy_url,
        )
        upload_url = hdrs.get("x-goog-upload-url")
        if not upload_url:
            raise RuntimeError("Gemini Files API 未返回上传地址 x-goog-upload-url")
        _st2, _h2, up_body = _http_request(
            upload_url,
            headers={
                "Content-Length": str(len(raw_bytes)),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            data=raw_bytes,
            proxy_url=cfg.proxy_url,
            timeout=300.0,
        )
        up_json = json.loads(up_body.decode("utf-8"))
        file_obj = up_json.get("file", {})
        file_uri = file_obj.get("uri")
        file_name = file_obj.get("name")
        if not file_uri:
            raise RuntimeError(f"Gemini Files API 返回异常：{up_json}")
        # 等待文件状态变为 ACTIVE
        if file_name and file_obj.get("state") == "PROCESSING":
            on_progress("等待 Gemini 处理上传的音频文件…")
            for _ in range(30):
                time.sleep(2.0)
                _s3, _h3, st_body = _http_request(
                    f"{base}/v1beta/{file_name}?key={urllib.parse.quote(api_key)}",
                    method="GET",
                    proxy_url=cfg.proxy_url,
                )
                state = json.loads(st_body.decode("utf-8")).get("state")
                if state == "ACTIVE":
                    break
                if state == "FAILED":
                    raise RuntimeError("Gemini Files API 文件处理失败")
        audio_part = {"file_data": {"mime_type": mime, "file_uri": file_uri}}
        on_progress(f"上传完成，正在调用 Gemini ({model}) 生成逐字稿与摘要…")

    gen_url = f"{base}/v1beta/models/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
    req_body = json.dumps(
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}, audio_part],
                }
            ]
        }
    ).encode("utf-8")
    _st, _h, resp_bytes = _http_request(
        gen_url,
        headers={"Content-Type": "application/json"},
        data=req_body,
        proxy_url=cfg.proxy_url,
        timeout=240.0,
    )
    return parse_gemini_response(json.loads(resp_bytes.decode("utf-8")))


def parse_gemini_response(data: dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini 未返回候选内容：{json.dumps(data, ensure_ascii=False)[:400]}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
    out = "\n".join(texts).strip()
    if not out:
        raise RuntimeError(f"Gemini 返回内容为空：{json.dumps(data, ensure_ascii=False)[:400]}")
    return out


# ----------------------------------------------------------------------------
# Provider 2: OpenAI 兼容 — 单步多模态音频直传（input_audio）
# ----------------------------------------------------------------------------

def _transcribe_openai_audio(
    audio_path: Path,
    cfg: AiConfig,
    on_progress: Callable[[str], None],
) -> str:
    api_key = (cfg.openai_api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("未配置 OpenAI 兼容 API Key（可在「API 配置」中填写或设置 OPENAI_API_KEY）")
    base = (cfg.openai_base_url or "https://api.openai.com/v1").rstrip("/")
    model = (cfg.openai_model or "gpt-4o-audio-preview").strip()
    prompt = (cfg.custom_prompt or DEFAULT_PROMPT).strip()
    _mime, fmt = _guess_mime_and_fmt(audio_path)
    raw_bytes = audio_path.read_bytes()

    on_progress(f"正在调用 {model}（OpenAI 多模态直传，{len(raw_bytes) / 1024:.1f} KB）…")
    req_body = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(raw_bytes).decode("ascii"),
                                "format": fmt,
                            },
                        },
                    ],
                }
            ],
        }
    ).encode("utf-8")
    _st, _h, resp_bytes = _http_request(
        f"{base}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        data=req_body,
        proxy_url=cfg.proxy_url,
        timeout=240.0,
    )
    return parse_openai_chat_response(json.loads(resp_bytes.decode("utf-8")))


# ----------------------------------------------------------------------------
# Provider 3: OpenAI 兼容 — Whisper ASR + LLM 摘要两步模式
# ----------------------------------------------------------------------------

def _transcribe_openai_whisper(
    audio_path: Path,
    cfg: AiConfig,
    on_progress: Callable[[str], None],
) -> str:
    asr_key = (cfg.whisper_api_key or cfg.openai_api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not asr_key:
        raise ValueError("未配置 Whisper / OpenAI 兼容 API Key")
    asr_base = (cfg.whisper_base_url or "https://api.openai.com/v1").rstrip("/")
    asr_model = (cfg.whisper_asr_model or "whisper-1").strip()
    mime, _fmt = _guess_mime_and_fmt(audio_path)
    raw_bytes = audio_path.read_bytes()

    on_progress(f"步骤 1/2：正在调用 {asr_model} 进行语音转写…")
    mp_body, mp_ct = _build_multipart(
        {"model": asr_model, "response_format": "json"},
        "file",
        audio_path.name,
        mime,
        raw_bytes,
    )
    _st, _h, asr_bytes = _http_request(
        f"{asr_base}/audio/transcriptions",
        headers={
            "Authorization": f"Bearer {asr_key}",
            "Content-Type": mp_ct,
        },
        data=mp_body,
        proxy_url=cfg.proxy_url,
        timeout=240.0,
    )
    asr_raw = asr_bytes.decode("utf-8", errors="replace").strip()
    try:
        transcript = str(json.loads(asr_raw).get("text") or "").strip()
    except json.JSONDecodeError:
        transcript = asr_raw
    if not transcript:
        raise RuntimeError(f"ASR 转写结果为空：{asr_raw[:300]}")

    llm_model = (cfg.whisper_llm_model or "").strip()
    if not llm_model:
        return f"## 原始逐字稿 ({asr_model})\n\n{transcript}"

    llm_base = (cfg.whisper_llm_base_url or asr_base).rstrip("/")
    llm_key = (cfg.whisper_llm_api_key or asr_key).strip()
    on_progress(f"步骤 2/2：转写完成（{len(transcript)} 字），正在调用 {llm_model} 生成摘要…")
    chat_body = json.dumps(
        {
            "model": llm_model,
            "messages": [
                {
                    "role": "user",
                    "content": DEFAULT_SUMMARY_PROMPT + transcript,
                }
            ],
        }
    ).encode("utf-8")
    _st2, _h2, chat_bytes = _http_request(
        f"{llm_base}/chat/completions",
        headers={
            "Authorization": f"Bearer {llm_key}",
            "Content-Type": "application/json",
        },
        data=chat_body,
        proxy_url=cfg.proxy_url,
        timeout=180.0,
    )
    summary = parse_openai_chat_response(json.loads(chat_bytes.decode("utf-8")))
    return f"{summary}\n\n---\n\n### 原始 ASR 逐字稿 ({asr_model})\n\n{transcript}"


def parse_openai_chat_response(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"模型未返回 choices：{json.dumps(data, ensure_ascii=False)[:400]}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "\n".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
    out = str(content or "").strip()
    if not out:
        raise RuntimeError(f"模型返回空文本：{json.dumps(data, ensure_ascii=False)[:400]}")
    return out


# ----------------------------------------------------------------------------
# 统一入口
# ----------------------------------------------------------------------------

def transcribe_and_summarize(
    audio_path: Path,
    cfg: AiConfig,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    """根据 cfg.provider 自动路由到 Gemini / OpenAI 多模态 / Whisper+LLM。"""
    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在：{audio_path}")
    cb = on_progress or (lambda _msg: None)
    if cfg.provider == PROVIDER_GEMINI:
        return _transcribe_gemini(audio_path, cfg, cb)
    if cfg.provider == PROVIDER_OPENAI_AUDIO:
        return _transcribe_openai_audio(audio_path, cfg, cb)
    if cfg.provider == PROVIDER_OPENAI_WHISPER:
        return _transcribe_openai_whisper(audio_path, cfg, cb)
    raise ValueError(f"不支持的 AI 提供商：{cfg.provider}")
