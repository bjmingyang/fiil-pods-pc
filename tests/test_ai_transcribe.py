"""多模型录音转写引擎（ai_transcribe.py）离线单元测试。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_transcribe as ait


def test_config_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ai_config.json"
        cfg = ait.AiConfig(
            provider=ait.PROVIDER_GEMINI,
            gemini_api_key="test-key",
            gemini_model="gemini-2.5-pro",
            proxy_url="http://127.0.0.1:7890",
        )
        ait.save_config(p, cfg)
        loaded = ait.load_config(p)
        assert loaded.provider == ait.PROVIDER_GEMINI
        assert loaded.gemini_api_key == "test-key"
        assert loaded.current_model() == "gemini-2.5-pro"
        assert loaded.proxy_url == "http://127.0.0.1:7890"


def test_parse_responses():
    gem = {"candidates": [{"content": {"parts": [{"text": "摘要内容"}]}}]}
    assert ait.parse_gemini_response(gem) == "摘要内容"

    oai1 = {"choices": [{"message": {"content": "OpenAI 摘要"}}]}
    assert ait.parse_openai_chat_response(oai1) == "OpenAI 摘要"

    oai2 = {"choices": [{"message": {"content": [{"type": "text", "text": "分段A"}, {"type": "text", "text": "分段B"}]}}]}
    assert ait.parse_openai_chat_response(oai2) == "分段A\n分段B"


def test_providers_mocked():
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "sample.wav"
        wav.write_bytes(b"RIFF" + b"\x00" * 100)

        # 1. Gemini inline
        gem_resp = json.dumps({"candidates": [{"content": {"parts": [{"text": "## 摘要\n测试通过"}]}}]}).encode()
        with mock.patch.object(ait, "_http_request", return_value=(200, {}, gem_resp)) as m:
            cfg = ait.AiConfig(provider=ait.PROVIDER_GEMINI, gemini_api_key="gk")
            out = ait.transcribe_and_summarize(wav, cfg)
            assert "测试通过" in out
            url = m.call_args[0][0]
            assert "gemini-2.5-flash:generateContent" in url

        # 2. OpenAI multimodal audio
        oai_resp = json.dumps({"choices": [{"message": {"content": "## 多模态摘要"}}]}).encode()
        with mock.patch.object(ait, "_http_request", return_value=(200, {}, oai_resp)) as m:
            cfg = ait.AiConfig(provider=ait.PROVIDER_OPENAI_AUDIO, openai_api_key="ok", openai_model="qwen-omni-turbo")
            out = ait.transcribe_and_summarize(wav, cfg)
            assert "多模态摘要" in out
            body = json.loads(m.call_args[1]["data"].decode())
            assert body["model"] == "qwen-omni-turbo"
            assert body["messages"][0]["content"][1]["type"] == "input_audio"

        # 3. OpenAI Whisper + LLM 2-step
        asr_resp = json.dumps({"text": "大家好今天开会讨论 F048 进度"}).encode()
        llm_resp = json.dumps({"choices": [{"message": {"content": "## 会议摘要\n讨论 F048 进度"}}]}).encode()
        with mock.patch.object(ait, "_http_request", side_effect=[(200, {}, asr_resp), (200, {}, llm_resp)]) as m:
            cfg = ait.AiConfig(
                provider=ait.PROVIDER_OPENAI_WHISPER,
                whisper_api_key="wk",
                whisper_asr_model="whisper-large-v3-turbo",
                whisper_llm_model="deepseek-chat",
            )
            out = ait.transcribe_and_summarize(wav, cfg)
            assert "会议摘要" in out
            assert "原始 ASR 逐字稿" in out
            assert m.call_count == 2


if __name__ == "__main__":
    test_config_roundtrip()
    test_parse_responses()
    test_providers_mocked()
    print("ALL AI TRANSCRIBE TESTS PASSED!")
