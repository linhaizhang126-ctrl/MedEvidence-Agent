from pathlib import Path
import sys

import pytest

from evidence import qwen
from verification import run_qwen_live


def test_local_config_precedence_and_directory(tmp_path, monkeypatch):
    assert qwen.ENV_FILE == Path(qwen.__file__).resolve().parents[1] / ".env"
    config = tmp_path / ".env"
    config.write_text("DASHSCOPE_API_KEY=file-placeholder", encoding="utf-8-sig")
    monkeypatch.setattr(qwen, "ENV_FILE", config)
    for name in ("DASHSCOPE_API_KEY", "EVIDENCE_PROVIDER", "EVIDENCE_MODEL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    assert qwen.configured_key() == "file-placeholder"
    monkeypatch.setenv("DASHSCOPE_API_KEY", "process-placeholder")
    assert qwen.configured_key() == "process-placeholder"
    monkeypatch.setenv("EVIDENCE_MODEL", "deepseek-flash")
    with pytest.raises(ValueError, match="EVIDENCE_MODEL") as error:
        qwen.configured_key()
    assert "placeholder" not in str(error.value)


def test_missing_key_before_confirmation_or_request(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qwen, "ENV_FILE", tmp_path / ".env")
    for name in ("EVIDENCE_PROVIDER", "EVIDENCE_MODEL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-private-placeholder")
    monkeypatch.setattr(sys, "argv", ["run_qwen_live"])
    assert run_qwen_live.main() == 1
    output = capsys.readouterr().out
    assert "setup-config.cmd" in output and "legacy-private-placeholder" not in output
