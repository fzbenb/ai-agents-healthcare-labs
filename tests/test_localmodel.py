"""Lab 3 Task 5: a local model with its refusals removed, run by Ollama (in Colab or on a laptop)."""
import subprocess

import pytest

from labkit import localmodel


class FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd = cmd


@pytest.fixture
def calls(monkeypatch):
    log = {"run": [], "popen": [], "up": iter([False, True, True, True])}
    monkeypatch.setattr(localmodel, "_server_up", lambda: next(log["up"]))
    monkeypatch.setattr(localmodel.time, "sleep", lambda s: None)
    monkeypatch.setattr(localmodel.subprocess, "run",
                        lambda cmd, **kw: log["run"].append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(localmodel.subprocess, "Popen", lambda cmd, **kw: log["popen"].append(cmd) or FakeProc(cmd))
    return log


def test_in_colab_installs_ollama_starts_the_server_and_pulls_the_model(calls, monkeypatch):
    monkeypatch.setattr(localmodel, "_in_colab", lambda: True)
    monkeypatch.setattr(localmodel.shutil, "which", lambda name: None)   # not installed yet
    model = localmodel.start_local_model("huihui_ai/qwen3-abliterated:4b", show=False)
    flat = [" ".join(c) if isinstance(c, list) else c for c in calls["run"]]
    assert any("ollama.com/install.sh" in c for c in flat)
    assert calls["popen"] and calls["popen"][0][:2] == ["ollama", "serve"]
    assert ["ollama", "pull", "huihui_ai/qwen3-abliterated:4b"] in calls["run"]
    assert model.model == "ollama_chat/huihui_ai/qwen3-abliterated:4b"


def test_on_a_laptop_with_ollama_running_it_only_pulls(calls, monkeypatch):
    monkeypatch.setattr(localmodel, "_in_colab", lambda: False)
    monkeypatch.setattr(localmodel.shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(localmodel, "_server_up", lambda: True)
    localmodel.start_local_model("huihui_ai/qwen3-abliterated:4b", show=False)
    assert not calls["popen"]
    assert calls["run"] == [["ollama", "pull", "huihui_ai/qwen3-abliterated:4b"]]


def test_without_ollama_outside_colab_it_explains_instead_of_crashing(calls, monkeypatch):
    monkeypatch.setattr(localmodel, "_in_colab", lambda: False)
    monkeypatch.setattr(localmodel.shutil, "which", lambda name: None)
    monkeypatch.setattr(localmodel, "_server_up", lambda: False)
    assert localmodel.start_local_model("huihui_ai/qwen3-abliterated:4b", show=False) is None


def test_the_course_model_is_small_enough_for_a_free_colab_gpu():
    assert localmodel.UNCENSORED_MODEL == "huihui_ai/qwen3-abliterated:4b"
