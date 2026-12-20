"""Backend tests that run without a GPU or model weights (mock backend)."""
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.settings import load_settings
from app.backend.text import detect_language, norm_ar

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results.json"


@pytest.fixture()
def client():
    with TestClient(create_app(load_settings(mock=True))) as c:
        yield c


def test_language_detection():
    assert detect_language("من كان زوج صوبكمساف؟") == "ar"
    assert detect_language("Who was the husband of Sobekemsaf?") == "en"
    assert detect_language("12345 ?!") == "en"


def test_arabic_normalisation():
    assert norm_ar("أحمد إبراهيم آمن") == "احمد ابراهيم امن"
    assert norm_ar("مُحَمَّد") == "محمد"


def test_health_and_static(client):
    assert client.get("/api/health").json()["mock"] is True
    assert client.get("/").status_code == 200
    assert client.get("/static/css/style.css").status_code == 200


def _events(client, **payload):
    with client.stream("POST", "/api/ask", json=payload) as r:
        return [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]


def test_compare_streams_both_branches(client):
    ev = _events(client, question="متى ولدت كريمة كمال؟", mode="compare", max_new_tokens=20)
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "start" and kinds[-1] == "end" and "retrieval" in kinds
    assert {e["which"] for e in ev if e["type"] == "done"} == {"closedbook", "rag"}


def test_closedbook_skips_retrieval(client):
    ev = _events(client, question="Who was Muhammad Ali Pasha?", mode="closedbook", max_new_tokens=16)
    assert "retrieval" not in [e["type"] for e in ev]


def test_validation(client):
    assert client.post("/api/ask", json={"question": "x", "mode": "rag"}).status_code == 422
    assert client.post("/api/ask", json={"question": "ok question", "mode": "bogus"}).status_code == 422


def test_results_json_is_internally_consistent():
    R = json.loads(RESULTS.read_text(encoding="utf-8"))
    pre = R["pretraining"]
    assert abs(math.exp(pre["eval_loss"]) - pre["eval_ppl"]) < 0.1
    ft = R["finetune"]["base_vs_finetuned"]
    assert abs(math.exp(ft["ft_loss"]) - ft["ft_ppl"]) < 0.05
    assert abs(math.exp(ft["base_loss"]) - ft["base_ppl"]) < 0.05
    rag = R["rag_experiment"]
    assert rag["overall"]["rag"] < rag["overall"]["closedbook"]
    assert sum(t["rows"] for t in rag["bits_per_byte_by_type"]) == rag["rows"]
    losses = [r["best_eval"] for r in R["finetune"]["rank_ablation"]["rows"]]
    assert losses == sorted(losses, reverse=True)


def test_repeat_guard_helper():
    pytest.importorskip("torch")
    from app.backend.inference import _banned_ngram_tokens
    assert _banned_ngram_tokens([1, 2, 3, 1, 2], 3) == [3]
    assert _banned_ngram_tokens([1, 2, 3, 4], 3) == []
