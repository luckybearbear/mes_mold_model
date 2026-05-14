"""API单元测试"""

import pytest
from fastapi.testclient import TestClient

from mes_mold.api.server import MESApiServer
from mes_mold.config.settings import AppConfig


@pytest.fixture
def client(monkeypatch, tmp_path):
    config = AppConfig()
    config.paths.model_save = str(tmp_path / "model.pth")
    config.paths.tokenizer_save = str(tmp_path / "tokenizer.pkl")
    server = MESApiServer(config)
    return TestClient(server.app)


class TestAPI:
    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "device" in data

    def test_generate_no_model(self, client):
        response = client.post("/generate", json={"prompt": "测试", "max_new_tokens": 10})
        assert response.status_code == 503

    def test_map_terms(self, client):
        response = client.post("/map-terms", json={"text": "粗铣加工完成"})
        assert response.status_code == 200
        data = response.json()
        assert "original" in data
        assert "standardized" in data
