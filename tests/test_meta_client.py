from lavaflow import meta_client


class FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    res = meta_client.analyze({"x": 1})
    assert not res.available
    assert res.text == ""
    assert "MODEL_API_KEY" in res.reason


def test_request_shape_and_text_extraction(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "test-key")
    monkeypatch.delenv("META_MODEL", raising=False)
    monkeypatch.delenv("META_API_BASE_URL", raising=False)
    body = {
        "model": "muse-spark-1.3",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "### Terrain influences\nSteep."}]},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    session = FakeSession(FakeResponse(200, body))
    res = meta_client.analyze({"primary_path": {"steps": 3}}, session=session)
    assert res.available
    assert res.text.startswith("### Terrain influences")
    assert not res.probability_language_flagged
    url, kwargs = session.calls[0]
    assert url == "https://api.meta.ai/v1/responses"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["json"]["model"] == "muse-spark-1.3"
    assert '"steps": 3' in kwargs["json"]["input"]


def test_http_error_is_reported_not_substituted(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "bad")
    session = FakeSession(FakeResponse(401, {"error": {"message": "invalid_api_key"}}))
    res = meta_client.analyze({}, session=session)
    assert not res.available
    assert res.text == ""
    assert "401" in res.reason and "invalid_api_key" in res.reason


def test_probability_language_is_flagged(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "k")
    body = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "a 40% chance of impact"}]}]}
    res = meta_client.analyze({}, session=FakeSession(FakeResponse(200, body)))
    assert res.available and res.probability_language_flagged
