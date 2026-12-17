from lavaflow.llm import client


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


def _clear_overrides(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)


def test_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    res = client.analyze({"x": 1})
    assert not res.available
    assert res.text == ""
    assert "LLM_API_KEY" in res.reason


def test_request_shape_and_text_extraction(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    _clear_overrides(monkeypatch)
    body = {
        "model": client.DEFAULT_MODEL,
        "choices": [{"message": {"role": "assistant", "content": "### Terrain influences\nSteep."},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    session = FakeSession(FakeResponse(200, body))
    res = client.analyze({"primary_path": {"steps": 3}}, session=session)
    assert res.available
    assert res.text.startswith("### Terrain influences")
    assert not res.probability_language_flagged
    url, kwargs = session.calls[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    sent = kwargs["json"]
    assert sent["model"] == client.DEFAULT_MODEL
    assert sent["messages"][0]["role"] == "system"
    assert sent["messages"][1]["role"] == "user"
    assert '"steps": 3' in sent["messages"][1]["content"]


def test_env_overrides_provider(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1/")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    body = {"choices": [{"message": {"content": "ok"}}]}
    session = FakeSession(FakeResponse(200, body))
    client.analyze({}, session=session)
    url, kwargs = session.calls[0]
    assert url == "https://example.test/v1/chat/completions"
    assert kwargs["json"]["model"] == "some-model"


def test_http_error_is_reported_not_substituted(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "bad")
    _clear_overrides(monkeypatch)
    session = FakeSession(FakeResponse(401, {"error": {"message": "invalid_api_key"}}))
    res = client.analyze({}, session=session)
    assert not res.available
    assert res.text == ""
    assert "401" in res.reason and "invalid_api_key" in res.reason


def test_empty_output_is_unavailable(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k")
    _clear_overrides(monkeypatch)
    body = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
    res = client.analyze({}, session=FakeSession(FakeResponse(200, body)))
    assert not res.available and "length" in res.reason


def test_probability_language_is_flagged(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k")
    _clear_overrides(monkeypatch)
    body = {"choices": [{"message": {"content": "a 40% chance of impact"}}]}
    res = client.analyze({}, session=FakeSession(FakeResponse(200, body)))
    assert res.available and res.probability_language_flagged
