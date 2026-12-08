"""Tests for the SSE streaming endpoint and the provider streaming layer."""

import pytest
from fastapi.testclient import TestClient

from app.config import Config
from app.services import llm


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path))

    import app.routes.chatbot_routes as chatbot_routes
    import main
    from app.auth import set_user_manager
    from app.services.chatbot_manager import ChatbotManager
    from app.services.user_manager import UserManager

    manager = ChatbotManager(
        file_path=str(tmp_path / "chatbots.json"), base_dir=str(tmp_path)
    )
    chatbot_routes.set_chatbot_manager(manager)
    set_user_manager(UserManager(file_path=str(tmp_path / "users.json")))
    chatbot_routes._ask_limiter.reset()
    chatbot_routes._upload_limiter.reset()

    from app.routes import auth_routes

    auth_routes._login_limiter.reset()
    auth_routes._register_limiter.reset()

    class FakeServiceManager:
        def __init__(self):
            self.upserted = []

        async def ensure_index(self, name=None):
            return Config.PINECONE_INDEX

        def index_exists(self, name):
            return True

        async def embed_documents(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

        async def embed_queries(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

        async def embed_query(self, text):
            return [0.1, 0.2, 0.3]

        async def upsert(self, vectors, location, batch_size=100):
            self.upserted.extend(vectors)
            return len(vectors)

        async def query(self, vector, location, top_k, metadata_filter=None):
            return [
                {"id": v["id"], "score": 0.9, "metadata": v["metadata"]}
                for v in self.upserted[:top_k]
            ]

        async def rerank(self, query, documents, top_n):
            return [(i, 0.9 - i * 0.05) for i in range(min(top_n, len(documents)))]

        async def delete_ids(self, ids, location):
            return len(ids)

        async def delete_namespace(self, location):
            return None

    fake = FakeServiceManager()
    monkeypatch.setattr(chatbot_routes, "get_service_manager", lambda *a, **k: fake)
    monkeypatch.setattr(llm, "available_providers", lambda: ["cohere"])

    # Stream a fixed sequence of tokens, including a citation marker.
    class StubProvider(llm.BaseProvider):
        name = "cohere"

        async def complete(self, messages, model=None, temperature=0.2, max_tokens=900):
            return llm.LLMResult(
                text="Streamed answer [1].", model="stub", provider="cohere"
            )

        async def stream(self, messages, model=None, temperature=0.2, max_tokens=900):
            for piece in ["Streamed ", "answer ", "[1]."]:
                yield piece

    monkeypatch.setattr(llm, "get_provider", lambda name: StubProvider())
    import app.services.retrieval as retrieval_module

    monkeypatch.setattr(retrieval_module.llm, "get_provider", lambda name: StubProvider())

    with TestClient(main.app) as test_client:
        yield test_client


def _auth(client, username="alice"):
    password = "a-long-enough-password"
    client.post(
        "/register",
        json={"username": username, "email": f"{username}@x.com", "password": password},
    )
    token = client.post(
        "/token", data={"username": username, "password": password}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _parse_sse(body: str) -> list[tuple[str, str]]:
    """Return (event, data) pairs from an SSE response body."""
    events = []
    event_name = None
    for line in body.splitlines():
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip()
        elif line.startswith("data:") and event_name:
            events.append((event_name, line[len("data:") :].strip()))
    return events


class TestStreamingEndpoint:
    def _bot_with_doc(self, client, headers):
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "stream"}, headers=headers
        ).json()["chatbot_id"]
        client.post(
            f"/chatbot/{chatbot_id}/upload",
            files={
                "file": (
                    "doc.txt",
                    b"REFUND POLICY\n\nThe refund window is 30 days.\n",
                    "text/plain",
                )
            },
            headers=headers,
        )
        return chatbot_id

    def test_stream_emits_sources_tokens_and_done(self, client):
        headers = _auth(client)
        chatbot_id = self._bot_with_doc(client, headers)

        response = client.post(
            f"/chatbot/{chatbot_id}/ask/stream",
            json={"query": "What is the refund window?", "model": "cohere"},
            headers=headers,
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        events = _parse_sse(response.text)
        names = [name for name, _ in events]

        # Sources must arrive before any token so the UI can render them
        # alongside the streaming answer.
        assert names[0] == "sources"
        assert "token" in names
        assert names[-1] == "done"

    def test_tokens_reassemble_into_the_answer(self, client):
        headers = _auth(client)
        chatbot_id = self._bot_with_doc(client, headers)

        response = client.post(
            f"/chatbot/{chatbot_id}/ask/stream",
            json={"query": "refund window?", "model": "cohere"},
            headers=headers,
        )
        import json

        text = "".join(
            json.loads(data)["text"]
            for name, data in _parse_sse(response.text)
            if name == "token"
        )
        assert text == "Streamed answer [1]."

    def test_done_event_carries_citations(self, client):
        headers = _auth(client)
        chatbot_id = self._bot_with_doc(client, headers)

        response = client.post(
            f"/chatbot/{chatbot_id}/ask/stream",
            json={"query": "refund window?", "model": "cohere"},
            headers=headers,
        )
        import json

        done = [
            json.loads(data) for name, data in _parse_sse(response.text) if name == "done"
        ]
        assert done and done[0]["citations"]
        assert done[0]["citations"][0]["number"] == 1
        assert "trace_id" in done[0]

    def test_history_is_saved_after_streaming(self, client):
        headers = _auth(client)
        chatbot_id = self._bot_with_doc(client, headers)

        client.post(
            f"/chatbot/{chatbot_id}/ask/stream",
            json={"query": "refund window?", "model": "cohere"},
            headers=headers,
        )
        history = client.get(
            f"/chatbot/{chatbot_id}/history", headers=headers
        ).json()["history"]
        assert len(history) == 1
        assert "Streamed answer" in history[0]["answer"]

    def test_stream_abstains_on_empty_corpus(self, client):
        headers = _auth(client)
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "empty"}, headers=headers
        ).json()["chatbot_id"]

        response = client.post(
            f"/chatbot/{chatbot_id}/ask/stream",
            json={"query": "anything", "model": "cohere"},
            headers=headers,
        )
        assert response.status_code == 200
        assert "cannot find the answer" in response.text.lower()

    def test_stream_requires_auth_for_private_bot(self, client):
        headers = _auth(client)
        chatbot_id = self._bot_with_doc(client, headers)

        response = client.post(
            f"/chatbot/{chatbot_id}/ask/stream",
            json={"query": "refund window?", "model": "cohere"},
        )
        assert response.status_code == 401

    def test_stream_sets_no_buffering_header(self, client):
        """Without this, nginx buffers the whole stream into one response."""
        headers = _auth(client)
        chatbot_id = self._bot_with_doc(client, headers)

        response = client.post(
            f"/chatbot/{chatbot_id}/ask/stream",
            json={"query": "refund window?", "model": "cohere"},
            headers=headers,
        )
        assert response.headers.get("x-accel-buffering") == "no"
        assert response.headers.get("cache-control") == "no-cache"


class TestProviderErrorSanitization:
    """Provider SDK exceptions embed the upstream response body, which carries
    request IDs and partial key echoes. None of that may reach the client."""

    def _raise(self, status=None, message="Incorrect API key provided: sk-abc123"):
        class ProviderException(Exception):
            def __init__(self):
                super().__init__(message)
                if status is not None:
                    self.status_code = status

        return ProviderException()

    def test_401_becomes_a_credentials_message(self):
        error = llm._provider_error("Cohere", "stream", self._raise(401))
        text = str(error)
        assert "sk-abc123" not in text
        assert "api key" in text.lower()

    def test_429_becomes_a_rate_limit_message(self):
        error = llm._provider_error("OpenAI", "completion", self._raise(429))
        assert "rate limit" in str(error).lower()

    def test_5xx_becomes_an_availability_message(self):
        error = llm._provider_error("OpenAI", "completion", self._raise(503))
        assert "unavailable" in str(error).lower()

    def test_unknown_error_does_not_echo_the_body(self):
        secret = "Bearer sk-live-TOPSECRET and request_id=abc"
        error = llm._provider_error("Cohere", "completion", self._raise(None, secret))
        assert "TOPSECRET" not in str(error)
        assert "request_id" not in str(error)

    def test_timeout_is_identified(self):
        import httpx

        error = llm._provider_error(
            "OpenAI", "completion", httpx.ReadTimeout("timed out")
        )
        assert "timed out" in str(error).lower()


class TestProviderStreamFallback:
    def test_base_provider_falls_back_to_single_completion(self):
        """A provider without real streaming still yields its whole answer."""

        class NoStream(llm.BaseProvider):
            name = "nostream"

            async def complete(self, messages, model=None, temperature=0.2, max_tokens=900):
                return llm.LLMResult(
                    text="whole answer", model="m", provider="nostream"
                )

        import asyncio

        async def collect():
            return [piece async for piece in NoStream().stream([])]

        assert asyncio.run(collect()) == ["whole answer"]
