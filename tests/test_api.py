"""End-to-end API tests against the real FastAPI app.

External services are stubbed at the ServiceManager and provider boundary, so
authorization, validation, and response shape are exercised for real while
nothing hits the network.
"""

import pytest
from fastapi.testclient import TestClient

from app.config import Config


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A TestClient with isolated storage and stubbed external services."""
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path))

    import app.routes.chatbot_routes as chatbot_routes
    import main
    from app.auth import set_user_manager
    from app.services.chatbot_manager import ChatbotManager
    from app.services.semantic_cache import semantic_cache
    from app.services.user_manager import UserManager

    manager = ChatbotManager(
        file_path=str(tmp_path / "chatbots.json"), base_dir=str(tmp_path)
    )
    users = UserManager(file_path=str(tmp_path / "users.json"))

    chatbot_routes.set_chatbot_manager(manager)
    set_user_manager(users)
    semantic_cache.clear()

    # Rate limiters are process-global; reset so test order cannot cause 429s.
    chatbot_routes._ask_limiter.reset()
    chatbot_routes._upload_limiter.reset()
    from app.routes import auth_routes

    auth_routes._login_limiter.reset()
    auth_routes._register_limiter.reset()

    class FakeServiceManager:
        def __init__(self):
            self.upserted = []
            self.deleted = []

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
                {
                    "id": v["id"],
                    "score": 0.9,
                    "metadata": v["metadata"],
                }
                for v in self.upserted[:top_k]
            ]

        async def rerank(self, query, documents, top_n):
            return [(i, 0.9 - i * 0.05) for i in range(min(top_n, len(documents)))]

        async def delete_ids(self, ids, location):
            self.deleted.extend(ids)
            return len(ids)

        async def delete_namespace(self, location):
            return None

    fake = FakeServiceManager()
    monkeypatch.setattr(chatbot_routes, "get_service_manager", lambda *a, **k: fake)

    import app.services.ingest as ingest_module

    monkeypatch.setattr(
        ingest_module, "SUPPORTED_EXTENSIONS", (".pdf", ".docx", ".txt", ".md")
    )

    # Stub generation so no provider call is made.
    from app.services import llm

    async def fake_complete(messages, provider=None, model=None, temperature=None, max_tokens=None):
        return llm.LLMResult(
            text="The refund window is 30 days [1].",
            model="stub-model",
            provider=provider or "cohere",
            input_tokens=100,
            output_tokens=20,
        )

    monkeypatch.setattr(llm, "complete", fake_complete)
    monkeypatch.setattr(llm, "available_providers", lambda: ["cohere", "openai"])
    import app.services.retrieval as retrieval_module

    monkeypatch.setattr(retrieval_module.llm, "complete", fake_complete)

    with TestClient(main.app) as test_client:
        test_client._fake_services = fake
        test_client._manager = manager
        yield test_client


def register_and_login(client, username="alice", password="a-long-enough-password"):
    client.post(
        "/register",
        json={"username": username, "email": f"{username}@example.com", "password": password},
    )
    response = client.post(
        "/token", data={"username": username, "password": password}
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def admin_login(client):
    response = client.post(
        "/token",
        data={"username": Config.HOST_USERNAME, "password": Config.HOST_PASSWORD},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


class TestAuthEndpoints:
    def test_register_and_login(self, client):
        headers = register_and_login(client)
        response = client.get("/users/me", headers=headers)
        assert response.status_code == 200
        assert response.json()["username"] == "alice"
        assert response.json()["is_host"] is False

    def test_register_rejects_short_password(self, client):
        response = client.post(
            "/register",
            json={"username": "bob", "email": "b@example.com", "password": "short"},
        )
        assert response.status_code == 422

    def test_register_rejects_duplicate(self, client):
        register_and_login(client, "carol")
        response = client.post(
            "/register",
            json={
                "username": "carol",
                "email": "c@example.com",
                "password": "a-long-enough-password",
            },
        )
        assert response.status_code == 400

    def test_register_rejects_bad_email(self, client):
        response = client.post(
            "/register",
            json={"username": "dave", "email": "not-an-email", "password": "a-long-password"},
        )
        assert response.status_code == 422

    def test_login_with_wrong_password_fails(self, client):
        register_and_login(client, "erin")
        response = client.post(
            "/token", data={"username": "erin", "password": "wrong-password"}
        )
        assert response.status_code == 401

    def test_error_message_does_not_reveal_account_existence(self, client):
        register_and_login(client, "frank")
        known = client.post("/token", data={"username": "frank", "password": "wrong"})
        unknown = client.post("/token", data={"username": "ghost", "password": "wrong"})
        assert known.json()["detail"] == unknown.json()["detail"]

    def test_protected_route_requires_token(self, client):
        assert client.get("/chatbots").status_code == 401

    def test_invalid_token_rejected(self, client):
        response = client.get(
            "/chatbots", headers={"Authorization": "Bearer not.a.real.token"}
        )
        assert response.status_code == 401

    def test_session_endpoint_issues_distinct_ids(self, client):
        a = client.get("/session").json()["session_id"]
        b = client.get("/session").json()["session_id"]
        assert a != b and len(a) >= 16

    def test_admin_can_list_users(self, client):
        register_and_login(client, "grace")
        response = client.get("/users", headers=admin_login(client))
        assert response.status_code == 200
        assert any(u["username"] == "grace" for u in response.json()["users"])

    def test_non_admin_cannot_list_users(self, client):
        headers = register_and_login(client, "heidi")
        assert client.get("/users", headers=headers).status_code == 403


class TestChatbotCrud:
    def test_create_and_list(self, client):
        headers = register_and_login(client)
        response = client.post(
            "/chatbot/create", json={"name": "support"}, headers=headers
        )
        assert response.status_code == 200, response.text
        chatbot_id = response.json()["chatbot_id"]
        assert chatbot_id == "alice-support"

        listed = client.get("/chatbots", headers=headers).json()["chatbots"]
        assert any(c["id"] == chatbot_id for c in listed)

    def test_create_rejects_invalid_name(self, client):
        headers = register_and_login(client)
        response = client.post(
            "/chatbot/create", json={"name": "../etc/passwd"}, headers=headers
        )
        assert response.status_code == 400

    def test_create_rejects_empty_name(self, client):
        headers = register_and_login(client)
        response = client.post("/chatbot/create", json={"name": ""}, headers=headers)
        assert response.status_code == 422

    def test_duplicate_name_rejected(self, client):
        headers = register_and_login(client)
        client.post("/chatbot/create", json={"name": "dup"}, headers=headers)
        response = client.post("/chatbot/create", json={"name": "dup"}, headers=headers)
        assert response.status_code == 400

    def test_users_cannot_see_each_others_chatbots(self, client):
        alice = register_and_login(client, "alice")
        client.post("/chatbot/create", json={"name": "private"}, headers=alice)

        bob = register_and_login(client, "bob")
        bob_list = client.get("/chatbots", headers=bob).json()["chatbots"]
        assert bob_list == []

    def test_users_cannot_delete_each_others_chatbots(self, client):
        alice = register_and_login(client, "alice")
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "mine"}, headers=alice
        ).json()["chatbot_id"]

        bob = register_and_login(client, "bob")
        response = client.delete(f"/chatbot/{chatbot_id}", headers=bob)
        assert response.status_code == 403

    def test_admin_sees_all_chatbots(self, client):
        alice = register_and_login(client, "alice")
        client.post("/chatbot/create", json={"name": "abot"}, headers=alice)

        admin_list = client.get("/chatbots", headers=admin_login(client)).json()[
            "chatbots"
        ]
        assert any(c["id"] == "alice-abot" for c in admin_list)

    def test_delete_removes_chatbot(self, client):
        headers = register_and_login(client)
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "temp"}, headers=headers
        ).json()["chatbot_id"]

        assert client.delete(f"/chatbot/{chatbot_id}", headers=headers).status_code == 200
        assert client.get("/chatbots", headers=headers).json()["chatbots"] == []

    def test_missing_chatbot_returns_404(self, client):
        headers = register_and_login(client)
        assert client.delete("/chatbot/does-not-exist", headers=headers).status_code == 404

    def test_only_admin_can_change_visibility(self, client):
        headers = register_and_login(client)
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "vis"}, headers=headers
        ).json()["chatbot_id"]

        denied = client.post(
            f"/chatbot/{chatbot_id}/update-visibility",
            json={"is_public": True},
            headers=headers,
        )
        assert denied.status_code == 403

        allowed = client.post(
            f"/chatbot/{chatbot_id}/update-visibility",
            json={"is_public": True},
            headers=admin_login(client),
        )
        assert allowed.status_code == 200
        assert allowed.json()["is_public"] is True


class TestUploadAndAsk:
    def _setup_bot(self, client, headers, name="docs"):
        return client.post(
            "/chatbot/create", json={"name": name}, headers=headers
        ).json()["chatbot_id"]

    def _upload(self, client, headers, chatbot_id, filename, content):
        return client.post(
            f"/chatbot/{chatbot_id}/upload",
            files={"file": (filename, content, "text/plain")},
            headers=headers,
        )

    def test_upload_and_index(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)

        response = self._upload(
            client,
            headers,
            chatbot_id,
            "policy.txt",
            b"REFUND POLICY\n\nThe refund window is 30 days for annual plans.\n",
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["chunks"] >= 1
        assert body["filename"] == "policy.txt"

    def test_upload_rejects_bad_extension(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        response = self._upload(client, headers, chatbot_id, "evil.exe", b"MZ")
        assert response.status_code == 400

    def test_upload_rejects_empty_file(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        response = self._upload(client, headers, chatbot_id, "empty.txt", b"")
        assert response.status_code == 400

    def test_upload_enforces_size_limit(self, client, monkeypatch):
        monkeypatch.setattr(Config, "MAX_UPLOAD_SIZE_BYTES", 100)
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        response = self._upload(client, headers, chatbot_id, "big.txt", b"x" * 500)
        assert response.status_code == 413

    def test_upload_sanitizes_traversal_filename(self, client, tmp_path):
        """The file must land inside the chatbot's documents dir, nowhere else."""
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)

        response = self._upload(
            client,
            headers,
            chatbot_id,
            "../../../escaped.txt",
            b"Some indexable content here for the test.",
        )
        assert response.status_code == 200
        assert "/" not in response.json()["filename"]
        assert not (tmp_path.parent / "escaped.txt").exists()

    def test_reupload_deletes_stale_vectors(self, client):
        """A shorter second version must not leave the old tail behind."""
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        fake = client._fake_services

        long_content = b"\n\n".join(
            f"Paragraph number {i} with enough words to form a chunk.".encode()
            for i in range(60)
        )
        first = self._upload(client, headers, chatbot_id, "doc.txt", long_content)
        assert first.status_code == 200
        first_chunks = first.json()["chunks"]

        second = self._upload(
            client, headers, chatbot_id, "doc.txt", b"Just one short paragraph now."
        )
        assert second.status_code == 200
        assert second.json()["replaced_existing"] is True
        assert second.json()["chunks"] < first_chunks
        assert fake.deleted, "stale vector IDs should have been deleted"

    def test_ask_returns_answer_with_citations(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        self._upload(
            client,
            headers,
            chatbot_id,
            "policy.txt",
            b"REFUND POLICY\n\nThe refund window is 30 days for annual plans.\n",
        )

        response = client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "What is the refund window?", "model": "cohere"},
            headers=headers,
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert "30 days" in body["response"]
        assert body["citations"] and body["citations"][0]["number"] == 1
        assert body["diagnostics"]["sources_used"] >= 1

    def test_ask_rejects_empty_query(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        response = client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "   ", "model": "cohere"},
            headers=headers,
        )
        assert response.status_code == 422

    def test_ask_rejects_overlong_query(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        response = client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "x" * (Config.MAX_QUERY_LENGTH + 10), "model": "cohere"},
            headers=headers,
        )
        assert response.status_code == 422

    def test_ask_rejects_unconfigured_provider(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        response = client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "anything", "model": "nonexistent-provider"},
            headers=headers,
        )
        assert response.status_code == 400

    def test_ask_abstains_on_empty_corpus(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers, "empty")
        response = client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "What is the refund window?", "model": "cohere"},
            headers=headers,
        )
        assert response.status_code == 200
        assert "cannot find" in response.json()["response"].lower()
        assert response.json()["diagnostics"]["abstained"] is True

    def test_private_chatbot_requires_auth(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers, "private")
        response = client.post(
            f"/chatbot/{chatbot_id}/ask", json={"query": "hello", "model": "cohere"}
        )
        assert response.status_code == 401

    def test_other_user_cannot_ask_private_chatbot(self, client):
        alice = register_and_login(client, "alice")
        chatbot_id = self._setup_bot(client, alice, "secret")

        bob = register_and_login(client, "bob")
        response = client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "hello", "model": "cohere"},
            headers=bob,
        )
        assert response.status_code == 403

    def test_public_chatbot_allows_anonymous(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers, "publicbot")
        self._upload(
            client, headers, chatbot_id, "faq.txt", b"The refund window is 30 days.\n"
        )
        client.post(
            f"/chatbot/{chatbot_id}/update-visibility",
            json={"is_public": True},
            headers=admin_login(client),
        )

        response = client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "refund window?", "model": "cohere"},
        )
        assert response.status_code == 200

    def test_file_delete_removes_vectors(self, client):
        headers = register_and_login(client)
        chatbot_id = self._setup_bot(client, headers)
        self._upload(
            client, headers, chatbot_id, "doc.txt", b"Content worth indexing here.\n"
        )

        response = client.delete(
            f"/chatbot/{chatbot_id}/file/doc.txt", headers=headers
        )
        assert response.status_code == 200
        assert response.json()["vectors_deleted"] >= 1

        info = client.get(f"/chatbot/{chatbot_id}", headers=headers).json()
        assert "doc.txt" not in info["files"]


class TestHistoryIsolationOverApi:
    def test_history_is_per_user(self, client):
        """The original returned one shared history per chatbot."""
        alice = register_and_login(client, "alice")
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "shared"}, headers=alice
        ).json()["chatbot_id"]
        client.post(
            f"/chatbot/{chatbot_id}/upload",
            files={"file": ("f.txt", b"The refund window is 30 days.\n", "text/plain")},
            headers=alice,
        )
        client.post(
            f"/chatbot/{chatbot_id}/update-visibility",
            json={"is_public": True},
            headers=admin_login(client),
        )

        client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "alice private question", "model": "cohere"},
            headers=alice,
        )

        bob = register_and_login(client, "bob")
        bob_history = client.get(
            f"/chatbot/{chatbot_id}/history", headers=bob
        ).json()["history"]

        assert "alice private question" not in str(bob_history)

    def test_anonymous_sessions_are_isolated(self, client):
        alice = register_and_login(client, "alice")
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "pub"}, headers=alice
        ).json()["chatbot_id"]
        client.post(
            f"/chatbot/{chatbot_id}/upload",
            files={"file": ("f.txt", b"The refund window is 30 days.\n", "text/plain")},
            headers=alice,
        )
        client.post(
            f"/chatbot/{chatbot_id}/update-visibility",
            json={"is_public": True},
            headers=admin_login(client),
        )

        session_a = client.get("/session").json()["session_id"]
        session_b = client.get("/session").json()["session_id"]

        client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={
                "query": "visitor A secret question",
                "model": "cohere",
                "session_id": session_a,
            },
        )

        history_b = client.get(
            f"/chatbot/{chatbot_id}/history?session_id={session_b}"
        ).json()["history"]
        assert history_b == []

        history_a = client.get(
            f"/chatbot/{chatbot_id}/history?session_id={session_a}"
        ).json()["history"]
        assert len(history_a) == 1

    def test_history_can_be_cleared(self, client):
        alice = register_and_login(client, "alice")
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "clr"}, headers=alice
        ).json()["chatbot_id"]
        client.post(
            f"/chatbot/{chatbot_id}/upload",
            files={"file": ("f.txt", b"The refund window is 30 days.\n", "text/plain")},
            headers=alice,
        )
        client.post(
            f"/chatbot/{chatbot_id}/ask",
            json={"query": "a question", "model": "cohere"},
            headers=alice,
        )

        assert client.delete(
            f"/chatbot/{chatbot_id}/history", headers=alice
        ).status_code == 200
        assert client.get(
            f"/chatbot/{chatbot_id}/history", headers=alice
        ).json()["history"] == []


class TestRateLimitingOverApi:
    def test_ask_is_rate_limited(self, client, monkeypatch):
        import app.routes.chatbot_routes as chatbot_routes

        monkeypatch.setattr(chatbot_routes._ask_limiter, "limit", 2)
        chatbot_routes._ask_limiter.reset()

        headers = register_and_login(client)
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "rl"}, headers=headers
        ).json()["chatbot_id"]

        statuses = [
            client.post(
                f"/chatbot/{chatbot_id}/ask",
                json={"query": f"question {i}", "model": "cohere"},
                headers=headers,
            ).status_code
            for i in range(4)
        ]
        assert 429 in statuses


class TestMiscEndpoints:
    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code in (200, 503)
        assert "vector_store" in response.json()

    def test_providers_lists_configured_only(self, client):
        response = client.get("/providers")
        assert response.status_code == 200
        assert "cohere" in response.json()["providers"]

    def test_public_chatbots_needs_no_auth(self, client):
        assert client.get("/public-chatbots").status_code == 200

    def test_diagnostics_requires_ownership(self, client):
        alice = register_and_login(client, "alice")
        chatbot_id = client.post(
            "/chatbot/create", json={"name": "diag"}, headers=alice
        ).json()["chatbot_id"]

        assert client.get(
            f"/chatbot/{chatbot_id}/diagnostics", headers=alice
        ).status_code == 200

        bob = register_and_login(client, "bob")
        assert client.get(
            f"/chatbot/{chatbot_id}/diagnostics", headers=bob
        ).status_code == 403

    @pytest.mark.parametrize(
        "route",
        ["/", "/login", "/chat", "/admin"],
    )
    def test_page_routes_served(self, client, route):
        """Every page has a clean URL.

        /login exists so the pages do not have to link at
        /static/auth.html, which leaked the asset layout into the address bar.
        """
        response = client.get(route)
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    @pytest.mark.parametrize(
        "asset",
        [
            "/static/css/app.css",
            "/static/js/api.js",
            "/static/js/page-landing.js",
            "/static/js/page-auth.js",
            "/static/js/page-chat.js",
            "/static/js/page-admin.js",
        ],
    )
    def test_front_end_assets_served(self, client, asset):
        """The pages reference these by path; a rename must fail loudly."""
        assert client.get(asset).status_code == 200

    def test_pages_load_no_third_party_assets(self, client):
        """The UI must stay self-contained.

        An offline or air-gapped deployment should still render, and a CDN is
        a third-party request on every page load.
        """
        for route in ("/", "/login", "/chat", "/admin"):
            body = client.get(route).text.lower()
            for marker in ("cdn.", "jsdelivr", "unpkg", "fonts.googleapis"):
                assert marker not in body, f"{route} references {marker}"
