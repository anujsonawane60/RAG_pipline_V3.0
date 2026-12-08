"""Regression tests for the security fixes.

Each test corresponds to a specific vulnerability in the original code, so a
future refactor cannot silently reintroduce one.
"""

import os

import pytest

from app.utils.paths import (
    UnsafePathError,
    safe_join,
    sanitize_filename,
    source_key,
    validate_chatbot_name,
    validate_username,
)


class TestFilenameSanitization:
    """The original passed UploadFile.filename straight into os.path.join."""

    @pytest.mark.parametrize(
        "malicious",
        [
            "../../../etc/passwd",
            "..\\..\\..\\Windows\\System32\\config.sam",
            "....//....//secret.pdf",
            "/absolute/path/file.pdf",
            "C:\\Windows\\evil.pdf",
            "subdir/nested/file.pdf",
            "..%2f..%2fetc%2fpasswd",
        ],
    )
    def test_traversal_attempts_are_flattened(self, malicious):
        result = sanitize_filename(malicious)
        assert "/" not in result
        assert "\\" not in result
        assert ".." not in result
        assert not os.path.isabs(result)

    def test_traversal_cannot_escape_base_dir(self, tmp_path):
        base = tmp_path / "data" / "bot"
        base.mkdir(parents=True)
        safe_name = sanitize_filename("../../../evil.pdf")
        resolved = safe_join(str(base), safe_name)
        assert resolved.startswith(os.path.realpath(str(base)))

    def test_safe_join_rejects_escape_directly(self, tmp_path):
        base = tmp_path / "data"
        base.mkdir()
        with pytest.raises(UnsafePathError):
            safe_join(str(base), "..", "..", "etc", "passwd")

    def test_null_bytes_and_control_chars_removed(self):
        assert "\x00" not in sanitize_filename("evil\x00.pdf")
        assert "\n" not in sanitize_filename("evil\n\r.pdf")

    def test_extension_is_preserved(self):
        assert sanitize_filename("My Report (final).PDF").endswith(".pdf")
        assert sanitize_filename("notes.txt").endswith(".txt")

    def test_unicode_separators_do_not_smuggle_paths(self):
        # NFKC normalization turns the fullwidth solidus into "/", which must
        # then be stripped as a path separator rather than kept in the name.
        result = sanitize_filename("a\uff0f..\uff0fb.pdf")
        assert "/" not in result

    def test_long_names_are_truncated_but_keep_extension(self):
        result = sanitize_filename("a" * 500 + ".pdf")
        assert len(result) <= 120
        assert result.endswith(".pdf")

    def test_windows_reserved_names_are_defused(self):
        assert sanitize_filename("CON.txt") != "CON.txt"
        assert sanitize_filename("nul.pdf").startswith("file_")

    @pytest.mark.parametrize("bad", ["", "   ", "...", "/", "\\", "???"])
    def test_unusable_names_raise(self, bad):
        with pytest.raises(UnsafePathError):
            sanitize_filename(bad)


class TestUsernameValidation:
    """username -> chatbot_id -> os.makedirs was a traversal path."""

    @pytest.mark.parametrize(
        "malicious",
        ["../../etc", "a/b", "a\\b", "..", ".", "ab", "a" * 33, "", "user name", "-lead"],
    )
    def test_dangerous_usernames_rejected(self, malicious):
        with pytest.raises(UnsafePathError):
            validate_username(malicious)

    @pytest.mark.parametrize("good", ["alice", "bob_smith", "user.name", "a1-b2", "abc"])
    def test_valid_usernames_accepted(self, good):
        assert validate_username(good) == good


class TestChatbotNameValidation:
    @pytest.mark.parametrize(
        "malicious", ["../evil", "a/b", "a_b", "a.b", "", "-lead", "a" * 49]
    )
    def test_dangerous_names_rejected(self, malicious):
        with pytest.raises(UnsafePathError):
            validate_chatbot_name(malicious)

    @pytest.mark.parametrize("good", ["support", "sales-bot", "bot123", "a"])
    def test_valid_names_accepted(self, good):
        assert validate_chatbot_name(good) == good


class TestSourceKey:
    def test_deterministic(self):
        assert source_key("report.pdf") == source_key("report.pdf")

    def test_distinct_per_filename(self):
        assert source_key("a.pdf") != source_key("b.pdf")

    def test_id_charset_is_safe(self):
        key = source_key("../weird name!.pdf")
        assert key.isalnum()


class TestChatHistoryIsolation:
    """The original keyed history by chatbot alone, leaking it between users."""

    def _manager(self, tmp_path):
        from app.services.chatbot_manager import ChatbotManager

        return ChatbotManager(
            file_path=str(tmp_path / "chatbots.json"), base_dir=str(tmp_path)
        )

    def test_history_keys_differ_per_user(self, tmp_path):
        manager = self._manager(tmp_path)
        assert manager.history_key("alice") != manager.history_key("bob")

    def test_anonymous_sessions_are_separate(self, tmp_path):
        manager = self._manager(tmp_path)
        a = manager.history_key(None, "abcdefghijkl")
        b = manager.history_key(None, "mnopqrstuvwx")
        assert a != b

    def test_users_cannot_read_each_others_history(self, tmp_path):
        manager = self._manager(tmp_path)
        manager.create_chatbot("shared", user_id=None, is_public=True)

        manager.save_chat_history("shared", "alice secret", "answer A", username="alice")
        manager.save_chat_history("shared", "bob secret", "answer B", username="bob")

        alice = manager.get_chat_history("shared", username="alice")
        bob = manager.get_chat_history("shared", username="bob")

        assert len(alice) == 1 and alice[0]["query"] == "alice secret"
        assert len(bob) == 1 and bob[0]["query"] == "bob secret"
        assert "bob secret" not in str(alice)
        assert "alice secret" not in str(bob)

    def test_anonymous_without_session_is_not_persisted(self, tmp_path):
        """No stable identity means no shared bucket to leak into."""
        manager = self._manager(tmp_path)
        manager.create_chatbot("public", user_id=None, is_public=True)

        saved = manager.save_chat_history("public", "q", "a", username=None)
        assert saved is False
        assert manager.get_chat_history("public", username=None) == []

    def test_malformed_session_id_is_not_trusted(self, tmp_path):
        manager = self._manager(tmp_path)
        # A session ID that fails the format check falls back to the
        # non-persisted ephemeral bucket rather than becoming a path.
        key = manager.history_key(None, "../../etc/passwd")
        assert key == "anon-ephemeral"


class TestAuthHardening:
    def test_host_password_not_verifiable_via_hash(self):
        from app.auth import verify_password
        from app.services.user_manager import UserManager

        host = UserManager._host_user()
        # The placeholder is not a valid hash, so nothing can verify against it.
        assert verify_password("anything", host.hashed_password) is False
        assert verify_password("", host.hashed_password) is False

    def test_unknown_user_authentication_fails(self, tmp_path):
        from app.services.user_manager import UserManager

        manager = UserManager(file_path=str(tmp_path / "users.json"))
        assert manager.authenticate_user("nobody", "password") is False

    def test_admin_requires_exact_password(self, tmp_path):
        from app.config import Config
        from app.services.user_manager import UserManager

        manager = UserManager(file_path=str(tmp_path / "users.json"))
        assert manager.authenticate_user(Config.HOST_USERNAME, "wrong") is False
        user = manager.authenticate_user(Config.HOST_USERNAME, Config.HOST_PASSWORD)
        assert user is not False and user.is_host is True

    def test_registration_rejects_admin_username(self, tmp_path):
        from app.config import Config
        from app.models.schemas import UserCreate
        from app.services.user_manager import UserManager

        manager = UserManager(file_path=str(tmp_path / "users.json"))
        ok, message = manager.create_user(
            UserCreate(
                username=Config.HOST_USERNAME,
                email="a@b.com",
                password="a-long-enough-password",
            )
        )
        assert ok is False
        assert "not allowed" in message.lower()

    @pytest.mark.parametrize("unsafe", ["us/er", "us\\er", "user name", "../etc"])
    def test_registration_rejects_unsafe_username(self, tmp_path, unsafe):
        """The charset check is enforced in the manager, not only in the schema.

        Pydantic's ``min_length`` catches short names before this point; these
        inputs are long enough to pass it and must still be rejected, because
        the username becomes a filesystem path component.
        """
        from app.models.schemas import UserCreate
        from app.services.user_manager import UserManager

        manager = UserManager(file_path=str(tmp_path / "users.json"))
        ok, _ = manager.create_user(
            UserCreate(
                username=unsafe, email="a@b.com", password="a-long-enough-password"
            )
        )
        assert ok is False

    def test_schema_rejects_short_username_before_manager(self):
        """Defense in depth: the schema is the first line, not the only one."""
        import pydantic

        from app.models.schemas import UserCreate

        with pytest.raises(pydantic.ValidationError):
            UserCreate(username="ab", email="a@b.com", password="long-enough-pass")

    def test_token_privilege_is_not_taken_from_token_body(self, tmp_path):
        """A forged is_host claim must not grant admin.

        ``_load_user`` re-reads the flag from storage; the token only asserts
        identity.
        """
        from app.auth import _load_user, set_user_manager
        from app.models.schemas import TokenData, UserCreate
        from app.services.user_manager import UserManager

        manager = UserManager(file_path=str(tmp_path / "users.json"))
        manager.create_user(
            UserCreate(
                username="attacker", email="a@b.com", password="a-long-enough-password"
            )
        )
        set_user_manager(manager)

        user = _load_user(TokenData(username="attacker", is_host=True))
        assert user is not None
        assert user.is_host is False
