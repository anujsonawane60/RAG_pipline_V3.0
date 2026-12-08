"""User registration and authentication.

Changes from the original:

* Usernames are validated against a strict charset, because the username is
  interpolated into ``chatbot_id`` and from there into filesystem paths.
* Writes go through :class:`JsonStore` for atomicity.
* Authentication runs a dummy hash verification when a user does not exist, so
  response time no longer reveals whether a username is registered.
* The admin account no longer re-hashes a placeholder password on every lookup
  (bcrypt is intentionally slow; doing that per request was a real cost).
"""

import hmac
import os
from typing import Optional

from app.config import Config
from app.models.schemas import UserInDB
from app.utils.jsonstore import JsonStore
from app.utils.paths import UnsafePathError, validate_username

# A pre-computed bcrypt hash of a random value. Used as a constant-time decoy
# so a failed lookup costs the same as a real verification.
_DUMMY_HASH = (
    "$2b$12$N9qo8uLOickgx2ZMRZoMye" "IjZAgcfl7p92ldGxad68LJZdL17lhWy"
)


class UserManager:
    def __init__(self, file_path: Optional[str] = None):
        path = file_path or os.path.join(Config.DATA_DIR, "users.json")
        self._store = JsonStore(path, default={})
        self.file_path = self._store.path
        self._pwd_context = None

    @property
    def pwd_context(self):
        if self._pwd_context is None:
            from app.auth import pwd_context

            self._pwd_context = pwd_context
        return self._pwd_context

    @property
    def users(self) -> dict:
        return self._store.read()

    def load_users(self) -> dict:
        return self._store.read()

    def save_users(self, data: Optional[dict] = None) -> bool:
        try:
            self._store.write(self.users if data is None else data)
            return True
        except OSError:
            return False

    # --------------------------------------------------------------- read

    def get_user(self, username: str) -> Optional[UserInDB]:
        if not username:
            return None

        if self._is_host(username):
            return self._host_user()

        record = self.users.get(username)
        if not record:
            return None
        try:
            return UserInDB(**record)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _is_host(username: str) -> bool:
        # Constant-time compare so the admin username is not probeable by timing.
        return hmac.compare_digest(username or "", Config.HOST_USERNAME or "")

    @staticmethod
    def _host_user() -> UserInDB:
        """The admin account lives in env, not in users.json.

        ``hashed_password`` is a non-verifiable placeholder: admin auth goes
        through the constant-time comparison in ``authenticate_user``, never
        through hash verification, so nothing can match this value.
        """
        return UserInDB(
            username=Config.HOST_USERNAME,
            hashed_password="!",  # Not a valid hash; cannot verify against it.
            is_host=True,
            email="admin@localhost",
            disabled=False,
        )

    def get_all_users(self) -> list[dict]:
        return [
            {
                "username": username,
                "email": record.get("email"),
                "full_name": record.get("full_name"),
                "disabled": record.get("disabled", False),
                "is_host": record.get("is_host", False),
            }
            for username, record in self.users.items()
        ]

    # -------------------------------------------------------------- write

    def create_user(self, user_data) -> tuple[bool, str]:
        try:
            validate_username(user_data.username)
        except UnsafePathError as exc:
            return False, str(exc)

        if self._is_host(user_data.username):
            return False, "Username not allowed"

        if len(user_data.password or "") < Config.MIN_PASSWORD_LENGTH:
            return (
                False,
                f"Password must be at least {Config.MIN_PASSWORD_LENGTH} characters",
            )

        hashed_password = self.pwd_context.hash(user_data.password)
        record = {
            "username": user_data.username,
            "email": user_data.email,
            "full_name": user_data.full_name,
            "hashed_password": hashed_password,
            "disabled": False,
            "is_host": False,
        }

        created = True

        def mutate(data):
            nonlocal created
            if user_data.username in data:
                created = False
                return data
            data[user_data.username] = record
            return data

        try:
            self._store.update(mutate)
        except OSError:
            return False, "Failed to save user data"

        if not created:
            return False, "Username already exists"
        return True, "User created successfully"

    def set_disabled(self, username: str, disabled: bool) -> bool:
        changed = False

        def mutate(data):
            nonlocal changed
            record = data.get(username)
            if record is None:
                return data
            record["disabled"] = bool(disabled)
            changed = True
            return data

        self._store.update(mutate)
        return changed

    # ------------------------------------------------------- authenticate

    def authenticate_user(self, username: str, password: str):
        """Verify credentials. Returns a ``UserInDB`` or ``False``."""
        if not username or not password:
            return False

        if self._is_host(username):
            expected = Config.HOST_PASSWORD or ""
            # Constant-time: a timing difference here leaks the admin password
            # one character at a time.
            if expected and hmac.compare_digest(password, expected):
                return self._host_user()
            return False

        record = self.users.get(username)
        if not record:
            # Verify against a decoy so a missing user takes as long as a wrong
            # password. Without this, response timing enumerates valid accounts.
            try:
                self.pwd_context.verify(password, _DUMMY_HASH)
            except Exception:
                pass
            return False

        try:
            if not self.pwd_context.verify(password, record.get("hashed_password", "")):
                return False
        except Exception:
            return False

        if record.get("disabled"):
            return False

        try:
            return UserInDB(**record)
        except (TypeError, ValueError):
            return False
