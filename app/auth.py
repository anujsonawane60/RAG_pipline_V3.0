"""JWT issuance and the auth dependencies used by the routes.

Changes from the original:

* The admin branch no longer calls ``get_password_hash("__placeholder__")`` on
  every request. bcrypt is deliberately ~100ms; running it per request on the
  hot path was pure waste.
* Tokens carry a ``jti`` and issued-at claim, and ``is_host`` is re-derived
  from storage rather than trusted from the token body alone.
* The bcrypt availability probe runs once at import, not per hash.
"""

import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.config import Config
from app.models.schemas import TokenData, User

# Probe bcrypt once at import. Some environments ship a bcrypt build passlib
# cannot drive; falling back beats refusing to start, but it is logged loudly.
try:
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
    _probe = pwd_context.hash("probe")
    if not pwd_context.verify("probe", _probe):
        raise RuntimeError("bcrypt verification round-trip failed")
except Exception as exc:  # pragma: no cover - environment dependent
    print(
        f"WARNING: bcrypt unavailable ({exc}). Falling back to pbkdf2_sha256. "
        "Install a working bcrypt for production."
    )
    pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
oauth2_scheme_optional = OAuth2PasswordBearer(tokenUrl="token", auto_error=False)

CREDENTIALS_EXCEPTION = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Could not validate credentials",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return pwd_context.verify(plain_password, hashed_password)
    except Exception:
        return False


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = dict(data)
    now = datetime.now(timezone.utc)
    expire = now + (
        expires_delta or timedelta(minutes=Config.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update(
        {
            "exp": expire,
            "iat": now,
            # A unique token ID, so tokens can be revoked by jti if you later
            # add a denylist.
            "jti": uuid.uuid4().hex,
        }
    )
    return jwt.encode(to_encode, Config.JWT_SECRET_KEY, algorithm=Config.ALGORITHM)


def new_session_id() -> str:
    """Opaque session key for anonymous users on public chatbots.

    Used to partition chat history so one visitor's conversation never becomes
    another visitor's prompt context.
    """
    return secrets.token_urlsafe(24)


# ------------------------------------------------------------- user manager

_user_manager = None


def _get_user_manager():
    """Lazy singleton, avoiding a circular import at module load."""
    global _user_manager
    if _user_manager is None:
        from app.services.user_manager import UserManager

        _user_manager = UserManager()
    return _user_manager


def set_user_manager(manager) -> None:
    """Inject the shared UserManager built by the app factory."""
    global _user_manager
    _user_manager = manager


# ------------------------------------------------------------- token decode


def _decode_token(token: str) -> TokenData:
    try:
        payload = jwt.decode(
            token,
            Config.JWT_SECRET_KEY,
            algorithms=[Config.ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except JWTError as exc:
        raise CREDENTIALS_EXCEPTION from exc

    username = payload.get("sub")
    if not username or not isinstance(username, str):
        raise CREDENTIALS_EXCEPTION

    return TokenData(username=username, is_host=bool(payload.get("is_host", False)))


def _load_user(token_data: TokenData) -> Optional[User]:
    """Resolve a token to a current user record.

    ``is_host`` comes from storage, not from the token. A token is only a claim
    about identity; privilege is looked up fresh so revoking admin takes effect
    immediately rather than at token expiry.
    """
    user_manager = _get_user_manager()
    user = user_manager.get_user(token_data.username)
    if user is None:
        return None

    return User(
        username=user.username,
        email=user.email,
        full_name=user.full_name,
        disabled=bool(user.disabled),
        is_host=bool(user.is_host),
    )


# ------------------------------------------------------------- dependencies


async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    token_data = _decode_token(token)
    user = _load_user(token_data)
    if user is None:
        raise CREDENTIALS_EXCEPTION
    return user


async def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    if current_user.disabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled"
        )
    return current_user


async def get_current_user_optional(
    token: Optional[str] = Depends(oauth2_scheme_optional),
) -> Optional[User]:
    """Resolve a user if a valid token is present; otherwise ``None``.

    Used by public chatbot endpoints, which serve anonymous callers but should
    still recognise a logged-in one.
    """
    if not token:
        return None
    try:
        token_data = _decode_token(token)
    except HTTPException:
        return None

    user = _load_user(token_data)
    if user is None or user.disabled:
        return None
    return user


def is_admin(user: Optional[User]) -> bool:
    """Single definition of "is this caller an admin?".

    The routes previously repeated ``user.is_host or user.username ==
    Config.HOST_USERNAME`` in six places, which is exactly how an authorization
    check drifts out of sync.
    """
    if user is None:
        return False
    return bool(user.is_host) or user.username == Config.HOST_USERNAME


async def get_host_admin(current_user: User = Depends(get_current_active_user)) -> User:
    if not is_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Administrator access required"
        )
    return current_user
