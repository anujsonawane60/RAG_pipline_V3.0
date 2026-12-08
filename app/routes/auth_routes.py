"""Registration, login, and session bootstrap."""

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm

from app.auth import (
    create_access_token,
    get_current_active_user,
    get_host_admin,
    new_session_id,
)
from app.config import Config
from app.models.schemas import Token, User, UserCreate
from app.rate_limit import RateLimiter, caller_key

router = APIRouter()

# Login and registration are the two endpoints worth brute-forcing.
_login_limiter = RateLimiter(10, 60, name="login attempts")
_register_limiter = RateLimiter(5, 300, name="registrations")


def _user_manager():
    from app.auth import _get_user_manager

    return _get_user_manager()


@router.post("/register", response_model=User)
async def register_user(user_data: UserCreate, request: Request):
    _register_limiter.enforce(caller_key(request))

    success, message = _user_manager().create_user(user_data)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=message
        )

    return User(
        username=user_data.username,
        email=user_data.email,
        full_name=user_data.full_name,
        disabled=False,
        is_host=False,
    )


@router.post("/token", response_model=Token)
async def login_for_access_token(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
):
    _login_limiter.enforce(caller_key(request))

    user = _user_manager().authenticate_user(form_data.username, form_data.password)
    if not user:
        # One message for both "no such user" and "wrong password", so the
        # response cannot be used to enumerate accounts.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(
        data={
            "sub": user.username,
            "is_host": bool(getattr(user, "is_host", False)),
        },
        expires_delta=timedelta(minutes=Config.ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return Token(access_token=token, token_type="bearer")


@router.get("/users/me", response_model=User)
async def read_users_me(current_user: User = Depends(get_current_active_user)):
    return current_user


@router.get("/session")
async def issue_session():
    """Mint an opaque session ID for anonymous callers on public chatbots.

    The client stores this and sends it with each question, which is what keeps
    one visitor's chat history out of another visitor's prompt.
    """
    return {"session_id": new_session_id()}


@router.get("/users")
async def list_users(_: User = Depends(get_host_admin)):
    return {"users": _user_manager().get_all_users()}


@router.post("/users/{username}/disable")
async def disable_user(username: str, admin: User = Depends(get_host_admin)):
    if username == admin.username or username == Config.HOST_USERNAME:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot disable the administrator account",
        )
    if not _user_manager().set_disabled(username, True):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )
    return {"status": "success", "username": username, "disabled": True}


@router.post("/users/{username}/enable")
async def enable_user(username: str, _: User = Depends(get_host_admin)):
    if not _user_manager().set_disabled(username, False):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )
    return {"status": "success", "username": username, "disabled": False}
