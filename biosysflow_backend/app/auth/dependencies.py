import hmac
import os
from typing import Any, Callable, Optional

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.auth.jwt_handler import decode_access_token
from app.database.connection import get_db
from app.models.user import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")
oauth2_scheme_optional = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


def _normalize_role(role_val: Any) -> str:
    if hasattr(role_val, "value"):
        return str(role_val.value).strip().lower()
    return str(role_val or "").strip().lower()


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    payload = decode_access_token(token)
    if payload is None:
        raise credentials_exception
    email: str = payload.get("sub")
    if email is None:
        raise credentials_exception
    user = db.query(User).filter(User.email == email).first()
    if user is None:
        raise credentials_exception
    return user


def require_roles(*allowed_roles: str) -> Callable[[User], User]:
    """Dependency enforcing that the authenticated user holds one of `allowed_roles`."""
    normalized_allowed = {_normalize_role(r) for r in allowed_roles}

    def _checker(current_user: User = Depends(get_current_user)) -> User:
        if _normalize_role(current_user.role) not in normalized_allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this resource.",
            )
        return current_user

    return _checker


def require_admin_or_cron_secret(
    token: Optional[str] = Depends(oauth2_scheme_optional),
    x_cron_secret: Optional[str] = Header(default=None, alias="X-Cron-Secret"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """
    Allow either an authenticated `admin` user OR a caller presenting a valid
    `X-Cron-Secret` header matching the `CRON_SECRET` environment variable.
    """
    if x_cron_secret is not None:
        expected = os.environ.get("CRON_SECRET", "")
        if expected and hmac.compare_digest(x_cron_secret, expected):
            return {
                "actor_type": "cron",
                "user": None,
                "trigger_source": "render_cron_weekly",
            }
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid cron secret.",
        )

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_current_user(token=token, db=db)
    if _normalize_role(user.role) != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role or valid X-Cron-Secret required.",
        )
    return {
        "actor_type": "admin",
        "user": user,
        "trigger_source": "admin_manual",
    }
