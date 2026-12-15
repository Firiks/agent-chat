"""Error types; the API maps them to HTTP responses or SSE error events."""


class AppError(Exception):
    """An error with an HTTP status and a message safe to return."""

    status_code = 400

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        if status_code:
            self.status_code = status_code


class UserFacingError(AppError):
    """A sentence meant for the end user (mirrors the main application's FrontendException)."""

    status_code = 400


class AuthError(AppError):
    """Caller is not the main application or carries no user id."""

    status_code = 401


class LiteLLMError(AppError):
    status_code = 502


class ContextError(AppError):
    """The context callback to the main application failed or returned unusable data."""

    status_code = 502
