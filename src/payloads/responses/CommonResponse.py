from typing import Any
from pydantic import BaseModel


def payload_response(
    status_code: int, message: str, data: list[Any] | Any = None
) -> dict:
    """Standard API response wrapper."""
    return {
        "status_code": status_code,
        "message": message,
        "data": data,
    }


def payload_response_error(
    status_code: int, message: str, error_detail: Any = None
) -> dict:
    """Helper wrapper for error handling."""
    return {
        "status_code": status_code,
        "message": message,
        "data": None,
        "error": error_detail,
    }
