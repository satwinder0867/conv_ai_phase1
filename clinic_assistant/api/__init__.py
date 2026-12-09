"""HTTP API in front of the dialogue manager, used by the web UI, the API tests and the evaluation."""
from clinic_assistant.api.app import create_app

__all__ = ["create_app"]
