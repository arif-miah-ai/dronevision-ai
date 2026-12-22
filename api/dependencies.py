import secrets
from fastapi import Header, HTTPException
from src.config import API_KEY

def authorize(x_api_key: str | None = Header(default=None)):
    if API_KEY and not secrets.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(401, "Invalid API key")
