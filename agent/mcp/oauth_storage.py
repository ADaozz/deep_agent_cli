"""Encrypted OAuth credentials scoped to the MCP configuration directory."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from key_value.aio.stores.filetree import (
    FileTreeStore,
    FileTreeV1CollectionSanitizationStrategy,
    FileTreeV1KeySanitizationStrategy,
)
from key_value.aio.wrappers.encryption import FernetEncryptionWrapper

from agent.secrets.store import load_or_create_fernet


def _tokens_dir(directory: Path, server_name: str | None = None) -> Path:
    base = directory / "tokens"
    if not server_name:
        return base
    digest = hashlib.sha256(server_name.encode("utf-8")).hexdigest()[:24]
    return base / digest


def oauth_token_storage(directory: Path, *, server_name: str | None = None) -> FernetEncryptionWrapper:
    fernet = load_or_create_fernet(directory)
    tokens = _tokens_dir(directory, server_name)
    tokens.mkdir(parents=True, mode=0o700, exist_ok=True)
    return FernetEncryptionWrapper(FileTreeStore(
        data_directory=tokens,
        key_sanitization_strategy=FileTreeV1KeySanitizationStrategy(tokens),
        collection_sanitization_strategy=FileTreeV1CollectionSanitizationStrategy(tokens),
    ), fernet=fernet)


def clear_oauth_tokens(directory: Path, *, server_name: str) -> None:
    """Remove persisted OAuth tokens for a removed server."""
    target = _tokens_dir(directory, server_name)
    if target.exists() and not target.is_symlink():
        shutil.rmtree(target, ignore_errors=True)
