"""Where the library keeps its secrets, and the one address Google sends a person back to.

``OP_LIBRARY_SECRETS_DIR`` is a read-only mount (compose: ``${OP_SECRETS_DIR:-./secrets}/library``, made
mode 700 by ``scripts/lib/secrets_control_plane.sh``). It holds ``token_key`` (Fernet keys, one per
line, newest first) and ``google_oauth_client.json`` (the owner's own Desktop-app client).

The sign-in redirect is the loopback address of Cropwright's published port
(https://developers.google.com/identity/protocols/oauth2/native-app, "Loopback IP address"), so a
browser on the host lands on Cropwright's root page and a browser elsewhere pastes the address back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.env import env_int, env_path


if TYPE_CHECKING:
    from pathlib import Path


SECRETS_DIR_ENV = 'OP_LIBRARY_SECRETS_DIR'
DEFAULT_SECRETS_DIR = '/run/secrets/op_library'
TOKEN_KEY_FILE = 'token_key'  # nosec B105  a file name, not a credential
CLIENT_FILE = 'google_oauth_client.json'
DEFAULT_CROPWRIGHT_PORT = 5184


def library_secrets_dir() -> Path:
    """The folder that holds the token key and the Google client file."""
    return env_path(SECRETS_DIR_ENV, DEFAULT_SECRETS_DIR)


def cropwright_port() -> int:
    """The published Cropwright port (``OP_CROPWRIGHT_PORT``), the port of the sign-in redirect."""
    return env_int('OP_CROPWRIGHT_PORT', DEFAULT_CROPWRIGHT_PORT, minimum=1, maximum=65535)


def redirect_uri() -> str:
    """``http://127.0.0.1:<Cropwright port>/``: the loopback redirect Google accepts for a Desktop client."""
    return f'http://127.0.0.1:{cropwright_port()}/'
