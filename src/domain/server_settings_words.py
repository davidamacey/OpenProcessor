"""The words of the server settings screen: a title and a line of help for every section, a label and a line of help
for every field, and the labels of the choices. Served by ``GET /curation/admin/settings`` so no screen holds its own."""

from __future__ import annotations

from typing import Final


SECTION_WORDS: Final[dict[str, tuple[str, str]]] = {
    'sign_in': (
        'Sign-in',
        'How people sign in: with a password, and with a single sign-on provider.',
    ),
    'email': (
        'Email',
        (
            'The mail account that sends share emails. Leave the server empty and no email is sent. '
            'The account password is kept in a file on the server, never here.'
        ),
    ),
    'phones': ('Phones', 'What this server accepts from phone apps.'),
    'videos': ('Videos', 'How videos are prepared for playing in the browser.'),
    'exports': ('Exports', 'How many finished exports each project keeps.'),
    'models': ('Models', 'Which models may run.'),
}

FIELD_WORDS: Final[dict[str, tuple[str, str]]] = {
    'sign_in.password_sign_in': (
        'Password sign-in',
        'People may sign in with an email and a password. Turn it off only when a provider is set up.',
    ),
    'sign_in.password_min_length': (
        'Shortest password',
        'The fewest characters a new password may have.',
    ),
    'sign_in.oidc_issuer': (
        'Provider address',
        'The address of your single sign-on provider. Empty turns it off.',
    ),
    'sign_in.oidc_client_id': ('Client id', 'The id your provider gave this server.'),
    'sign_in.oidc_scopes': (
        'Scopes',
        'What the server asks the provider for. It must include openid.',
    ),
    'sign_in.oidc_role_claim': (
        'Role claim',
        'The provider claim that says whether a person is an administrator.',
    ),
    'sign_in.oidc_quota_claim': (
        'Space claim',
        'The provider claim that sets how much space a person may use.',
    ),
    'sign_in.oidc_admin_group': (
        'Administrator group',
        'People in this provider group become administrators.',
    ),
    'sign_in.oidc_allow_http': (
        'Allow an unencrypted provider',
        'Only for a provider on your own network. Anyone on the path can read what it sends.',
    ),
    'sign_in.oidc_auto_create': (
        'Create accounts on first sign-in',
        'A person the provider signs in for the first time gets an account.',
    ),
    'sign_in.oidc_button_text': ('Button text', 'The words on the single sign-on button.'),
    'email.host': ('Mail server', 'The address of the mail server. Empty turns email off.'),
    'email.port': ('Port', 'Leave empty for the usual port of the chosen protection.'),
    'email.security': ('Protection', 'How the connection to the mail server is protected.'),
    'email.username': (
        'Account name',
        'Leave empty for a mail server on your network that needs none.',
    ),
    'email.sender': (
        'Sender address',
        'The address share emails come from, such as photos@example.test.',
    ),
    'phones.hints': ('Keep what phones read', 'Keep what a phone worked out about its photos.'),
    'phones.title_drafts': (
        'Take title drafts',
        'Accept title drafts that phones write for memories.',
    ),
    'videos.transcode': (
        'Prepare videos on the graphics card',
        'Make versions of videos that every browser can play.',
    ),
    'exports.keep_last': (
        'Exports kept',
        'How many finished exports a project keeps. 0 keeps all of them.',
    ),
    'models.turned_off': ('Models off', 'Work that needs one of these models is not offered.'),
}

SECURITY_LABELS: Final[dict[str, str]] = {
    'starttls': 'Start encryption on the usual port (STARTTLS)',
    'tls': 'Encrypted from the first byte (TLS)',
    'none': 'None, only for a server on your network',
}

TRANSCODE_LABELS: Final[dict[str, str]] = {
    'nvenc': 'On the graphics card',
    'off': 'Off',
}
