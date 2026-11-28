import base64
import os
import re

import pytest
from pydantic import SecretStr, ValidationError

from contract_analyzer.core.errors import InvalidInputError
from contract_analyzer.services.auth import generate_api_key, hash_api_key
from contract_analyzer.services.secretbox import SecretBox, SecretDecryptionError
from contract_analyzer.services.webhooks import check_destination, validate_endpoint_url
from contract_analyzer.settings import ChatProvider, Settings

WEBHOOK_KEY = base64.b64encode(os.urandom(32)).decode()


@pytest.mark.parametrize(
    "url",
    [
        "https://hooks.example.com/contracts",
        "https://8.8.8.8:8443/hook",
    ],
)
def test_public_https_urls_are_accepted(url: str) -> None:
    assert validate_endpoint_url(url, allow_private=False) == url


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://hooks.example.com/x", "must use https"),
        ("ftp://hooks.example.com/x", "must use https"),
        ("https://user:pass@hooks.example.com/x", "no credentials"),
        ("https://localhost/x", "public host"),
        ("https://metadata.internal/x", "public host"),
        ("https://127.0.0.1/x", "public address"),
        ("https://10.0.0.8/x", "public address"),
        ("https://169.254.169.254/latest/meta-data", "public address"),
        ("https://[::1]/x", "public address"),
        ("https://203.0.113.7/x", "public address"),
    ],
)
def test_private_and_unsafe_urls_are_refused(url: str, message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        validate_endpoint_url(url, allow_private=False)


def test_private_urls_are_allowed_when_configured_for_development() -> None:
    url = "http://localhost:9000/hook"

    assert validate_endpoint_url(url, allow_private=True) == url


async def test_a_host_that_resolves_to_a_private_address_is_refused_at_send_time() -> None:
    with pytest.raises(InvalidInputError, match="resolves to a non-public address"):
        await check_destination("https://localhost/hook", allow_private=False)


def test_secret_box_round_trips_and_binds_the_ciphertext_to_its_row() -> None:
    box = SecretBox(os.urandom(32))
    sealed = box.encrypt("whsec_abc", context=b"row-1")

    assert box.decrypt(sealed, context=b"row-1") == "whsec_abc"
    with pytest.raises(SecretDecryptionError):
        box.decrypt(sealed, context=b"row-2")
    with pytest.raises(SecretDecryptionError):
        box.decrypt(sealed[:-1] + bytes([sealed[-1] ^ 1]), context=b"row-1")


def test_api_keys_have_a_lookup_prefix_and_are_stored_hashed() -> None:
    key = generate_api_key()

    assert re.fullmatch(r"ca_[0-9a-f]{12}_[A-Za-z0-9_-]{43}", key.plaintext)
    assert key.plaintext.startswith(f"ca_{key.prefix}_")
    assert key.key_hash == hash_api_key(key.plaintext)
    assert len(key.key_hash) == 32


def test_settings_name_the_missing_key_for_the_chosen_provider() -> None:
    with pytest.raises(ValidationError, match="LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY"):
        Settings(
            _env_file=None,
            llm_provider=ChatProvider.ANTHROPIC,
            openai_api_key=SecretStr("sk-test"),
            webhook_secret_key=SecretStr(WEBHOOK_KEY),
        )


@pytest.mark.parametrize(
    ("key", "message"),
    [("not base64!", "must be base64"), (base64.b64encode(b"short").decode(), "32 bytes")],
)
def test_settings_refuse_a_bad_webhook_encryption_key(key: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Settings(
            _env_file=None, openai_api_key=SecretStr("sk-test"), webhook_secret_key=SecretStr(key)
        )


def test_empty_environment_variables_count_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("OPENAI_MODEL", "")
    monkeypatch.setenv("WEBHOOK_SECRET_KEY", WEBHOOK_KEY)

    settings = Settings(_env_file=None)

    assert settings.chat_providers == [ChatProvider.OPENAI]
    assert settings.openai_model == Settings.model_fields["openai_model"].default


def test_only_providers_with_a_key_are_available() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr("sk-test"),
        gemini_api_key=SecretStr("g-test"),
        webhook_secret_key=SecretStr(WEBHOOK_KEY),
    )

    assert settings.chat_providers == [ChatProvider.OPENAI, ChatProvider.GEMINI]
