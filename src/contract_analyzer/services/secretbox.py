import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from contract_analyzer.core.errors import ContractAnalyzerError

_NONCE_BYTES = 12


class SecretDecryptionError(ContractAnalyzerError):
    pass


class SecretBox:
    """AES-256-GCM for secrets stored in the database.

    The context (associated data) binds a ciphertext to its row, so a secret copied
    into another row does not decrypt.
    """

    def __init__(self, key: bytes) -> None:
        if len(key) != 32:
            raise ValueError("SecretBox needs a 32-byte key")
        self._aead = AESGCM(key)

    def encrypt(self, plaintext: str, *, context: bytes) -> bytes:
        nonce = os.urandom(_NONCE_BYTES)
        return nonce + self._aead.encrypt(nonce, plaintext.encode(), context)

    def decrypt(self, ciphertext: bytes, *, context: bytes) -> str:
        nonce, sealed = ciphertext[:_NONCE_BYTES], ciphertext[_NONCE_BYTES:]
        try:
            return self._aead.decrypt(nonce, sealed, context).decode()
        except InvalidTag as e:
            raise SecretDecryptionError("secret does not decrypt with WEBHOOK_SECRET_KEY") from e
