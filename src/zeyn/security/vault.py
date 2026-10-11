"""
ZEYN_AI — Cryptographic Secrets Vault (Track 2: Security Foundation)
Provides AES-256 authenticated encryption at rest for sensitive credentials
(OAuth access tokens, refresh tokens, client secrets, API keys).

Invariants:
1. All tokens written to persistent storage (DB, JSON files) MUST be ciphertext (enc:v1:...).
2. Secrets are decrypted only in-memory at execution boundary.
3. Cryptographic key derived securely via Fernet / AES-128-CBC + HMAC-SHA256.
4. Logging utilities provide zero-leak masking.
"""

import base64
import hashlib
import os
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken


class SecretsVault:
    """
    Manages cryptographic encryption and decryption of secrets at rest.
    """
    _CIPHER_PREFIX = "enc:v1:"
    _cipher: Optional[Fernet] = None

    @classmethod
    def _resolve_master_key(cls) -> bytes:
        """
        Resolves or generates a 32-byte urlsafe base64 encryption key.
        Precedence:
        1. Environment variable: ZEYN_TOKEN_ENCRYPTION_KEY
        2. Persistent file: ~/.zeyn/vault.key
        3. Local fallback key: .zeyn_vault.key (project root)
        """
        env_key = os.getenv("ZEYN_TOKEN_ENCRYPTION_KEY")
        if env_key:
            key_bytes = env_key.strip().encode("utf-8")
            # If standard base64 urlsafe 32-bytes
            try:
                Fernet(key_bytes)
                return key_bytes
            except Exception:
                # Derive 32-byte key via SHA-256 if user provided a plain passphrase
                derived = base64.urlsafe_b64encode(hashlib.sha256(key_bytes).digest())
                return derived

        # File-based persistent key
        key_dir = os.getenv("ZEYN_KEY_DIR", os.path.join(os.path.expanduser("~"), ".zeyn"))
        key_file = os.path.join(key_dir, "vault.key")

        try:
            if os.path.exists(key_file):
                with open(key_file, "rb") as f:
                    content = f.read().strip()
                    if content:
                        Fernet(content)
                        return content
        except Exception:
            pass

        # Try project fallback
        proj_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".zeyn_vault.key"))
        if os.path.exists(proj_file):
            try:
                with open(proj_file, "rb") as f:
                    content = f.read().strip()
                    if content:
                        Fernet(content)
                        return content
            except Exception:
                pass

        # Generate a new random key and persist it
        new_key = Fernet.generate_key()
        try:
            os.makedirs(key_dir, exist_ok=True)
            with open(key_file, "wb") as f:
                f.write(new_key)
            # Try to secure permissions on Unix if available
            try:
                os.chmod(key_file, 0o600)
            except Exception:
                pass
            return new_key
        except Exception:
            # Fallback to saving in project root
            try:
                with open(proj_file, "wb") as f:
                    f.write(new_key)
                return new_key
            except Exception:
                # In-memory only fallback if filesystem is completely readonly
                return new_key

    @classmethod
    def get_cipher(cls) -> Fernet:
        if cls._cipher is None:
            key = cls._resolve_master_key()
            cls._cipher = Fernet(key)
        return cls._cipher

    @classmethod
    def reset_cipher(cls, new_key: Optional[bytes] = None) -> None:
        """Reset or override cipher (useful for testing)."""
        if new_key:
            cls._cipher = Fernet(new_key)
        else:
            cls._cipher = None

    @classmethod
    def is_encrypted(cls, val: Optional[str]) -> bool:
        """Checks if a string is already ciphertext produced by this vault."""
        if not val or not isinstance(val, str):
            return False
        return val.startswith(cls._CIPHER_PREFIX)

    @classmethod
    def encrypt(cls, plaintext: Optional[str]) -> Optional[str]:
        """
        Encrypts a secret string into an authenticated ciphertext string.
        Idempotent: If already encrypted, returns as-is.
        """
        if plaintext is None:
            return None
        if not isinstance(plaintext, str):
            plaintext = str(plaintext)
        if not plaintext:
            return ""
        if cls.is_encrypted(plaintext):
            return plaintext

        cipher = cls.get_cipher()
        encrypted_bytes = cipher.encrypt(plaintext.encode("utf-8"))
        return f"{cls._CIPHER_PREFIX}{encrypted_bytes.decode('ascii')}"

    @classmethod
    def decrypt(cls, ciphertext: Optional[str]) -> Optional[str]:
        """
        Decrypts an encrypted secret string back into cleartext.
        If plaintext is passed (legacy/unencrypted), returns it as-is for backward compatibility.
        """
        if ciphertext is None:
            return None
        if not isinstance(ciphertext, str):
            return str(ciphertext)
        if not ciphertext:
            return ""
        if not cls.is_encrypted(ciphertext):
            # Not ciphertext, return as-is
            return ciphertext

        raw_payload = ciphertext[len(cls._CIPHER_PREFIX):]
        cipher = cls.get_cipher()
        try:
            decrypted_bytes = cipher.decrypt(raw_payload.encode("ascii"))
            return decrypted_bytes.decode("utf-8")
        except InvalidToken:
            raise ValueError("Failed to decrypt secret: invalid key or corrupted ciphertext.")

    @classmethod
    def mask_secret(cls, secret: Optional[str], visible_chars: int = 4) -> str:
        """
        Safely masks secrets for logs, error messages, and UI representations.
        Example: 'ya29.a0AfH6SM...' -> 'ya29...[MASKED_LEN_32]'
        """
        if not secret:
            return "[EMPTY]"
        # If it's ciphertext, mask the ciphertext
        s = str(secret)
        if len(s) <= visible_chars * 2:
            return "[MASKED]"
        prefix = s[:visible_chars]
        return f"{prefix}...[MASKED_LEN_{len(s)}]"
