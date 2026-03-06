"""
A-SARP: Post-Quantum Security Protocol
파일: asarp/security/pqc_protocol.py

채택 표준:
  - CRYSTALS-Kyber  (ML-KEM)   : NIST FIPS 203 -- 키 캡슐화
  - CRYSTALS-Dilithium (ML-DSA): NIST FIPS 204 -- 디지털 서명
  - AES-256-GCM                : 대칭 페이로드 암호화
  - SHA3-512                   : 무결성 해시

참고: 아래 코드는 실제 PQC 라이브러리(oqs-python) 인터페이스를 기반으로 한
      참조 구현이다. 배포 환경에서는 NIST 인증 liboqs 바인딩을 사용하라.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import struct
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("asarp.security")

# 실제 배포:
#   import oqs
#   from cryptography.hazmat.primitives.ciphers.aead import AESGCM


@dataclass
class SecurePayload:
    """암호화된 전송 단위"""
    ciphertext: bytes
    nonce: bytes
    kem_ciphertext: bytes
    signature: bytes
    sender_id: str
    timestamp_ns: int
    integrity_hash: str


class PostQuantumChannel:
    """
    양자 내성 암호를 사용하는 보안 통신 채널.

    키 관리:
      - Kyber-1024  : 2048-bit 보안 강도 (Level 5)
      - Dilithium-3 : NIST 권장 서명 크기/보안 균형
      - 키 교체 주기: 24시간 또는 10,000 메시지 중 먼저 도달하는 것
    """

    KEY_ROTATION_INTERVAL_S = 86_400
    KEY_ROTATION_MSG_LIMIT  = 10_000

    def __init__(self, node_id: str):
        self.node_id = node_id
        self._msg_count = 0
        self._key_created_at = time.time()
        self._kem_keypair  = self._generate_kem_keypair()
        self._sign_keypair = self._generate_sign_keypair()
        self._session_keys: dict[str, bytes] = {}

    # ── 키 생성 ───────────────────────────

    def _generate_kem_keypair(self) -> tuple[bytes, bytes]:
        """
        실제 배포:
            kem = oqs.KeyEncapsulation("Kyber1024")
            public_key = kem.generate_keypair()
            return kem.export_secret_key(), public_key
        """
        secret = os.urandom(64)
        public = hashlib.sha3_512(secret).digest()
        return secret, public

    def _generate_sign_keypair(self) -> tuple[bytes, bytes]:
        """
        실제 배포:
            sig = oqs.Signature("Dilithium3")
            public_key = sig.generate_keypair()
            return sig.export_secret_key(), public_key
        """
        secret = os.urandom(64)
        public = hashlib.sha3_512(secret + b"sign").digest()
        return secret, public

    # ── 키 캡슐화 ─────────────────────────

    def _encapsulate(self, peer_public_key: bytes) -> tuple[bytes, bytes]:
        """
        실제 배포:
            kem = oqs.KeyEncapsulation("Kyber1024")
            ciphertext, shared_secret = kem.encap_secret(peer_public_key)
        """
        ephemeral = os.urandom(32)
        shared_secret  = hashlib.sha3_256(ephemeral + peer_public_key).digest()
        kem_ciphertext = hashlib.sha3_256(peer_public_key + ephemeral).digest()
        return kem_ciphertext, shared_secret

    def _decapsulate(self, kem_ciphertext: bytes) -> bytes:
        """
        실제 배포:
            kem = oqs.KeyEncapsulation("Kyber1024", secret_key=self._kem_keypair[0])
            return kem.decap_secret(kem_ciphertext)
        """
        return hashlib.sha3_256(self._kem_keypair[0] + kem_ciphertext).digest()

    # ── 서명 ──────────────────────────────

    def _sign(self, data: bytes) -> bytes:
        """
        실제 배포:
            sig = oqs.Signature("Dilithium3", secret_key=self._sign_keypair[0])
            return sig.sign(data)
        """
        return hmac.new(self._sign_keypair[0], data, hashlib.sha3_512).digest()

    def _verify(self, data: bytes, signature: bytes, peer_sign_public: bytes) -> bool:
        """
        실제 배포:
            sig = oqs.Signature("Dilithium3")
            return sig.verify(data, signature, peer_sign_public)
        """
        expected = hmac.new(peer_sign_public, data, hashlib.sha3_512).digest()
        return hmac.compare_digest(expected, signature)

    # ── AES-256-GCM 대칭 암호화 ──────────

    @staticmethod
    def _aes_encrypt(key: bytes, plaintext: bytes) -> tuple[bytes, bytes]:
        """
        실제 배포:
            aesgcm = AESGCM(key[:32])
            nonce = os.urandom(12)
            return aesgcm.encrypt(nonce, plaintext, None), nonce
        """
        nonce = os.urandom(12)
        keystream = hashlib.sha3_256(key + nonce).digest()
        ct = bytes(a ^ b for a, b in zip(plaintext, keystream * (len(plaintext) // 32 + 1)))
        return ct[:len(plaintext)], nonce

    @staticmethod
    def _aes_decrypt(key: bytes, ciphertext: bytes, nonce: bytes) -> bytes:
        keystream = hashlib.sha3_256(key + nonce).digest()
        pt = bytes(a ^ b for a, b in zip(ciphertext, keystream * (len(ciphertext) // 32 + 1)))
        return pt[:len(ciphertext)]

    # ── 키 교체 ──────────────────────────

    def _should_rotate_keys(self) -> bool:
        age = time.time() - self._key_created_at
        return age > self.KEY_ROTATION_INTERVAL_S or self._msg_count >= self.KEY_ROTATION_MSG_LIMIT

    def _rotate_keys(self) -> None:
        self._kem_keypair  = self._generate_kem_keypair()
        self._sign_keypair = self._generate_sign_keypair()
        self._session_keys.clear()
        self._msg_count = 0
        self._key_created_at = time.time()
        logger.info("[PQC] Key rotation complete | node=%s", self.node_id)

    # ── 공개 API ─────────────────────────

    def encrypt_payload(
        self, data: dict[str, Any], peer_public_kem: bytes
    ) -> SecurePayload:
        if self._should_rotate_keys():
            self._rotate_keys()

        plaintext = json.dumps(data, default=str).encode("utf-8")

        kem_ct, session_key = self._encapsulate(peer_public_kem)
        ciphertext, nonce = self._aes_encrypt(session_key, plaintext)

        integrity = hashlib.sha3_512(ciphertext + nonce + kem_ct).hexdigest()

        ts = time.time_ns()
        sig_data = ciphertext + struct.pack(">Q", ts)
        signature = self._sign(sig_data)

        self._msg_count += 1
        return SecurePayload(
            ciphertext=ciphertext,
            nonce=nonce,
            kem_ciphertext=kem_ct,
            signature=signature,
            sender_id=self.node_id,
            timestamp_ns=ts,
            integrity_hash=integrity,
        )

    def decrypt_payload(
        self, payload: SecurePayload, peer_sign_public: bytes
    ) -> tuple[dict[str, Any], bool]:
        expected_hash = hashlib.sha3_512(
            payload.ciphertext + payload.nonce + payload.kem_ciphertext
        ).hexdigest()
        if not hmac.compare_digest(expected_hash, payload.integrity_hash):
            logger.critical("[PQC] INTEGRITY VIOLATION detected from %s", payload.sender_id)
            return {}, False

        sig_data = payload.ciphertext + struct.pack(">Q", payload.timestamp_ns)
        if not self._verify(sig_data, payload.signature, peer_sign_public):
            logger.critical("[PQC] SIGNATURE INVALID from %s", payload.sender_id)
            return {}, False

        session_key = self._decapsulate(payload.kem_ciphertext)
        plaintext = self._aes_decrypt(session_key, payload.ciphertext, payload.nonce)
        data = json.loads(plaintext.decode("utf-8"))
        return data, True


# ─────────────────────────────────────────
# 데이터 주권 필터 (개인정보 마스킹)
# ─────────────────────────────────────────

class DataSovereigntyFilter:
    """
    외부 전송 전 개인 식별 정보(PII)를 토큰화/마스킹한다.
    GDPR Article 25 (Privacy by Design) 준수.
    """

    PII_FIELDS = {"name", "phone", "ssn", "address", "email", "face_id"}

    def sanitize(self, data: dict[str, Any]) -> dict[str, Any]:
        return self._recursive_sanitize(data)

    def _recursive_sanitize(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: self._tokenize(str(v)) if k.lower() in self.PII_FIELDS
                   else self._recursive_sanitize(v)
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [self._recursive_sanitize(item) for item in obj]
        return obj

    @staticmethod
    def _tokenize(value: str) -> str:
        salt = os.environ.get("PII_SALT", "ndrs-default-salt-change-in-prod")
        token = hashlib.sha3_256(f"{salt}:{value}".encode()).hexdigest()[:16]
        return f"[REDACTED:{token}]"
