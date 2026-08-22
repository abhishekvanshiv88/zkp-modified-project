"""Proof of knowledge for the exact quantized local model update.

The proof binds the complete submitted update to a Pedersen commitment and
uses a Schnorr proof made non-interactive with Fiat-Shamir. It proves update
integrity and knowledge of the commitment witnesses. It does not prove the
hidden training data or every optimizer step; that requires a full
verifiable-computation circuit or trusted execution environment.
"""

import hashlib
import secrets
import time
from dataclasses import dataclass

import numpy as np
from ecdsa import SECP256k1
from ecdsa.ellipticcurve import PointJacobi

curve = SECP256k1
G1 = curve.generator
curve_order = curve.order


GRAD_SCALE = 10_000
GRAD_CLAMP = 10_000_000


def _hash_to_scalar(data: bytes) -> int:
    return int.from_bytes(hashlib.sha256(data).digest(), "big") % curve_order


def _get_H():
    h_scalar = _hash_to_scalar(b"ZKP_FL_GENERATOR_H_V2")
    return h_scalar * G1


def pedersen_commit(value: int, randomness: int) -> PointJacobi:
    return (value % curve_order) * G1 + (randomness % curve_order) * _get_H()


def _quantize(update: np.ndarray) -> np.ndarray:
    flat = update.flatten()
    clamped = np.clip(flat, -GRAD_CLAMP / GRAD_SCALE, GRAD_CLAMP / GRAD_SCALE)
    return np.round(clamped * GRAD_SCALE).astype(np.int64)


def _digest(quantized: np.ndarray) -> bytes:
    return hashlib.sha256(quantized.tobytes()).digest()


def _point_bytes(point: PointJacobi) -> bytes:
    return point.to_bytes()


@dataclass
class GradientProof:
    commitment: PointJacobi
    update_digest: bytes
    num_params: int
    challenge: int
    response_digest: int
    response_blinding: int
    proof_time_ms: float


@dataclass
class VerificationResult:
    is_valid: bool
    reason: str
    verify_time_ms: float


class ZKPProver:
    """Generate an update-bound Schnorr proof on an IoT client."""

    def generate_proof(self, update: np.ndarray, client_id: int) -> GradientProof:
        started = time.perf_counter()
        quantized = _quantize(update)
        update_digest = _digest(quantized)
        message = int.from_bytes(update_digest, "big") % curve_order
        num_params = len(quantized)

        blinding = secrets.randbelow(curve_order)
        commitment = pedersen_commit(message, blinding)
        nonce_digest = secrets.randbelow(curve_order)
        nonce_blinding = secrets.randbelow(curve_order)
        transcript = (nonce_digest % curve_order) * G1 + (nonce_blinding % curve_order) * _get_H()
        challenge = _hash_to_scalar(
            _point_bytes(commitment)
            + _point_bytes(transcript)
            + update_digest
            + num_params.to_bytes(8, "big")
            + client_id.to_bytes(4, "big")
        )

        return GradientProof(
            commitment=commitment,
            update_digest=update_digest,
            num_params=num_params,
            challenge=challenge,
            response_digest=(nonce_digest + challenge * message) % curve_order,
            response_blinding=(nonce_blinding + challenge * blinding) % curve_order,
            proof_time_ms=(time.perf_counter() - started) * 1000,
        )


class ZKPVerifier:
    """Verify that a proof belongs to the exact submitted update."""

    def verify(
        self,
        proof: GradientProof,
        update: np.ndarray,
        client_id: int,
    ) -> VerificationResult:
        started = time.perf_counter()

        def reject(reason: str) -> VerificationResult:
            return VerificationResult(
                is_valid=False,
                reason=reason,
                verify_time_ms=(time.perf_counter() - started) * 1000,
            )

        quantized = _quantize(update)
        update_digest = _digest(quantized)
        if update_digest != proof.update_digest or len(quantized) != proof.num_params:
            return reject("Update digest mismatch - proof is not bound to submitted update")

        transcript = (
            (proof.response_digest % curve_order) * G1 
            + (proof.response_blinding % curve_order) * _get_H() 
            + ((-proof.challenge) % curve_order) * proof.commitment
        )
        expected_challenge = _hash_to_scalar(
            _point_bytes(proof.commitment)
            + _point_bytes(transcript)
            + proof.update_digest
            + proof.num_params.to_bytes(8, "big")
            + client_id.to_bytes(4, "big")
        )
        if expected_challenge != proof.challenge:
            return reject("Fiat-Shamir challenge mismatch - proof was forged")

        return VerificationResult(
            is_valid=True,
            reason="Proof verified - exact update digest and Schnorr equation consistent",
            verify_time_ms=(time.perf_counter() - started) * 1000,
        )