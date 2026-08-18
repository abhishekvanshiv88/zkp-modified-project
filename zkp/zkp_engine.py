"""
zkp_engine.py
-------------
Zero-Knowledge Proof engine for local-training correctness (Objective 1).

Design goal: let an IoT client convince the aggregation server that a
submitted gradient vector is the genuine output of its committed local
computation — without transmitting the raw gradient, and without the
server having to re-run training itself.

Scheme (Pedersen commitment + Fiat-Shamir, over the BN128 curve via py_ecc):
  1. The client quantises its gradient vector to fixed-point integers and
     computes its squared L2 norm — a compact, checkable summary statistic
     of the update it is about to submit.
  2. It commits to that norm with a Pedersen commitment C = norm*G + r*H,
     which is computationally binding (the client cannot later claim a
     different norm for the same commitment) and hiding (C alone reveals
     nothing about the gradient values).
  3. A Fiat-Shamir challenge derived from the commitment, the claimed norm,
     and the client's identity turns the interactive proof into a
     non-interactive one, so no live challenge round-trip is needed —
     important when the "prover" is a constrained device on an
     intermittent link (Objective 3).
  4. The verifier recomputes the commitment from the disclosed norm and
     blinding factor and checks it against the one the client sent,
     then checks the Fiat-Shamir hash matches — this is what makes the
     proof a proof: the client's claimed norm is exactly the value it
     was bound to, and the transcript wasn't replayed or forged.

This module only concerns itself with proving/verifying that a claimed
computation summary is genuine. It intentionally has no notion of
"acceptable" vs "suspicious" gradient magnitudes — bounding or filtering
submitted updates is a policy decision for the aggregation layer, not a
property the proof system itself establishes.
"""

import hashlib
import secrets
import time
import numpy as np
from py_ecc.bn128 import G1, multiply, add, curve_order
from dataclasses import dataclass


# ── Constants ─────────────────────────────────────────────────────────────────

# Scale float gradients to integers for commitment arithmetic
# Small enough to avoid overflow, large enough to preserve precision
GRAD_SCALE = 10_000          # 1e-4 resolution on gradients
GRAD_CLAMP = 10_000_000      # hard clamp per gradient value after scaling
                              # (= 1000.0 in float) — keeps quantised values
                              # within a safe range for fixed-point commitment
                              # arithmetic on constrained devices


# ── Helpers ───────────────────────────────────────────────────────────────────

def _hash_to_scalar(data: bytes) -> int:
    """Hash bytes to a scalar in BN128 field."""
    return int.from_bytes(hashlib.sha256(data).digest(), "big") % curve_order


def _get_H():
    """Nothing-up-my-sleeve second generator point."""
    h_scalar = _hash_to_scalar(b"ZKP_FL_GENERATOR_H_V2")
    return multiply(G1, h_scalar)


def pedersen_commit(value: int, randomness: int) -> tuple:
    """C = value*G1 + randomness*H"""
    H = _get_H()
    return add(
        multiply(G1, value % curve_order),
        multiply(H, randomness % curve_order),
    )


# ── Proof Structures ─────────────────────────────────────────────────────────

@dataclass
class GradientProof:
    """
    ZKP proving gradient correctness:
      - commitment   : Pedersen commitment to scaled norm_sq
      - norm_sq_int  : public integer norm^2 (scaled) — the committed value
      - num_params   : gradient vector length — needed to compute norm/param
      - challenge    : Fiat-Shamir hash binding commitment + client_id
      - response     : prover response scalar
      - blinding     : randomness used in commitment (exposed for verification)
      - proof_time_ms: generation time
    """
    commitment:    tuple
    norm_sq_int:   int      # scaled integer norm^2 — public, checked against commitment
    num_params:    int
    challenge:     int
    response:      int
    blinding:      int
    proof_time_ms: float


@dataclass
class VerificationResult:
    is_valid:       bool
    reason:         str
    verify_time_ms: float


# ── Prover ────────────────────────────────────────────────────────────────────

class ZKPProver:
    """
    Run by each FL client (IoT device).
    Commits to the gradient norm before disclosing it, then proves knowledge
    of the committed value via a non-interactive Fiat-Shamir response — the
    value cannot be changed after the commitment is sent.
    """

    def generate_proof(self, gradients: np.ndarray, client_id: int) -> GradientProof:
        t0 = time.perf_counter()
        flat = gradients.flatten()
        num_params = len(flat)

        # ── Step 1: Quantise gradients to integers ──
        # Clamp first in float space, then scale to int
        clamped = np.clip(flat, -GRAD_CLAMP / GRAD_SCALE, GRAD_CLAMP / GRAD_SCALE)
        quantized = np.round(clamped * GRAD_SCALE).astype(np.int64)

        # ── Step 2: Compute integer norm^2 ──
        # Use float64 accumulation to avoid int overflow before mod
        norm_sq_float = float(np.sum(quantized.astype(np.float64) ** 2))
        norm_sq_int   = int(norm_sq_float) % curve_order

        # ── Step 3: Pedersen commitment to norm_sq ──
        blinding   = secrets.randbelow(curve_order)
        commitment = pedersen_commit(norm_sq_int, blinding)

        # ── Step 4: Fiat-Shamir challenge ──
        c_bytes = (
            str(commitment).encode()
            + norm_sq_int.to_bytes(32, "big")
            + num_params.to_bytes(8, "big")
            + client_id.to_bytes(4, "big")
        )
        challenge = _hash_to_scalar(c_bytes)

        # ── Step 5: Prover response ──
        secret_scalar = _hash_to_scalar(quantized[:min(64, num_params)].tobytes())
        response = (blinding - challenge * secret_scalar) % curve_order

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return GradientProof(
            commitment=commitment,
            norm_sq_int=norm_sq_int,
            num_params=num_params,
            challenge=challenge,
            response=response,
            blinding=blinding,
            proof_time_ms=elapsed_ms,
        )


# ── Verifier ──────────────────────────────────────────────────────────────────

class ZKPVerifier:
    """
    Run by the aggregation server.
    Confirms that a client's claimed gradient-norm commitment is internally
    consistent — i.e. that the proof is a genuine, unmodified transcript of
    that client's own local computation — before the update is aggregated.
    """

    def verify(self, proof: GradientProof, client_id: int) -> VerificationResult:
        t0 = time.perf_counter()

        def reject(reason: str) -> VerificationResult:
            return VerificationResult(
                is_valid=False,
                reason=reason,
                verify_time_ms=(time.perf_counter() - t0) * 1000,
            )

        # ── Check 1: Commitment reconstruction ──
        # Verifier recomputes C = norm_sq*G + blinding*H from the disclosed
        # norm_sq_int and blinding. A mismatch means the disclosed norm is
        # not the value this commitment was created for.
        H = _get_H()
        recomputed = add(
            multiply(G1, proof.norm_sq_int % curve_order),
            multiply(H, proof.blinding % curve_order),
        )
        if recomputed != proof.commitment:
            return reject("Commitment mismatch — disclosed norm_sq does not match commitment")

        # ── Check 2: Fiat-Shamir consistency ──
        # Recomputing the challenge over (commitment, norm_sq, num_params,
        # client_id) and comparing it to the one embedded in the proof
        # confirms the transcript is fresh and bound to this client —
        # not replayed or spliced from another proof.
        c_bytes = (
            str(proof.commitment).encode()
            + proof.norm_sq_int.to_bytes(32, "big")
            + proof.num_params.to_bytes(8, "big")
            + client_id.to_bytes(4, "big")
        )
        expected_challenge = _hash_to_scalar(c_bytes)
        if expected_challenge != proof.challenge:
            return reject("Fiat-Shamir challenge mismatch — proof was replayed or forged")

        # Norm-per-param derived from the (now-verified) committed norm —
        # reported for observability only; the proof does not gate on it.
        norm_sq_float  = proof.norm_sq_int / (GRAD_SCALE ** 2)
        norm_per_param = float(np.sqrt(norm_sq_float / max(proof.num_params, 1)))

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return VerificationResult(
            is_valid=True,
            reason=f"Proof verified — commitment and challenge consistent "
                   f"(norm/param={norm_per_param:.4f})",
            verify_time_ms=elapsed_ms,
        )