"""
iot_benchmark.py
----------------
Simulates IoT device constraints and benchmarks ZKP overhead.

Measures and reports:
  - Proof generation time per client
  - Verification time at aggregator
  - Memory footprint during proof generation
  - Proof size (bytes)
  - Overhead ratio: ZKP time / training time
"""

import time
import sys
import pickle
import numpy as np
import psutil
import os
from dataclasses import dataclass
from typing import List

from zkp.zkp_engine import ZKPProver, ZKPVerifier, GradientProof


@dataclass
class BenchmarkResult:
    gradient_size: int          # Number of gradient parameters
    proof_gen_time_ms: float
    verify_time_ms: float
    proof_size_bytes: int
    memory_delta_mb: float
    overhead_ratio: float       # proof_time / training_time


class IoTBenchmark:
    """
    Runs ZKP benchmarks simulating resource-constrained IoT constraints.
    Tests across different gradient sizes to show scalability.
    """

    # Simulate IoT device constraint tiers
    DEVICE_TIERS = {
        "Raspberry Pi Zero (256MB)": {"max_mem_mb": 256, "cpu_speed": "slow"},
        "ESP32-S3 (512KB RAM)":      {"max_mem_mb": 0.5, "cpu_speed": "very_slow"},
        "Raspberry Pi 4 (4GB)":      {"max_mem_mb": 4096, "cpu_speed": "medium"},
        "Edge Server (16GB)":        {"max_mem_mb": 16384, "cpu_speed": "fast"},
    }

    def run(self, gradient_sizes: List[int] = None, simulated_train_ms: float = 50.0) -> List[BenchmarkResult]:
        """
        Benchmark ZKP proof generation & verification across gradient sizes.

        Args:
            gradient_sizes: list of parameter counts to test
            simulated_train_ms: simulated local training time (baseline)
        """
        if gradient_sizes is None:
            gradient_sizes = [50, 100, 500, 1000, 5000]

        prover = ZKPProver()
        verifier = ZKPVerifier()
        results = []
        process = psutil.Process(os.getpid())

        print("\n" + "=" * 60)
        print("  IoT ZKP OVERHEAD BENCHMARK")
        print("=" * 60)
        print(f"  {'Params':>8}  {'Proof(ms)':>10}  {'Verify(ms)':>11}  "
              f"{'Size(B)':>8}  {'Mem(MB)':>8}  {'Overhead':>9}")
        print("-" * 60)

        for size in gradient_sizes:
            # Generate synthetic gradients (normal distribution)
            gradients = np.random.randn(size) * 0.1

            # Memory before
            mem_before = process.memory_info().rss / 1024 / 1024

            # Proof generation
            t0 = time.perf_counter()
            proof = prover.generate_proof(gradients, client_id=1)
            proof_time = (time.perf_counter() - t0) * 1000

            # Memory after
            mem_after = process.memory_info().rss / 1024 / 1024
            mem_delta = max(0.0, mem_after - mem_before)

            # Proof size
            proof_bytes = len(pickle.dumps(proof))

            # Verification
            t1 = time.perf_counter()
            _ = verifier.verify(proof, client_id=1)
            verify_time = (time.perf_counter() - t1) * 1000

            # Overhead ratio
            overhead = proof_time / simulated_train_ms

            result = BenchmarkResult(
                gradient_size=size,
                proof_gen_time_ms=proof_time,
                verify_time_ms=verify_time,
                proof_size_bytes=proof_bytes,
                memory_delta_mb=mem_delta,
                overhead_ratio=overhead,
            )
            results.append(result)

            print(f"  {size:>8}  {proof_time:>10.2f}  {verify_time:>11.2f}  "
                  f"{proof_bytes:>8}  {mem_delta:>8.3f}  {overhead:>8.2f}x")

        print("=" * 60)
        self._print_device_feasibility(results)
        return results

    def _print_device_feasibility(self, results: List[BenchmarkResult]):
        """Print whether ZKP is feasible for each IoT device tier."""
        print("\n  Device Feasibility Analysis:")
        print("-" * 60)

        # Use median proof time from results
        median_proof_ms = np.median([r.proof_gen_time_ms for r in results])
        median_mem_mb = np.median([r.memory_delta_mb for r in results])

        for device, specs in self.DEVICE_TIERS.items():
            max_mem = specs["max_mem_mb"]
            speed_factor = {"slow": 10, "very_slow": 100, "medium": 2, "fast": 1}[
                specs["cpu_speed"]
            ]
            estimated_ms = median_proof_ms * speed_factor
            mem_ok = max_mem > median_mem_mb
            time_ok = estimated_ms < 5000  # 5 second threshold

            status = "✓ FEASIBLE" if (mem_ok and time_ok) else "✗ TOO HEAVY"
            print(f"  {device:<35} → {status}")
            print(f"    Est. proof time: {estimated_ms:.0f}ms | "
                  f"Mem needed: {median_mem_mb:.2f}MB / {max_mem}MB available")

        print()
