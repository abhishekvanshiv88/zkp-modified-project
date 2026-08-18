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
import pickle
import tracemalloc
import numpy as np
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
    proof_gen_std_ms: float = 0.0
    verify_std_ms: float = 0.0
    peak_memory_mb: float = 0.0
    communication_bytes: int = 0
    training_time_ms: float = 0.0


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

    def run(
        self,
        gradient_sizes: List[int] = None,
        training_time_ms: float = 0.0,
        trials: int = 5,
    ) -> List[BenchmarkResult]:
        """
        Benchmark ZKP proof generation & verification across gradient sizes.

        Args:
            gradient_sizes: list of parameter counts to test
            training_time_ms: measured local training time used as baseline
            trials: timed repetitions per gradient size after one warmup
        """
        if gradient_sizes is None:
            gradient_sizes = [50, 100, 500, 1000, 5000]

        prover = ZKPProver()
        verifier = ZKPVerifier()
        results = []
        if training_time_ms <= 0:
            raise ValueError("training_time_ms must be measured from local FL training")
        if trials < 2:
            raise ValueError("trials must be at least 2 for variability reporting")

        print("\n" + "=" * 60)
        print("  IoT ZKP OVERHEAD BENCHMARK")
        print("=" * 60)
        print(f"  Measured local-training baseline: {training_time_ms:.2f}ms")
        print(f"  Repeated timed trials per size: {trials}")
        print(f"  {'Params':>8}  {'Proof(ms)':>10}  {'Verify(ms)':>11}  "
              f"{'Size(B)':>8}  {'Peak(MB)':>9}  {'Overhead':>9}")
        print("-" * 60)

        for size in gradient_sizes:
            # Generate synthetic gradients (normal distribution)
            gradients = np.random.randn(size) * 0.1

            # Warm up curve/library code before collecting measurements.
            warmup_proof = prover.generate_proof(gradients, client_id=1)
            verifier.verify(warmup_proof, gradients, client_id=1)

            proof_times = []
            verify_times = []
            peak_memory = 0.0
            proof = warmup_proof
            for _ in range(trials):
                t0 = time.perf_counter()
                proof = prover.generate_proof(gradients, client_id=1)
                proof_times.append((time.perf_counter() - t0) * 1000)

                t1 = time.perf_counter()
                verification = verifier.verify(proof, gradients, client_id=1)
                verify_times.append((time.perf_counter() - t1) * 1000)
                if not verification.is_valid:
                    raise RuntimeError(f"Benchmark proof failed: {verification.reason}")

            # Trace one isolated proof run for peak allocation. Keeping this
            # outside the latency loop avoids measuring tracing overhead.
            tracemalloc.start()
            prover.generate_proof(gradients, client_id=1)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_memory = peak / 1024 / 1024

            proof_time = float(np.median(proof_times))
            verify_time = float(np.median(verify_times))
            proof_bytes = len(pickle.dumps(proof))
            communication_bytes = proof_bytes + gradients.nbytes
            overhead = proof_time / training_time_ms

            result = BenchmarkResult(
                gradient_size=size,
                proof_gen_time_ms=proof_time,
                verify_time_ms=verify_time,
                proof_size_bytes=proof_bytes,
                memory_delta_mb=peak_memory,
                overhead_ratio=overhead,
                proof_gen_std_ms=float(np.std(proof_times, ddof=1)),
                verify_std_ms=float(np.std(verify_times, ddof=1)),
                peak_memory_mb=peak_memory,
                communication_bytes=communication_bytes,
                training_time_ms=training_time_ms,
            )
            results.append(result)

            print(f"  {size:>8}  {proof_time:>10.2f}  {verify_time:>11.2f}  "
                f"{proof_bytes:>8}  {peak_memory:>9.3f}  {overhead:>8.2f}x")

        print("=" * 60)
        self._print_device_feasibility(results)
        return results

    def _print_device_feasibility(self, results: List[BenchmarkResult]):
        """Print whether ZKP is feasible for each IoT device tier."""
        print("\n  Device Feasibility Analysis:")
        print("-" * 60)

        # Use median proof time from results
        median_proof_ms = np.median([r.proof_gen_time_ms for r in results])
        median_mem_mb = np.median([r.peak_memory_mb for r in results])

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
