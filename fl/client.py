"""
client.py
---------
Federated Learning client simulating a resource-constrained IoT device
(Objectives 1 & 3).

Each client:
  1. Holds a local shard of data (non-IID to simulate real FL)
  2. Trains MLP-BN model for local epochs, starting from the received
     global weights
  3. Computes its update as delta = local_weights_after - global_weights
     before training (the standard FedAvg quantity — this is what actually
     gets aggregated, not a single fresh gradient)
  4. Generates a ZKP proving that delta is the genuine output of its own
     local computation (Objective 1)
  5. Sends (delta + BatchNorm running stats + proof) to the aggregator —
     never raw data

Model: MLP with BatchNorm + Dropout (~12,500 params)
  - IoT-feasible (fits Raspberry Pi 4)
  - BatchNorm improves convergence on heterogeneous non-IID data
  - Dropout prevents overfitting on small local shards

Resource accounting (wall-clock time, memory delta) is captured around
both training and proof generation so per-client overhead can be measured
against constrained-device budgets (Objective 3).
"""

import time
import psutil
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass
from typing import Optional, Dict

from zkp.zkp_engine import ZKPProver, GradientProof

# BatchNorm buffer suffixes that get FedAvg-style weighted averaging
# alongside the trainable parameters (num_batches_tracked is left alone —
# it only matters when momentum=None, which this model doesn't use).
_BN_BUFFER_SUFFIXES = ("running_mean", "running_var")


# ── Lightweight IoT MLP Model (~13,500 params) ─────────────────────────────────

class MLPBN(nn.Module):
    """
    Lightweight IoT Multi-Layer Perceptron (~13,500 params).
    Architecture: input_dim -> 96 -> 48 -> num_classes.
    Designed for resource-constrained IoT devices with Dropout (0.30)
    for robust non-IID generalization and stable convergence.
    """
    def __init__(self, input_dim: int = 86, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 96),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(48, num_classes),
        )

    def forward(self, x):
        return self.net(x)

    @staticmethod
    def param_count(input_dim: int = 86, num_classes: int = 10) -> int:
        m = MLPBN(input_dim, num_classes)
        return sum(p.numel() for p in m.parameters())


# ── Client Update ─────────────────────────────────────────────────────────────

@dataclass
class ClientUpdate:
    client_id:         int
    delta:             np.ndarray                # local_weights_after - global_weights_before
    bn_buffers:        Dict[str, torch.Tensor]    # post-training running_mean/running_var
    proof:             Optional[GradientProof]    # None when proof generation is disabled
    num_samples:       int
    train_loss:        float
    train_acc:         float
    train_time_ms:     float
    proof_gen_time_ms: float
    memory_used_mb:    float


# ── FL Client ─────────────────────────────────────────────────────────────────

class FLClient:
    """
    Simulates an IoT device in the federated learning system.
    Uses MLP-BN as the local model.
    """

    def __init__(
        self,
        client_id:    int,
        input_dim:    int  = 86,
        num_classes:  int  = 10,
    ):
        self.client_id    = client_id
        self.prover       = ZKPProver()
        self.model        = MLPBN(input_dim=input_dim, num_classes=num_classes)
        self.local_data: Optional[tuple] = None

    def load_data(self, X: np.ndarray, y: np.ndarray):
        self.local_data = (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )

    def set_global_weights(self, weights: Dict[str, torch.Tensor]):
        self.model.load_state_dict(weights)

    def train(
        self,
        local_epochs:   int   = 4,
        lr:             float = 0.001,
        batch_size:     int   = 64,
        generate_proof: bool  = True,
    ) -> ClientUpdate:
        """
        Train locally for `local_epochs` passes over the shard using
        mini-batch SGD with AdamW, then package the result as a FedAvg update.
        """
        assert self.local_data is not None, "Call load_data() first"

        X, y = self.local_data
        process    = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / 1024 / 1024

        # Snapshot the received global weights so the update can be computed
        # as the *accumulated* change from this local training run.
        params_before = [p.detach().clone() for p in self.model.parameters()]

        # ── Local Training (mini-batch AdamW) ──
        t_train   = time.perf_counter()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        n = len(y)
        total_loss, total_batches = 0.0, 0

        for _ in range(local_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                batch_idx = perm[start: start + batch_size]
                if len(batch_idx) < 2:
                    continue  # BatchNorm needs >=2 samples per batch in train mode
                optimizer.zero_grad()
                output = self.model(X[batch_idx])
                loss   = criterion(output, y[batch_idx])
                loss.backward()
                optimizer.step()
                total_loss    += loss.item()
                total_batches += 1

        avg_loss = total_loss / max(total_batches, 1)

        # ── Training Accuracy ──
        self.model.eval()
        with torch.no_grad():
            preds    = self.model(X).argmax(dim=1)
            train_acc = float((preds == y).float().mean().item())

        train_time_ms = (time.perf_counter() - t_train) * 1000

        # ── FedAvg Update: local_weights_after - global_weights_before ──
        delta_parts = [
            (p_after.detach() - p_before).numpy().flatten()
            for p_before, p_after in zip(params_before, self.model.parameters())
        ]
        delta_vector = np.concatenate(delta_parts)

        # Post-training BatchNorm running stats, forwarded so the server can
        # weight-average them into the global model the same way it does
        # for the trainable parameters.
        bn_buffers = {
            k: v.detach().clone()
            for k, v in self.model.state_dict().items()
            if k.endswith(_BN_BUFFER_SUFFIXES)
        }

        # ── Generate ZKP (proves delta_vector is genuine — Objective 1) ──
        if generate_proof:
            t_proof       = time.perf_counter()
            proof         = self.prover.generate_proof(delta_vector, self.client_id)
            proof_time_ms = (time.perf_counter() - t_proof) * 1000
        else:
            proof         = None
            proof_time_ms = 0.0

        mem_after  = process.memory_info().rss / 1024 / 1024
        mem_used   = mem_after - mem_before

        return ClientUpdate(
            client_id=self.client_id,
            delta=delta_vector,
            bn_buffers=bn_buffers,
            proof=proof,
            num_samples=len(y),
            train_loss=avg_loss,
            train_acc=train_acc,
            train_time_ms=train_time_ms,
            proof_gen_time_ms=proof_time_ms,
            memory_used_mb=mem_used,
        )