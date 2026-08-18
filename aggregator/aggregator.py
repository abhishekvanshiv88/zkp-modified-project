"""
aggregator.py
-------------
Federated Learning aggregation server (Objective 1 consumer / Objective 3
integration point).

Responsibilities:
  1. Verify each client's proof is bound to the exact submitted update
      (Objective 1) before its update is admitted to aggregation
  2. Weighted FedAvg on proof-verified updates
  3. Evaluate global model after each round (accuracy, F1, precision, recall)
  4. Track full round history — including per-client verification and
     aggregation timing — for plotting and CSV export (Objective 3 overhead
     analysis)
"""

import time
import numpy as np
import torch
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report
)

from fl.client import ClientUpdate, MLPBN
from zkp.zkp_engine import ZKPVerifier, VerificationResult


# ── Round Result ──────────────────────────────────────────────────────────────

@dataclass
class RoundResult:
    round_num:             int
    total_clients:         int
    accepted_clients:      List[int]
    rejected_clients:      List[Tuple[int, str]]
    aggregated_delta:      np.ndarray
    verification_times_ms: Dict[int, float]
    aggregation_time_ms:   float
    global_loss_estimate:  float      # Average client training loss
    val_loss:              float = 0.0 # Held-out validation loss
    # Validation evaluation metrics
    accuracy:              float = 0.0 # Held-out validation accuracy
    f1_macro:              float = 0.0
    f1_weighted:           float = 0.0
    precision_macro:       float = 0.0
    recall_macro:          float = 0.0
    avg_train_acc:         float = 0.0 # Average client training accuracy


# ── Verified Aggregator ────────────────────────────────────────────────────────

class VerifiedAggregator:
    """
    FedAvg aggregator that admits a client's update only once its update-bound
    proof (Objective 1) has been verified, then
    evaluates the resulting global model each round.
    """

    def __init__(
        self,
        input_dim:     int   = 29,
        num_classes:   int   = 10,
        verify_proofs: bool  = True,
        momentum:      float = 0.0,
    ):
        """
        verify_proofs=False runs plain FedAvg with no ZKP verification step —
        used for the "normal FL" baseline that the ZKP-secured pipeline is
        compared against.

        momentum>0 enables FedAvgM (Hsu et al., 2019): the server keeps an
        exponential moving average of the aggregated delta and applies that
        instead of the raw per-round delta. Under non-IID client splits,
        successive rounds' deltas can point in conflicting directions (each
        client pulls toward its own local class distribution); momentum
        smooths this out instead of letting the global model oscillate.
        """
        self.verifier      = ZKPVerifier()
        self.verify_proofs = verify_proofs
        self.momentum       = momentum
        self.velocity: Optional[np.ndarray] = None
        self.global_model  = MLPBN(input_dim=input_dim, num_classes=num_classes)
        self.round_history: List[RoundResult] = []
        self.round_num    = 0
        self.num_classes  = num_classes
        # Hold eval data (set once from main)
        self.eval_X: Optional[torch.Tensor] = None
        self.eval_y: Optional[torch.Tensor] = None
        # Best-checkpoint tracking: under non-IID FedAvg, per-round accuracy
        # oscillates (each round's average can be pulled toward whichever
        # client's local distribution dominated that round), so the *last*
        # round is not a reliable estimate of model quality. Reporting the
        # best validation checkpoint across rounds — standard model
        # selection practice — is what a proper evaluation reports.
        self.best_accuracy   = -1.0
        self.best_round      = -1
        self.best_state_dict = None

    def set_eval_data(self, X: np.ndarray, y: np.ndarray):
        """Provide a held-out evaluation set for global model assessment."""
        self.eval_X = torch.tensor(X, dtype=torch.float32)
        self.eval_y = torch.tensor(y, dtype=torch.long)

    def get_global_weights(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.global_model.state_dict().items()}

    def aggregate(self, client_updates: List[ClientUpdate]) -> RoundResult:
        self.round_num += 1
        t_agg = time.perf_counter()

        accepted           = []
        rejected           = []
        verification_times = {}

        # ── Step 1: ZKP Verification ──
        if self.verify_proofs:
            print(f"\n  [Aggregator] Round {self.round_num} — verifying {len(client_updates)} client proofs...")
            for update in client_updates:
                result: VerificationResult = self.verifier.verify(
                    update.proof, update.delta, update.client_id
                )
                verification_times[update.client_id] = result.verify_time_ms

                if result.is_valid:
                    accepted.append(update)
                    print(f"    ✓ Client {update.client_id} — proof VALID ({result.verify_time_ms:.1f}ms)")
                else:
                    rejected.append((update.client_id, result.reason))
                    print(f"    ✗ Client {update.client_id} — proof REJECTED: {result.reason}")
        else:
            print(f"\n  [Aggregator] Round {self.round_num} — aggregating "
                  f"{len(client_updates)} client updates (proof verification disabled)...")
            accepted            = list(client_updates)
            verification_times  = {u.client_id: 0.0 for u in client_updates}

        # ── Step 2: Weighted FedAvg over client deltas ──
        aggregated_delta = None
        total_samples    = sum(u.num_samples for u in accepted)

        if accepted:
            for update in accepted:
                weight         = update.num_samples / total_samples
                weighted_delta = update.delta * weight
                if aggregated_delta is None:
                    aggregated_delta = weighted_delta
                else:
                    aggregated_delta += weighted_delta

        # ── Step 3: Apply to global model (parameters + BatchNorm buffers) ──
        global_loss = float("inf")
        if aggregated_delta is not None:
            self._apply_delta(self._smooth(aggregated_delta))
            self._apply_bn_buffers(accepted, total_samples)
            global_loss = float(np.mean([u.train_loss for u in accepted]))

        agg_time_ms = (time.perf_counter() - t_agg) * 1000

        # ── Step 4: Evaluate global model ──
        # ── Step 4: Evaluate global model on held-out validation set ──
        metrics = self._evaluate()
        avg_train_acc = float(np.mean([u.train_acc for u in accepted])) if accepted else 0.0

        print(f"\n  [Validation] Val Loss={metrics['val_loss']:.4f} | "
              f"Val Accuracy={metrics['accuracy']:.4f} | "
              f"Val F1={metrics['f1_weighted']:.4f} | "
              f"Precision={metrics['precision']:.4f} | "
              f"Recall={metrics['recall']:.4f}")

        result = RoundResult(
            round_num=self.round_num,
            total_clients=len(client_updates),
            accepted_clients=[u.client_id for u in accepted],
            rejected_clients=rejected,
            aggregated_delta=aggregated_delta if aggregated_delta is not None else np.array([]),
            verification_times_ms=verification_times,
            aggregation_time_ms=agg_time_ms,
            global_loss_estimate=global_loss,
            val_loss=metrics["val_loss"],
            accuracy=metrics["accuracy"],
            f1_macro=metrics["f1_macro"],
            f1_weighted=metrics["f1_weighted"],
            precision_macro=metrics["precision"],
            recall_macro=metrics["recall"],
            avg_train_acc=avg_train_acc,
        )
        self.round_history.append(result)

        if metrics["accuracy"] > self.best_accuracy:
            self.best_accuracy   = metrics["accuracy"]
            self.best_round      = self.round_num
            self.best_state_dict = {k: v.clone() for k, v in self.global_model.state_dict().items()}

        return result

    def _evaluate(self) -> Dict[str, float]:
        """Evaluate global model on held-out validation set."""
        if self.eval_X is None or self.eval_y is None:
            return {"val_loss": 0.0, "accuracy": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0,
                    "precision": 0.0, "recall": 0.0}

        self.global_model.eval()
        with torch.no_grad():
            logits = self.global_model(self.eval_X)
            loss_fn = torch.nn.CrossEntropyLoss()
            val_loss = float(loss_fn(logits, self.eval_y).item())
            preds  = logits.argmax(dim=1).numpy()
            true   = self.eval_y.numpy()

        acc       = float(accuracy_score(true, preds))
        f1_mac    = float(f1_score(true, preds, average="macro",    zero_division=0))
        f1_wt     = float(f1_score(true, preds, average="weighted", zero_division=0))
        precision = float(precision_score(true, preds, average="macro", zero_division=0))
        recall    = float(recall_score(true, preds, average="macro",    zero_division=0))

        return {
            "val_loss":    val_loss,
            "accuracy":    acc,
            "f1_macro":    f1_mac,
            "f1_weighted": f1_wt,
            "precision":   precision,
            "recall":      recall,
        }

    def load_best_checkpoint(self):
        """
        Restore the global model to its best-validation-accuracy round.
        Call once after all training rounds complete, before final
        evaluation/reporting — the returned model is what should be
        reported as "the" trained model, not whatever the last round
        happened to produce.
        """
        if self.best_state_dict is not None:
            self.global_model.load_state_dict(self.best_state_dict)
            print(f"  [Aggregator] Restored best checkpoint: "
                  f"round {self.best_round} (accuracy={self.best_accuracy:.4f})")

    def get_confusion_matrix(self) -> np.ndarray:
        """Return confusion matrix on eval set after all rounds."""
        if self.eval_X is None:
            return np.array([])
        self.global_model.eval()
        with torch.no_grad():
            preds = self.global_model(self.eval_X).argmax(dim=1).numpy()
            true  = self.eval_y.numpy()
        return confusion_matrix(true, preds)

    def get_classification_report(self, class_names: List[str]) -> str:
        if self.eval_X is None:
            return ""
        self.global_model.eval()
        with torch.no_grad():
            preds = self.global_model(self.eval_X).argmax(dim=1).numpy()
            true  = self.eval_y.numpy()
        return classification_report(true, preds, target_names=class_names, zero_division=0)

    def _smooth(self, aggregated_delta: np.ndarray) -> np.ndarray:
        """FedAvgM: velocity = momentum*velocity + delta; apply velocity."""
        if self.momentum <= 0.0:
            return aggregated_delta
        if self.velocity is None:
            self.velocity = np.zeros_like(aggregated_delta)
        self.velocity = self.momentum * self.velocity + aggregated_delta
        return self.velocity

    def _apply_delta(self, flat_delta: np.ndarray):
        """
        w_global_new = w_global_old + mean_i(w_local_i - w_global_old)

        The delta already reflects each client's own local learning rate
        and epoch count, so it is added directly — no extra server-side
        learning rate is applied (that would double-discount it).
        """
        idx = 0
        with torch.no_grad():
            for param in self.global_model.parameters():
                numel        = param.numel()
                delta_slice  = flat_delta[idx: idx + numel]
                delta_tensor = torch.tensor(
                    delta_slice.reshape(param.shape), dtype=torch.float32
                )
                param += delta_tensor
                idx += numel

    def _apply_bn_buffers(self, accepted: List[ClientUpdate], total_samples: int):
        """
        Weight-average clients' post-training BatchNorm running_mean /
        running_var into the global model, the same sample-weighting used
        for the trainable parameters. Without this, the global model's BN
        buffers never move from their random-init values and eval-mode
        normalisation stays mismatched with the learned weights.
        """
        if not accepted or not accepted[0].bn_buffers:
            return
        keys = accepted[0].bn_buffers.keys()
        with torch.no_grad():
            state = self.global_model.state_dict()
            for k in keys:
                state[k] = sum(
                    (u.num_samples / total_samples) * u.bn_buffers[k]
                    for u in accepted
                )
            self.global_model.load_state_dict(state)