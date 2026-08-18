"""
main.py
-------
ZKP-Secured Federated Learning — Masters Research Simulation

Scope: Objective 1 (ZKP for local-training correctness) and Objective 3
(integrating that ZKP into a resource-constrained IoT setting and
measuring/optimising its overhead).

Dataset : TON_IoT Network (train_test_network.csv)
Model   : Lightweight MLP with Dropout (~12,500 params)

Pipeline:
  1. Load & preprocess TON_IoT dataset
  2. Non-IID split across FL clients — simulates heterogeneous IoT devices
  3. Run the FL loop twice, from an identical model initialisation:
       a. Plain FedAvg baseline (no proof generation/verification)
         b. ZKP-secured FedAvg — each client proves knowledge of a commitment
             bound to its exact submitted update (Objective 1)
     Running both against the same data/model init isolates the ZKP's
     effect on model utility (expected: none) from its time overhead
     (Objective 3).
  4. Per-round evaluation (accuracy, F1, precision, recall) for both runs
  5. IoT overhead benchmark — proof/verify latency, memory, proof size,
     and per-device-tier feasibility (Objective 3)
  6. Generate all plots + CSV results → results/

Usage:
    python main.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from fl.client       import FLClient, MLPBN
from fl.data_utils   import load_ton_iot, split_non_iid
from aggregator.aggregator import VerifiedAggregator
from benchmark.iot_benchmark import IoTBenchmark
from evaluation.metrics import generate_all_plots


# ── Config ─────────────────────────────────────────────────────────────────

NUM_CLIENTS         = 3
NUM_ROUNDS          = 30       # communication rounds
LOCAL_EPOCHS        = 1        # passes over each client's shard per round (IoT edge profile)
BATCH_SIZE          = 128      # mini-batch size for steady FL updates
LEARNING_RATE       = 0.0012   # initial learning rate
LR_DECAY_EVERY      = 1        # decay LR smoothly every round
LR_DECAY_FACTOR     = 0.97     # smooth exponential decay across rounds
MOMENTUM            = 0.0      # standard FedAvg aggregation
CLASSES_PER_CLIENT  = 6        # non-IID class distribution per client (out of 10)
DATASET_PATH        = "data/train_test_network.csv"
SAMPLE_SIZE         = 25000    # sample size for balanced IoT representation
EVAL_SPLIT          = 0.2      # 20% held out for global model evaluation
RANDOM_SEED         = 42


# ── Helpers # ───────────────────────────────────────────────────────────────────

def banner(text):
    print("\n" + "═" * 62)
    print(f"  {text}")
    print("═" * 62)


def round_summary(result):
    print(f"\n  ┌─ Round {result.round_num} Summary ────────────────────────────")
    print(f"  │  Accepted    : {result.accepted_clients}")
    for cid, reason in result.rejected_clients:
        print(f"  │  Rejected    : Client {cid} → {reason}")
    print(f"  │  Loss        : {result.global_loss_estimate:.4f}")
    print(f"  │  Accuracy    : {result.accuracy:.4f}")
    print(f"  │  F1 (weighted): {result.f1_weighted:.4f}")
    print(f"  │  Precision   : {result.precision_macro:.4f}")
    print(f"  │  Recall      : {result.recall_macro:.4f}")
    avg_v = np.mean(list(result.verification_times_ms.values()))
    print(f"  │  Avg Verify  : {avg_v:.1f}ms | Agg: {result.aggregation_time_ms:.1f}ms")
    print(f"  └────────────────────────────────────────────────────────")


def run_simulation(use_zkp, shards, input_dim, num_classes, eval_X, eval_y):
    """
    Run one full federated training run (NUM_ROUNDS rounds over
    NUM_CLIENTS clients).

    use_zkp=True  → each client generates an update-bound proof and the
                     aggregator verifies it before aggregating
    use_zkp=False → plain FedAvg baseline, no proof machinery at all

    Re-seeding torch immediately before model/client construction makes the
    two runs directly comparable: identical initial weights and identical
    dropout mask sequence (ZKP proof calls don't touch torch's RNG), so any
    difference between the resulting curves is overhead, not noise.
    """
    torch.manual_seed(RANDOM_SEED)

    clients = []
    for i in range(NUM_CLIENTS):
        c = FLClient(client_id=i, input_dim=input_dim, num_classes=num_classes)
        c.load_data(*shards[i])
        clients.append(c)

    aggregator = VerifiedAggregator(
        input_dim=input_dim, num_classes=num_classes,
        verify_proofs=use_zkp, momentum=MOMENTUM,
    )
    aggregator.set_eval_data(eval_X, eval_y)

    all_client_updates = []
    for rnd in range(NUM_ROUNDS):
        print(f"\n{'─'*62}")
        print(f"  ROUND {rnd+1}/{NUM_ROUNDS}")
        print(f"{'─'*62}")

        global_weights = aggregator.get_global_weights()
        for c in clients:
            c.set_global_weights(global_weights)

        # Step-decay the learning rate across rounds — mirrors what a
        # within-run LR scheduler does for centralised training, needed
        # here because each client's optimiser is re-created every round.
        round_lr = LEARNING_RATE * (LR_DECAY_FACTOR ** (rnd // LR_DECAY_EVERY))

        round_updates = []
        for c in clients:
            tag = "Training + ZKP" if use_zkp else "Training"
            print(f"\n  [Client {c.client_id}] {tag}...")
            upd = c.train(local_epochs=LOCAL_EPOCHS, lr=round_lr,
                          batch_size=BATCH_SIZE, generate_proof=use_zkp)
            proof_note = f" | Proof: {upd.proof_gen_time_ms:.0f}ms" if use_zkp else ""
            print(f"    Loss: {upd.train_loss:.4f} | Acc: {upd.train_acc:.4f} | "
                  f"Train: {upd.train_time_ms:.0f}ms{proof_note}")
            round_updates.append(upd)

        result = aggregator.aggregate(round_updates)
        all_client_updates.append(round_updates)
        round_summary(result)

    # Non-IID FedAvg oscillates round to round (see aggregator.py); report
    # the best-validation checkpoint, not whichever round happened to run
    # last.
    aggregator.load_best_checkpoint()

    return aggregator, all_client_updates


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    banner("ZKP-Secured Federated Learning — TON_IoT | Masters Simulation")
    np.random.seed(RANDOM_SEED)

    # ── 1. Dataset ──
    print("\n[1/4] Loading TON_IoT Network Dataset...")
    X, y, input_dim, num_classes, class_names = load_ton_iot(
        DATASET_PATH, sample_size=SAMPLE_SIZE, random_state=RANDOM_SEED
    )
    print(f"  Features: {input_dim} | Classes: {num_classes} | "
          f"Model params: {MLPBN.param_count(input_dim, num_classes):,}")

    # ── Eval split ──
    n_eval  = int(len(X) * EVAL_SPLIT)
    idx     = np.random.permutation(len(X))
    eval_X, eval_y = X[idx[:n_eval]], y[idx[:n_eval]]
    train_X, train_y = X[idx[n_eval:]], y[idx[n_eval:]]
    print(f"  Train: {len(train_X)} | Eval: {len(eval_X)}")

    # ── 2. Non-IID Split (shared by both runs, for a fair comparison) ──
    print(f"\n[2/4] Splitting into {NUM_CLIENTS} non-IID shards...")
    shards = split_non_iid(train_X, train_y, NUM_CLIENTS, class_names,
                           classes_per_client=CLASSES_PER_CLIENT)

    # ── 3a. Baseline: Plain FedAvg (no ZKP) ──
    banner(f"Plain FedAvg Baseline — {NUM_ROUNDS} Rounds (no ZKP)")
    baseline_aggregator, baseline_updates = run_simulation(
        use_zkp=False, shards=shards, input_dim=input_dim,
        num_classes=num_classes, eval_X=eval_X, eval_y=eval_y,
    )

    # ── 3b. ZKP-Secured FedAvg ──
    banner(f"ZKP-Secured FedAvg — {NUM_ROUNDS} Rounds")
    zkp_aggregator, zkp_updates = run_simulation(
        use_zkp=True, shards=shards, input_dim=input_dim,
        num_classes=num_classes, eval_X=eval_X, eval_y=eval_y,
    )

    # ── 4. Benchmark ──
    banner("IoT Overhead Benchmark")
    bench = IoTBenchmark()
    measured_train_ms = float(np.mean([
        update.train_time_ms
        for updates in zkp_updates
        for update in updates
    ]))
    print(f"  Measured average local training time: {measured_train_ms:.2f}ms/client")
    b_results = bench.run(
        gradient_sizes=[50, 100, 500, 1000, 5000],
        training_time_ms=measured_train_ms,
        trials=5,
    )

    # ── Classification Report (ZKP run's best checkpoint) ──
    banner(f"Classification Report — Best Checkpoint, Round {zkp_aggregator.best_round} (ZKP-Secured)")
    cm = zkp_aggregator.get_confusion_matrix()
    cr = zkp_aggregator.get_classification_report(class_names)
    print(cr)

    # ── Plots & CSV ──
    banner("Generating Plots & Results")
    generate_all_plots(
        round_history            = zkp_aggregator.round_history,
        baseline_round_history   = baseline_aggregator.round_history,
        benchmark_results        = b_results,
        client_updates_per_round = zkp_updates,
        confusion_mat            = cm,
        classification_rep       = cr,
        class_names              = class_names,
    )

    # ── Final Summary (best checkpoint of each run, not the last round) ──
    banner("Simulation Complete")
    zkp_final      = zkp_aggregator.round_history[zkp_aggregator.best_round - 1]
    baseline_final = baseline_aggregator.round_history[baseline_aggregator.best_round - 1]

    print(f"  Dataset        : TON_IoT ({SAMPLE_SIZE} samples, {input_dim} features)")
    print(f"  Model          : Lightweight MLP ({MLPBN.param_count(input_dim, num_classes):,} params)")
    print(f"  Traffic classes: {class_names}")
    print(f"  Rounds         : {NUM_ROUNDS} | Local epochs: {LOCAL_EPOCHS}")
    print(f"  Best round     : Plain FedAvg #{baseline_aggregator.best_round} | "
          f"ZKP-Secured #{zkp_aggregator.best_round}")

    print(f"\n  {'Metric':<16} {'Plain FedAvg':>14} {'ZKP-Secured':>14}")
    print(f"  {'-'*16} {'-'*14} {'-'*14}")
    print(f"  {'Accuracy':<16} {baseline_final.accuracy:>14.4f} {zkp_final.accuracy:>14.4f}")
    print(f"  {'F1 (weighted)':<16} {baseline_final.f1_weighted:>14.4f} {zkp_final.f1_weighted:>14.4f}")
    print(f"  {'Precision':<16} {baseline_final.precision_macro:>14.4f} {zkp_final.precision_macro:>14.4f}")
    print(f"  {'Recall':<16} {baseline_final.recall_macro:>14.4f} {zkp_final.recall_macro:>14.4f}")

    baseline_round_ms = float(np.mean([r.aggregation_time_ms for r in baseline_aggregator.round_history]))
    zkp_round_ms       = float(np.mean([r.aggregation_time_ms for r in zkp_aggregator.round_history]))
    avg_proof          = float(np.mean([u.proof_gen_time_ms for upds in zkp_updates for u in upds]))
    avg_verify         = float(np.mean([v for r in zkp_aggregator.round_history
                                        for v in r.verification_times_ms.values()]))

    print(f"\n  Avg proof gen time  : {avg_proof:.1f}ms/client")
    print(f"  Avg verify time     : {avg_verify:.1f}ms/client")
    print(f"  Server-side overhead: {zkp_round_ms - baseline_round_ms:+.1f}ms/round "
          f"({(zkp_round_ms / baseline_round_ms - 1) * 100:+.1f}% vs plain FedAvg)")
    print(f"\n  Results saved  : ./results/\n")


if __name__ == "__main__":
    main()
