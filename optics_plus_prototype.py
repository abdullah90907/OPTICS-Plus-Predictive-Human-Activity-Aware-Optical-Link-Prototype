import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass

np.random.seed(42)


# =========================
# CONFIG
# =========================
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOW_SIZE = 40
NUM_SEQUENCES = 320
SEQUENCE_LENGTH = 240

STATE_NAMES = {
    0: "clear",
    1: "approaching",
    2: "blocked",
    3: "recovery",
}

MODE_NAMES = {
    0: "normal",
    1: "protected",
    2: "high_protection",
}

# Communication parameters per mode
# rate: higher is faster
# redundancy: higher is safer
COMM_MODES = {
    0: {"rate": 1.00, "redundancy": 1.00},
    1: {"rate": 0.82, "redundancy": 1.25},
    2: {"rate": 0.65, "redundancy": 1.55},
}


@dataclass
class WindowRecord:
    features: np.ndarray
    label: int


# =========================
# SIGNAL SIMULATION
# =========================
def create_state_sequence(seq_len=SEQUENCE_LENGTH):
    """
    Creates one scenario:
    clear -> approaching -> blocked -> recovery -> clear
    with random durations.
    """
    a = np.random.randint(55, 90)   # clear
    b = np.random.randint(25, 45)   # approaching
    c = np.random.randint(30, 55)   # blocked
    d = np.random.randint(25, 45)   # recovery
    e = seq_len - (a + b + c + d)   # final clear

    states = (
        [0] * a +
        [1] * b +
        [2] * c +
        [3] * d +
        [0] * max(e, 0)
    )
    return np.array(states[:seq_len])


def simulate_optical_signal(states):
    """
    Simulate received optical signal strength.
    Higher means better received optical condition.
    """
    n = len(states)
    t = np.arange(n)

    base = 0.92 + 0.02 * np.sin(2 * np.pi * t / 50.0)
    signal = base.copy()

    for i, s in enumerate(states):
        if s == 0:  # clear
            signal[i] += np.random.normal(0, 0.015)
        elif s == 1:  # approaching disturbance
            trend = 0.12 * (i / n)
            signal[i] -= 0.08 + np.random.normal(0, 0.025) + trend * 0.02
        elif s == 2:  # blocked
            signal[i] -= 0.38 + np.random.normal(0, 0.035)
        elif s == 3:  # recovery
            signal[i] -= 0.15 + np.random.normal(0, 0.02)

    signal = np.clip(signal, 0.05, 1.05)
    return signal



def extract_features(window):
    x = np.array(window)
    dx = np.diff(x)

    mean_val = np.mean(x)
    std_val = np.std(x)
    min_val = np.min(x)
    max_val = np.max(x)
    range_val = max_val - min_val
    slope = np.polyfit(np.arange(len(x)), x, 1)[0]
    energy = np.sum(x ** 2) / len(x)
    mean_abs_diff = np.mean(np.abs(dx)) if len(dx) > 0 else 0.0
    negative_jumps = np.sum(dx < -0.03) if len(dx) > 0 else 0
    positive_jumps = np.sum(dx > 0.03) if len(dx) > 0 else 0

    # frequency feature
    fft_vals = np.fft.rfft(x - np.mean(x))
    fft_power = np.abs(fft_vals) ** 2
    low_freq_power = np.sum(fft_power[1:4]) if len(fft_power) > 4 else np.sum(fft_power)

    return np.array([
        mean_val,
        std_val,
        min_val,
        max_val,
        range_val,
        slope,
        energy,
        mean_abs_diff,
        negative_jumps,
        positive_jumps,
        low_freq_power,
    ], dtype=float)


def majority_label(labels):
    counts = np.bincount(labels, minlength=4)
    return int(np.argmax(counts))


def build_dataset(num_sequences=NUM_SEQUENCES, seq_len=SEQUENCE_LENGTH, window_size=WINDOW_SIZE):
    records = []

    for _ in range(num_sequences):
        states = create_state_sequence(seq_len)
        signal = simulate_optical_signal(states)

        for start in range(0, seq_len - window_size + 1, 5):
            end = start + window_size
            window_signal = signal[start:end]
            window_states = states[start:end]

            feats = extract_features(window_signal)
            label = majority_label(window_states)
            records.append(WindowRecord(features=feats, label=label))

    X = np.array([r.features for r in records])
    y = np.array([r.label for r in records])
    return X, y


# =========================
# COMMUNICATION MODEL
# =========================
def estimate_packet_success(signal_value, mode_id):
    """
    Synthetic packet success probability.
    Better signal and stronger protection improve success.
    """
    mode = COMM_MODES[mode_id]
    base = signal_value * 0.95
    protection_gain = 0.12 * (mode["redundancy"] - 1.0)
    penalty_for_rate = 0.08 * (mode["rate"] - 0.65)

    prob = base + protection_gain - penalty_for_rate
    prob = np.clip(prob, 0.05, 0.98)
    return prob


def throughput_from_success(success_prob, mode_id):
    mode = COMM_MODES[mode_id]
    return success_prob * mode["rate"] / mode["redundancy"]


def choose_mode_from_prediction(pred_state):
    """
    Predictive controller.
    """
    if pred_state == 0:   # clear
        return 0
    if pred_state == 1:   # approaching
        return 1
    if pred_state == 2:   # blocked
        return 2
    if pred_state == 3:   # recovery
        return 1
    return 0


def run_link_simulation(signal, true_states, model, scaler, adaptive=True, window_size=WINDOW_SIZE):
    predicted_states = []
    chosen_modes = []
    packet_successes = []
    throughputs = []

    for i in range(len(signal)):
        if i < window_size:
            pred_state = 0
        else:
            window = signal[i - window_size:i]
            feats = extract_features(window).reshape(1, -1)
            feats_scaled = scaler.transform(feats)
            pred_state = int(model.predict(feats_scaled)[0])

        predicted_states.append(pred_state)

        if adaptive:
            mode_id = choose_mode_from_prediction(pred_state)
        else:
            mode_id = 0

        chosen_modes.append(mode_id)

        success_prob = estimate_packet_success(signal[i], mode_id)
        success = np.random.rand() < success_prob
        packet_successes.append(int(success))
        throughputs.append(throughput_from_success(success_prob, mode_id))

    return {
        "predicted_states": np.array(predicted_states),
        "chosen_modes": np.array(chosen_modes),
        "packet_successes": np.array(packet_successes),
        "throughputs": np.array(throughputs),
        "true_states": np.array(true_states),
        "signal": np.array(signal),
    }


# =========================
# VISUALIZATION
# =========================
def save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[STATE_NAMES[i] for i in range(4)])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=160)
    plt.close(fig)


def save_demo_plot(adaptive_result, baseline_result):
    t = np.arange(len(adaptive_result["signal"]))

    fig = plt.figure(figsize=(13, 10))

    ax1 = fig.add_subplot(4, 1, 1)
    ax1.plot(t, adaptive_result["signal"], label="received optical signal")
    ax1.set_title("Synthetic Optical Link Signal")
    ax1.set_ylabel("signal")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(4, 1, 2)
    ax2.plot(t, adaptive_result["true_states"], label="true_state")
    ax2.plot(t, adaptive_result["predicted_states"], label="predicted_state", alpha=0.8)
    ax2.set_title("True vs Predicted Link State")
    ax2.set_ylabel("state")
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels([STATE_NAMES[i] for i in [0, 1, 2, 3]])
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(4, 1, 3)
    ax3.plot(t, baseline_result["throughputs"], label="baseline")
    ax3.plot(t, adaptive_result["throughputs"], label="adaptive")
    ax3.set_title("Throughput Comparison")
    ax3.set_ylabel("throughput")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    ax4 = fig.add_subplot(4, 1, 4)
    window = 10
    baseline_success_rate = np.convolve(baseline_result["packet_successes"], np.ones(window) / window, mode="same")
    adaptive_success_rate = np.convolve(adaptive_result["packet_successes"], np.ones(window) / window, mode="same")
    ax4.plot(t, baseline_success_rate, label="baseline")
    ax4.plot(t, adaptive_success_rate, label="adaptive")
    ax4.set_title("Rolling Packet Success Rate")
    ax4.set_xlabel("time step")
    ax4.set_ylabel("success rate")
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "prototype_demo.png"), dpi=160)
    plt.close(fig)


def save_bar_chart(baseline_metrics, adaptive_metrics):
    labels = ["packet_success_rate", "avg_throughput"]
    baseline_vals = [baseline_metrics["packet_success_rate"], baseline_metrics["avg_throughput"]]
    adaptive_vals = [adaptive_metrics["packet_success_rate"], adaptive_metrics["avg_throughput"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, baseline_vals, width, label="baseline")
    ax.bar(x + width / 2, adaptive_vals, width, label="adaptive")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Baseline vs Adaptive")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison_bar_chart.png"), dpi=160)
    plt.close(fig)


# =========================
# METRICS
# =========================
def summarize_link_result(result):
    packet_success_rate = float(np.mean(result["packet_successes"]))
    avg_throughput = float(np.mean(result["throughputs"]))
    return {
        "packet_success_rate": packet_success_rate,
        "avg_throughput": avg_throughput,
    }


# =========================
# MAIN
# =========================
def main():
    print("\nBuilding synthetic dataset...")
    X, y = build_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training predictive link state classifier...")
    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    print("\n=== CLASSIFICATION REPORT ===")
    print(f"Accuracy: {acc:.4f}\n")
    print(classification_report(
        y_test,
        y_pred,
        target_names=[STATE_NAMES[i] for i in range(4)],
        digits=4
    ))

    save_confusion_matrix(y_test, y_pred)

    print("Running one demonstration scenario...")
    demo_states = create_state_sequence(SEQUENCE_LENGTH)
    demo_signal = simulate_optical_signal(demo_states)

    baseline_result = run_link_simulation(
        demo_signal,
        demo_states,
        model,
        scaler,
        adaptive=False
    )

    adaptive_result = run_link_simulation(
        demo_signal,
        demo_states,
        model,
        scaler,
        adaptive=True
    )

    baseline_metrics = summarize_link_result(baseline_result)
    adaptive_metrics = summarize_link_result(adaptive_result)

    print("\n=== COMMUNICATION RESULTS ===")
    print(f"Baseline packet success rate : {baseline_metrics['packet_success_rate']:.4f}")
    print(f"Adaptive packet success rate : {adaptive_metrics['packet_success_rate']:.4f}")
    print(f"Baseline average throughput  : {baseline_metrics['avg_throughput']:.4f}")
    print(f"Adaptive average throughput  : {adaptive_metrics['avg_throughput']:.4f}")

    improvement_success = (
        (adaptive_metrics["packet_success_rate"] - baseline_metrics["packet_success_rate"]) /
        max(baseline_metrics["packet_success_rate"], 1e-8)
    ) * 100.0

    improvement_throughput = (
        (adaptive_metrics["avg_throughput"] - baseline_metrics["avg_throughput"]) /
        max(baseline_metrics["avg_throughput"], 1e-8)
    ) * 100.0

    print(f"\nPacket success improvement   : {improvement_success:.2f}%")
    print(f"Throughput improvement       : {improvement_throughput:.2f}%")

    save_demo_plot(adaptive_result, baseline_result)
    save_bar_chart(baseline_metrics, adaptive_metrics)

    print("\nSaved files:")
    print(f"  {os.path.join(OUTPUT_DIR, 'confusion_matrix.png')}")
    print(f"  {os.path.join(OUTPUT_DIR, 'prototype_demo.png')}")
    print(f"  {os.path.join(OUTPUT_DIR, 'comparison_bar_chart.png')}")

    print("\nDone. Your software prototype is ready.")


if __name__ == "__main__":
    main()