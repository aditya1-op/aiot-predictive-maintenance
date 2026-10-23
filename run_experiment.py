#!/usr/bin/env python3
"""Reproducible, synthetic IIoT remaining-useful-life experiment.

No external dataset, network, proprietary machine data, or physical edge device is used.
Model selection uses validation data only. The held-out test assets are accessed
after the selected model name has been written to selection.json.
"""
from __future__ import annotations

import io
import json
import platform
import struct
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

DATA_SEED = 2026
TEST_SEED = 9001
SPLIT_SEEDS = (42, 43, 44)
WINDOW = 30
STRIDE = 5
RUL_CAP = 125
SIGNALS = (
    "temperature", "vibration", "current", "pressure", "speed", "flow",
    "torque", "acoustic", "bearing_temperature", "oil_pressure",
    "fuel_flow", "shaft_speed",
)
BASELINE = np.array([72, 2.0, 8, 8, 1450, 40, 115, 62, 58, 5.5, 15, 1500], float)
DEGRADATION_EFFECT = np.array([24, 5.0, 3.0, -2.5, -130, -6, 20, 9, 19, -1.2, 2.0, -155], float)
NOISE_SD = np.array([1.2, .22, .16, .25, 7.0, .7, 1.5, .8, .9, .10, .20, 8.0], float)
SLOPE_X = np.arange(WINDOW, dtype=float) - (WINDOW - 1) / 2
SLOPE_DENOM = float(SLOPE_X @ SLOPE_X)
SCORE_WEIGHTS = {"validation_rmse": 0.5, "latency_ms": 0.25, "size_kb": 0.25}


def generate_assets() -> dict[int, np.ndarray]:
    """Explicit generator, independently varying failure age and machine offsets."""
    rng = np.random.default_rng(DATA_SEED)
    assets = {}
    for asset_id in range(100):
        life = int(rng.integers(180, 321))
        remaining = np.arange(life - 1, -1, -1, dtype=float)
        progress = 1.0 - remaining / (life - 1)
        wear = np.clip((progress - 0.18) / 0.82, 0, 1) ** 1.55
        # Offsets, severity and load are drawn before creating sensor observations.
        offset = rng.normal(0, NOISE_SD * 2.2, size=len(SIGNALS))
        severity = float(rng.uniform(.82, 1.18))
        load = .7 * np.sin(np.arange(life) / rng.uniform(11, 18) + rng.uniform(0, 6.28))
        load += rng.normal(0, .3, life)
        load_effect = np.array([1.0, .35, .15, .25, 6, .4, .6, .5, .7, .08, .16, 5])
        signal = BASELINE + offset + severity * wear[:, None] * DEGRADATION_EFFECT
        signal += load[:, None] * load_effect
        signal += rng.normal(0, NOISE_SD, size=(life, len(SIGNALS)))
        assets[asset_id] = signal.astype(np.float32)
    return assets


def features(window: np.ndarray) -> np.ndarray:
    # Six descriptors per sensor, including a least-squares time slope.
    return np.stack((window[-1], window.mean(axis=0), window.std(axis=0),
                     window.max(axis=0), window.min(axis=0),
                     (SLOPE_X @ window) / SLOPE_DENOM), axis=1).reshape(-1)


def make_windows(assets):
    engineered, raw, targets, groups, cycles = [], [], [], [], []
    for asset_id, signal in assets.items():
        life = len(signal)
        for end in range(WINDOW, life + 1, STRIDE):
            w = signal[end - WINDOW:end]
            engineered.append(features(w))
            raw.append(w.reshape(-1))
            targets.append(min(life - end, RUL_CAP))
            groups.append(asset_id)
            cycles.append(end)
    return (np.asarray(engineered, dtype=np.float32),
            np.asarray(raw, dtype=np.float32), np.asarray(targets, dtype=float),
            np.asarray(groups), np.asarray(cycles))


def models():
    # Fixed hyperparameters, specified before any validation or test result.
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Decision Tree": DecisionTreeRegressor(max_depth=9, min_samples_leaf=8, random_state=1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=140, max_depth=3,
                                                        learning_rate=.07, min_samples_leaf=8, random_state=1),
        "Random Forest": RandomForestRegressor(n_estimators=80, max_depth=13,
                                                 min_samples_leaf=4, n_jobs=1, random_state=1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=15,
                                                                learning_rate=.07, l2_regularization=.1,
                                                                random_state=1),
    }


def model_bytes(model) -> int:
    stream = io.BytesIO()
    joblib.dump(model, stream, compress=0)
    return len(stream.getvalue())


def pipeline_latency_ms(model, raw_windows: np.ndarray, n: int = 50) -> float:
    """Median of one-window feature-extraction plus predict calls on this CPU."""
    samples = raw_windows[: min(n, len(raw_windows))]
    if len(samples) == 0:
        raise ValueError("No timing windows")
    for w in samples[:5]:
        model.predict(features(w.reshape(WINDOW, len(SIGNALS)))[None, :])
    elapsed = []
    for w in samples:
        t0 = time.perf_counter_ns()
        model.predict(features(w.reshape(WINDOW, len(SIGNALS)))[None, :])
        elapsed.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.median(elapsed))


def regression(y, pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}


def state(y):
    return np.where(y <= 30, 2, np.where(y <= 75, 1, 0))


def score_models(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    for seed in SPLIT_SEEDS:
        at = rows.seed == seed
        for col in SCORE_WEIGHTS:
            vals = rows.loc[at, col]
            scale = vals.max() - vals.min()
            rows.loc[at, col + "_normalized"] = (vals - vals.min()) / scale if scale else 0.0
    rows["validation_resource_score"] = sum(
        weight * rows[col + "_normalized"] for col, weight in SCORE_WEIGHTS.items()
    )
    return rows


def save_event_example():
    # 4-byte float RUL, 1-byte state, 3 padding, 8-byte UTC timestamp,
    # 4-byte asset ID, 4-byte metadata bitfield = exactly 24 payload bytes.
    message = struct.pack("<fB3xQII", 42.0, 1, 1790000000, 42, 0)
    assert len(message) == 24
    (OUT / "example_event.bin").write_bytes(message)


def make_plots(summary, validation, test, assets, selected):
    plt.rcParams.update({"font.size": 9, "figure.dpi": 160, "savefig.dpi": 180})
    colors = ["#0f547d", "#27a1a3", "#e59436", "#666b86", "#a13c5a"]
    names = list(models())
    means = validation.groupby("model", sort=False).agg(
        rmse=("validation_rmse", "mean"), latency=("latency_ms", "mean"),
        size=("size_kb", "mean"), score=("validation_resource_score", "mean")
    ).loc[names]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(names, means.rmse, color=colors)
    ax.set(ylabel="Validation RMSE (cycles)", title="Model comparison on validation assets")
    ax.set_ylim(0, float(means.rmse.max()) + 3.0)
    ax.tick_params(axis="x", rotation=18)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    fig.tight_layout(); fig.savefig(FIG / "validation_models.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for k, name in enumerate(names):
        x = means.loc[name]
        ax.scatter(x["size"], x["latency"], s=75, color=colors[k], label=name)
    ax.set(xscale="log", xlabel="Serialized model size (KB, log scale)",
           ylabel="Median feature + inference time (ms)", title="Local resource measurements")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "resource_tradeoff.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    b = ax.bar(["Raw sensor window", "Binary event"], [1440, 24], color=[colors[0], colors[1]])
    ax.bar_label(b, labels=["1,440 B", "24 B"], padding=3)
    ax.set(ylabel="Application payload bytes per inference window", ylim=(0, 1600),
           title="Equal-frequency analytical payload comparison")
    fig.tight_layout(); fig.savefig(FIG / "payload.png"); plt.close(fig)

    ids = test["test_ids"]
    aid = int(ids[0])
    signal = assets[aid]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for k in (0, 1, 2):
        ax.plot(np.arange(1, len(signal)+1), signal[:, k], label=SIGNALS[k])
    ax.set(xlabel="Cycle", ylabel="Simulated signal (native units)",
           title=f"Example unseen asset {aid} (held-out test set)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "sensor_trajectories.png"); plt.close(fig)

    actual = test["actual"]
    pred = test["predicted"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(actual, pred, s=10, alpha=.45, color=colors[0])
    ax.plot([0, RUL_CAP], [0, RUL_CAP], "k--", lw=1)
    ax.set(xlabel="True capped RUL (cycles)", ylabel="Predicted RUL (cycles)",
           title=f"Held-out test assets: {selected}")
    fig.tight_layout(); fig.savefig(FIG / "test_rul_scatter.png"); plt.close(fig)

    cm = np.asarray(test["state_confusion"])
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    labels = ["Normal", "Warning", "Maintenance"]
    ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted state", ylabel="True state", title="Held-out state decisions")
    fig.tight_layout(); fig.savefig(FIG / "state_confusion.png"); plt.close(fig)

    # Architecture is a schematic of the software experiment and analytical cloud scenario.
    fig, ax = plt.subplots(figsize=(8.5, 2.4))
    ax.axis("off")
    steps = ["Simulated\n12-signal assets", "30-cycle window\n72 causal features",
             f"Local RUL model\n{selected}", "Threshold state\nand local decision",
             "24-byte event\ncloud assumption"]
    for j, label in enumerate(steps):
        x = .02 + .2*j
        ax.text(x+.08, .52, label, ha="center", va="center", transform=ax.transAxes,
                fontsize=8, bbox=dict(boxstyle="round,pad=.45", fc="#e7f3f6", ec="#0f547d"))
        if j<4: ax.annotate("", xy=(x+.192,.52), xytext=(x+.17,.52), xycoords="axes fraction",
                             arrowprops=dict(arrowstyle="->", color="#233747"))
    ax.text(.5, .07, "Python simulation; no sensor node or network deployed", ha="center",
            transform=ax.transAxes, fontsize=8)
    fig.savefig(FIG / "architecture.png", bbox_inches="tight"); plt.close(fig)


def main():
    start = time.perf_counter()
    assets = generate_assets()
    X, raw, y, groups, cycles = make_windows(assets)
    assert X.shape[1] == 72 and raw.shape[1] == 360
    # One sealed outer test set remains absent from ALL training and validation folds.
    test_ids = np.random.default_rng(TEST_SEED).permutation(100)[:15]
    dev_ids = np.setdiff1d(np.arange(100), test_ids)
    te = np.isin(groups, test_ids)
    assert len(dev_ids) == 85 and len(test_ids) == 15
    records, raw_validation = [], []
    for seed in SPLIT_SEEDS:
        ids = np.random.default_rng(seed).permutation(dev_ids)
        tr_ids, va_ids = ids[:70], ids[70:]
        tr, va = (np.isin(groups, part) for part in (tr_ids, va_ids))
        assert not (set(groups[tr]) & set(groups[va]))
        assert not (set(groups[tr]) & set(groups[te]))
        assert not (set(groups[va]) & set(groups[te]))
        for name, model in models().items():
            model.fit(X[tr], y[tr])
            pred = model.predict(X[va])
            val = regression(y[va], pred)
            latency = pipeline_latency_ms(model, raw[va])
            size = model_bytes(model) / 1024
            records.append({"seed": seed, "model": name, "validation_rmse": val["rmse"],
                            "validation_mae": val["mae"], "validation_r2": val["r2"],
                            "latency_ms": latency, "size_kb": size,
                            "train_windows": int(tr.sum()), "validation_windows": int(va.sum()),
                            "test_windows": int(te.sum())})
        raw_model = models()["HistGradientBoosting"]
        raw_model.fit(raw[tr], y[tr])
        raw_validation.append({"seed":seed, "representation":"raw_360",
                               "validation_rmse":regression(y[va],raw_model.predict(raw[va]))["rmse"]})
        print(f"Fitted and validated five models for seed {seed}", flush=True)

    validation = score_models(pd.DataFrame(records))
    validation.to_csv(OUT / "validation_models_per_seed.csv", index=False)
    ranking = validation.groupby("model").agg(validation_score_mean=("validation_resource_score","mean"),
        validation_rmse_mean=("validation_rmse","mean"), validation_rmse_sd=("validation_rmse","std"),
        validation_mae_mean=("validation_mae","mean"), validation_r2_mean=("validation_r2","mean"),
        latency_ms_mean=("latency_ms","mean"), size_kb_mean=("size_kb","mean")
    ).sort_values("validation_score_mean")
    ranking.to_csv(OUT / "validation_model_summary.csv")
    selected = str(ranking.index[0])
    selection = {"selected_model": selected, "criterion": "mean across three per-seed validation-only resource scores",
                 "weights": SCORE_WEIGHTS, "sealed_test_seed": TEST_SEED, "sealed_test_asset_ids":test_ids.tolist(),
                 "selected_before_any_test_predictions": True}
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2))
    print("Selection frozen from validation:", selected, flush=True)

    # Refit on all 85 development assets, then use the sealed test set once.
    dev = ~te
    model = models()[selected]
    model.fit(X[dev], y[dev])
    pred = np.clip(model.predict(X[te]), 0, RUL_CAP)
    metrics = regression(y[te], pred)
    truth, pred_state = state(y[te]), state(pred)
    cm = confusion_matrix(truth, pred_state, labels=[0,1,2])
    test_row = {"selected_model": selected, **metrics,
                "state_accuracy": float(np.mean(truth==pred_state)),
                "state_macro_f1": float(f1_score(truth,pred_state,average="macro",zero_division=0)),
                "maintenance_recall": float(recall_score(truth==2,pred_state==2,zero_division=0)),
                "n_test_windows": int(te.sum()), "n_test_assets": 15,
                "final_model_size_kb":model_bytes(model)/1024}
    pd.DataFrame([test_row]).to_csv(OUT / "selected_model_test.csv",index=False)
    pd.DataFrame({"asset_id": groups[te], "cycle": cycles[te],
                  "true_rul": y[te], "predicted_rul": pred}).to_csv(OUT / "test_predictions.csv",index=False)
    joblib.dump(model, OUT / "selected_model.joblib")
    test = {"actual":y[te],"predicted":pred,"test_ids":test_ids,"state_confusion":cm.tolist()}

    # Predeclared feature-representation ablation on the same sealed set.
    raw_rows = []
    for rep, train_input, test_input in (("raw_360",raw,raw), ("features_72",X,X)):
        ab_model = models()["HistGradientBoosting"]
        ab_model.fit(train_input[dev],y[dev])
        ab_pred = np.clip(ab_model.predict(test_input[te]),0,RUL_CAP)
        validation_rmse = (float(np.mean([r["validation_rmse"] for r in raw_validation]))
                           if rep == "raw_360" else
                           float(validation.loc[validation.model=="HistGradientBoosting","validation_rmse"].mean()))
        raw_rows.append({"representation":rep,"validation_rmse_mean":validation_rmse,
                         "test_rmse":regression(y[te],ab_pred)["rmse"],
                         "test_mae":regression(y[te],ab_pred)["mae"],
                         "model_size_kb":model_bytes(ab_model)/1024})
    pd.DataFrame(raw_rows).to_csv(OUT / "raw_window_ablation.csv",index=False)
    ablation = {r["representation"]:r for r in raw_rows}
    print(f"Evaluated sealed test assets once: RMSE {metrics['rmse']:.3f}",flush=True)
    payload = {"window":WINDOW,"signals":len(SIGNALS),"bytes_per_float32":4,
               "raw_bytes":1440,"event_bytes":24,"reduction_pct":100*(1-24/1440),
               "uplink_mbps":1,"raw_payload_ms":11.52,"event_payload_ms":.192,
               "saving_payload_ms":11.328,"assumption":"one message per window; payload only"}
    save_event_example()
    metadata = {"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                "scikit_learn":sklearn.__version__,"matplotlib":matplotlib.__version__,
                "cpu":platform.processor() or platform.uname().processor or "see host system",
                "os":platform.platform(),"data_seed":DATA_SEED,"test_seed":TEST_SEED,
                "validation_split_seeds":SPLIT_SEEDS,
                "window_cycles":WINDOW,"stride_cycles":STRIDE,"rul_cap":RUL_CAP,
                "num_assets":len(assets),"num_windows":len(y),"signals":SIGNALS,
                "latency_protocol":"median of 50 one-window feature plus predict calls after 5 warmups",
                "wall_seconds":time.perf_counter()-start}
    summary = {"selection":selection,"test":test_row,
               "validation_ranking":ranking.reset_index().to_dict(orient="records"),
               "ablation":ablation,"communication":payload,"environment":metadata,
               "test_state_confusion":cm.tolist()}
    (OUT / "summary.json").write_text(json.dumps(summary,indent=2))
    make_plots(summary,validation,test,assets,selected)
    print(json.dumps({"selected":selected,"test":test_row,
                      "validation_scores":ranking.validation_score_mean.to_dict(),
                      "ablation":ablation,"seconds":round(time.perf_counter()-start,1)},indent=2),flush=True)


if __name__ == "__main__":
    main()
