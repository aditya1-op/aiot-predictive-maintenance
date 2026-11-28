# FleetScope — AIoT Predictive Maintenance Application

A full-stack showcase built around the synthetic remaining-useful-life experiment below. **Python / Flask · SQLite · JavaScript · scikit-learn**.

![FleetScope dashboard](docs/screenshots/dashboard.png)

## Run the application

Python 3.12 is recommended. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r web/requirements.txt
python -m web.app
```

Open **http://127.0.0.1:8000**. The included model is loaded at startup; no training or API key is needed.

- Explore eight held-out simulated machines, with temperature and vibration signals.
- Step or play the sensor replay and inspect the last 60 cycles of model predictions.
- Search and filter the fleet by normal, watch or critical state.
- Create inspection tickets; move them through open → in progress → completed.
- Persist replay positions and tickets in SQLite across restarts.
- Export a CSV snapshot with the model artifact fingerprint and synthetic-data label.

**Scope:** a local, single-workspace demonstration. Sensor readings are synthetic, inference runs on the host CPU, and there are no connected industrial devices. The app has no authentication or tenant isolation; do not expose its editable shared workspace publicly as a production service. RUL is estimated in cycles, not hours. Reset only rewinds replay; it preserves tickets. Completing a ticket does not reset machine degradation.

See [application architecture, API and demo walkthrough](docs/APPLICATION.md) and [LinkedIn project description](docs/LINKEDIN.md).

### Tests

```bash
python -m unittest discover -s tests -v
```

### Optional Docker launch

```bash
docker build -t fleetscope .
docker run --rm -p 127.0.0.1:8000:8000 -v fleetscope-data:/app/instance fleetscope
```

The image uses Gunicorn. The volume preserves tickets and replay positions. Docker packaging is supplied; see the application guide for validation scope.

---

# Resource-Efficient Edge-AI for Predictive Maintenance

A reproducible **synthetic Industrial IoT (IIoT) predictive-maintenance experiment**. The project generates simulated machine-condition signals, extracts window-based features, compares regression models, and evaluates remaining useful life (RUL) predictions alongside local CPU timing and saved-model size.

> **Scope:** This repository contains a Python simulation. It does not include firmware for a microcontroller, real sensor readings, a deployed edge device, or a live cloud/network connection. The sensor trajectories and results are synthetic; hardware deployment and real-world validation remain future work.

## Highlights

- Generates data for 100 simulated assets with 12 condition signals per cycle.
- Extracts 72 features from each 30-cycle window.
- Compares Ridge Regression, Decision Tree, Gradient Boosting, Random Forest, and HistGradientBoosting.
- Keeps complete assets together when splitting training, validation, and test data.
- Selects the model using validation error, measured local CPU latency, and serialized model size before evaluating the sealed test assets.
- Saves metrics, predictions, figures, model artifacts, and an example 24-byte event payload.

## Report

- [Read the conference paper (PDF)](paper/AIoT_IEEE_Conference.pdf)
- LaTeX source: [`AIoT_IEEE_Conference.tex`](AIoT_IEEE_Conference.tex)

## Results from the included run

| Measure | Result | Notes |
|---|---:|---|
| Selected model | Gradient Boosting | Chosen using the predefined validation resource score |
| Held-out assets | 15 | Assets kept out of model selection and fitting |
| Held-out windows | 646 | Window-level observations |
| Test RMSE | 14.03 cycles | Synthetic capped RUL target |
| Test MAE | 9.33 cycles | Synthetic capped RUL target |
| Test R² | 0.887 | One held-out group from the synthetic generator |
| Mean validation feature + prediction latency | 0.142 ms | Measured on the execution CPU, not an embedded board |
| Payload comparison | 1,440 B → 24 B | Equal-frequency application-payload calculation; not a network measurement |

Results may vary with software and hardware versions. These results should not be interpreted as validation on real industrial assets or as microcontroller timing.

### Generated figures

**Simulated workflow**

![Simulated workflow](results/figures/architecture.png)

**Validation model comparison**

![Validation model comparison](results/figures/validation_models.png)

**Resource trade-off**

![Resource trade-off](results/figures/resource_tradeoff.png)

## Run the experiment

Use Python 3.12 and install the pinned dependencies in a virtual environment.

```bash
python -m venv .venv
```

Activate the environment:

- **Windows:** `.venv\Scripts\activate`
- **Linux/macOS:** `source .venv/bin/activate`

Then install dependencies and run:

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

The script regenerates the experiment outputs under `results/`. It does not need a downloaded dataset; the data generator is included in the source.

## Repository map

```text
.
├── README.md
├── requirements.txt
├── run_experiment.py
├── AIoT_IEEE_Conference.tex
├── IEEEtran.cls
├── paper/
│   └── AIoT_IEEE_Conference.pdf
└── results/
    ├── figures/
    ├── summary.json
    ├── selection.json
    ├── validation_model_summary.csv
    ├── validation_models_per_seed.csv
    ├── selected_model_test.csv
    ├── test_predictions.csv
    ├── raw_window_ablation.csv
    ├── selected_model.joblib
    └── example_event.bin
```

## Limitations and next steps

- Sensor values and failure lifetimes are generated synthetically, not collected from working machinery.
- The measured latency is from a general-purpose CPU; it does not establish performance on an ESP32, Raspberry Pi, or other edge device.
- The payload comparison excludes protocol headers, retransmissions, network delay, and energy use.
- A useful next step is to validate the method on an external RUL dataset and benchmark a clearly specified edge target.

## Reproducibility

The generator, split seeds, model settings, scoring procedure, and outputs are included for inspection. See `results/summary.json` and the CSV files for the details behind the reported run.
