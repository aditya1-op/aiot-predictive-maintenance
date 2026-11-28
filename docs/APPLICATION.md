# FleetScope application guide

## Architecture

The browser serves responsive HTML/CSS and vanilla JavaScript from Flask, on the same origin. Flask loads the trusted model artifact, regenerates the reproducible synthetic assets, and computes RUL predictions using the original 30-cycle / 72-feature pipeline. Predictions are precomputed at startup for responsive replay; each uses only its current and preceding sensor readings. This is simulated replay, not live telemetry.

Eight assets are selected from the experiment's sealed test IDs. Their initial replay positions are staggered to show different wear stages. No new training or performance evaluation occurs when launching the app. The RMSE displayed is from the included experiment summary, not a new app benchmark.

SQLite stores replay positions and work orders. Transactions serialize replay updates, and a unique partial index prevents duplicate active tickets for an asset. Tickets progress open → in_progress → completed; a new ticket can then be created. The default database is `instance/fleet.db`; override with `FLEETSCOPE_DB`.

Asset states follow the original experiment thresholds: critical ≤30, watch >30 and ≤75, normal >75 predicted cycles. These are demo policy thresholds, not industrial safety limits. Predictions are clamped to 0–125 cycles, matching the experiment.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/fleet` | Fleet, tickets and model metadata |
| GET | `/api/assets/<id>` | Up to 60 cycles of RUL and sensor history |
| POST | `/api/replay/step` | Advance all assets by five cycles, capped at end |
| POST | `/api/replay/reset` | Reset replay positions; preserve tickets |
| POST | `/api/tickets` | Create `{asset_id, title, assignee}` |
| PATCH | `/api/tickets/<id>` | Advance `{status}` |
| GET | `/api/export` | Download synthetic fleet CSV snapshot |

Writes require JSON. Unknown assets/tickets return 404, invalid ticket input returns 400, and duplicate active tickets return 409. Cross-origin writes are rejected. Ticket text is rendered with DOM text nodes, never interpreted as HTML. A restrictive same-origin CSP is supplied. These protections do not replace authentication.

## Two-minute walkthrough

1. Open the application and explain the synthetic-data banner.
2. Select a critical machine. Inspect its RUL and sensor history.
3. Start replay, watch the values change, then pause.
4. Filter to critical machines or search an asset name.
5. Create an inspection ticket, assign a technician, start work and complete it.
6. Refresh the page to demonstrate persistence.
7. Export the fleet snapshot and show the model information.
8. Reset replay to demonstrate it is a reproducible simulation.

## Validation

The backend unittest suite checks inference parity with the original pipeline, replay advancement and end boundaries, ticket transitions and persistence across app instances, duplicate prevention, malformed input, origin checks, history consistency and CSV export.

A browser smoke check exercises desktop rendering, replay, ticket creation/completion, persistence after reload, an empty search result, and a 390px mobile viewport. Screenshots are in `docs/screenshots/`. Docker packaging is included but has not been executed in this development environment.

## Deployment boundary

This release is a local single-user showcase, with shared database state and no accounts. For a public editable deployment, add authentication, authorization, per-user or per-tenant isolation, rate limits, HTTPS and managed storage/backups. A portfolio screen recording is immediately shareable without exposing the writable service. Real equipment integration would additionally require ingestion adapters, device identity, measured sensor calibration and external model validation.

The application reads only the repository-owned joblib model: never load an untrusted pickle/joblib file. Keep `results/selected_model.joblib` and `results/summary.json` together when updating the experiment. Restart the application after updating artifacts.
