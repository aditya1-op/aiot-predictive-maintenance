# LinkedIn project entry

**Project name:** FleetScope — AIoT Predictive Maintenance Dashboard

**Description:** Built a full-stack predictive-maintenance prototype using Python, Flask, SQLite, JavaScript and scikit-learn. Integrated a saved remaining-useful-life model with a responsive dashboard for eight simulated industrial assets. Implemented sensor replay, machine-state filtering, prediction history, persistent maintenance work orders and CSV export. Reused a 30-cycle, 72-feature pipeline and added automated checks for inference consistency, replay boundaries, input validation and ticket persistence.

**Scope:** Synthetic sensor data and host-side inference; a research/application prototype, not a deployed industrial monitoring system.

**Skills:** Python · Flask · REST APIs · SQLite · JavaScript · Machine Learning · Data Visualization · Automated Testing

## Suggested post

I extended my AIoT predictive-maintenance experiment into FleetScope, a full-stack application that connects model predictions to a maintenance workflow.

The dashboard lets users explore eight simulated machines, replay their sensor histories, inspect estimated remaining useful life, and create and track inspection tickets. It also includes search, state filters, CSV export and persistent storage.

Stack: Python, Flask, SQLite, JavaScript and scikit-learn.

One design priority was keeping the experiment and application consistent: the dashboard uses the original feature-extraction pipeline and saved model, with automated checks against its predictions.

This is a synthetic-data prototype. Real sensor integration and validation on industrial assets are future steps.

Repository: https://github.com/aditya1-op/aiot-predictive-maintenance

#Python #MachineLearning #IoT #FullStackDevelopment #PredictiveMaintenance

## Media

Attach `docs/screenshots/dashboard.png`, or record the two-minute walkthrough in `docs/APPLICATION.md`. Publish the application branch/merge its pull request before describing the repository default branch as containing the new application. Do not describe it as live-deployed unless you have hosted it.
