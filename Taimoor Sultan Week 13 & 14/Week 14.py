# Week 14 - Version 2: same MLflow registry process using helper functions

from datetime import datetime
from typing import Dict, List

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

TRACKING_SERVER = "http://localhost:5000"
EXPERIMENT = "predictive-maintenance"
REGISTRY_MODEL = "PredictiveMaintenance"


def make_client() -> MlflowClient:
    mlflow.set_tracking_uri(TRACKING_SERVER)
    return MlflowClient()


def summarize_runs(run_list) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    for item in run_list:
        metrics = item.data.metrics
        params = item.data.params
        records.append(
            dict(
                run_id=item.info.run_id[:8],
                name=item.info.run_name,
                model_type=params.get("model_type", "Unknown"),
                roc_auc=metrics.get("roc_auc", 0),
                f1_score=metrics.get("f1_score", 0),
                accuracy=metrics.get("accuracy", 0),
            )
        )
    return pd.DataFrame(records)


def add_version_metadata(api_client: MlflowClient, model_name: str, model_version, run) -> None:
    metric_values = run.data.metrics
    description = " ".join(
        [
            "XGBoost model for predictive maintenance.",
            "Trained on equipment sensor data (10,000 samples).",
            f"Performance: ROC AUC: {metric_values['roc_auc']:.4f}, F1 Score: {metric_values['f1_score']:.4f}.",
            "Features: temperature, vibration, pressure, rpm, age_days.",
        ]
    )
    api_client.update_model_version(model_name, model_version, description)

    tags = [
        ("validation_status", "passed"),
        ("team", "data-science"),
        ("framework", "xgboost"),
    ]
    for tag_name, tag_value in tags:
        api_client.set_model_version_tag(model_name, model_version, tag_name, tag_value)


def promote(api_client: MlflowClient, model_name: str, model_version, stage: str) -> None:
    api_client.transition_model_version_stage(
        name=model_name,
        version=model_version,
        stage=stage,
        archive_existing_versions=True,
    )


def predict_equipment_failure(temperature, vibration, pressure, rpm, age_days):
    """Production inference wrapper for the registered predictive maintenance model."""
    model = mlflow.pyfunc.load_model(f"models:/{REGISTRY_MODEL}/Production")
    columns = ["temperature", "vibration", "pressure", "rpm", "age_days"]
    values = [[temperature, vibration, pressure, rpm, age_days]]
    prediction = model.predict(pd.DataFrame(values, columns=columns))[0]

    if prediction:
        message = "Schedule Emergency Maintenance Immediately!"
    else:
        message = "Normal Baseline Fleet Operations Management."

    return {"will_fail": bool(prediction), "recommendation": message}


client = make_client()
experiment = client.get_experiment_by_name(EXPERIMENT)
print(f"Experiment ID: {experiment.experiment_id}")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.roc_auc DESC"],
)

print("All Runs (sorted by ROC AUC):")
print(summarize_runs(runs))

best_run = runs[0]
print(f"Best model candidate: {best_run.info.run_name}")
print(f"ROC AUC: {best_run.data.metrics['roc_auc']:.4f}\n")

registered = mlflow.register_model(
    f"runs:/{best_run.info.run_id}/model",
    REGISTRY_MODEL,
)
print(f"Registered model: {registered.name} (Version {registered.version})")

version = registered.version
add_version_metadata(client, REGISTRY_MODEL, version, best_run)
print(f"Documentation and structural tags successfully appended to Version {version}!")

promote(client, REGISTRY_MODEL, version, "Staging")
print(f"Model version {version} moved to Staging stage!\n")

staging_model = mlflow.pyfunc.load_model(f"models:/{REGISTRY_MODEL}/Staging")
print("Staging model loaded successfully!")

sample = pd.DataFrame(
    [[95.0, 0.9, 135.0, 1500.0, 320]],
    columns=["temperature", "vibration", "pressure", "rpm", "age_days"],
)

staging_prediction = staging_model.predict(sample)
print("Test Prediction (Staging Model Evaluation):")
print("Input Vector: High temperature, extreme vibration, aged mechanical asset.")
print(f"Prediction: {'FAILURE LIKELY' if staging_prediction[0] == 1 else 'NORMAL OPERATION'}")
print(f"Raw Output Class Code: {staging_prediction[0]}")

promote(client, REGISTRY_MODEL, version, "Production")
print(f" Model version {version} is officially live in PRODUCTION!")

client.set_model_version_tag(
    REGISTRY_MODEL,
    version,
    "deployment_date",
    datetime.now().strftime("%Y-%m-%d"),
)

scenario_inputs = [
    {"name": "Normal Operation Baseline", "values": (70.0, 0.4, 95.0, 1500.0, 100)},
    {"name": "Medium Thermal Warning Vector", "values": (85.0, 0.6, 110.0, 1500.0, 200)},
    {"name": "High Risk Critical Fault Alert", "values": (95.0, 0.9, 135.0, 1500.0, 320)},
]

print("Executing Production Pipeline Scenarios:\n")
for scenario in scenario_inputs:
    result = predict_equipment_failure(*scenario["values"])
    print(f"Scenario: {scenario['name']:28}")
    print(f"Recommendation Result: {result['recommendation']}\n")

candidate_run = runs[1]
candidate_model = mlflow.register_model(f"runs:/{candidate_run.info.run_id}/model", REGISTRY_MODEL)
print(f"Simulated release: Registered {candidate_model.name} (Version {candidate_model.version})")

print("\n Initiating model rollback strategy protocol...")
promote(client, REGISTRY_MODEL, 1, "Production")
print("✨ Rollback operation completed successfully!")
print("The production inference gateway has rolled back to Version 1.")
