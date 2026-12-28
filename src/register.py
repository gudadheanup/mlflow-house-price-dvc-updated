# ---- Step 8: Register the best run and promote it only if it beats @champion ----
import os
 
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_squared_error
 
EXPERIMENT = "house_price_prediction"
MODEL_NAME = "house-price-model"
TARGET = "median_house_value"
 
# The MLflow server; the Airflow DAG sets MLFLOW_TRACKING_URI to reach your laptop
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
client = MlflowClient()
 
# ---- Every model is compared on the same validation data ----
validation = pd.read_csv("data/processed/validation.csv")
X_val, y_val = validation.drop(columns=[TARGET]), validation[TARGET]
 
 
def val_rmse(model_uri):
    # Load a model and score it on the validation data
    model = mlflow.pyfunc.load_model(model_uri)
    return np.sqrt(mean_squared_error(y_val, model.predict(X_val)))
 
 
# ---- The best run of the experiment that actually has a loadable model ----
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    order_by=["metrics.val_rmse ASC"],
)

best_run = None
model_id = None
new_rmse = None

for _, row in runs.iterrows():
    run = client.get_run(row["run_id"])
    if not run.outputs or not run.outputs.model_outputs:
        continue
    candidate_id = run.outputs.model_outputs[0].model_id
    try:
        new_rmse = val_rmse(f"models:/{candidate_id}")
        best_run = run
        model_id = candidate_id
        break
    except MlflowException as e:
        print(f"Skipping {run.info.run_name} ({candidate_id}): {e}")

if best_run is None:
    raise RuntimeError(f"No loadable models found in experiment '{EXPERIMENT}'")

print(f"Best run: {best_run.info.run_name}  val RMSE: {new_rmse:,.0f}")
 
# ---- Is there a champion already? ----
try:
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
except MlflowException:
    champion = None
 
if champion is None:
    # First time: the best run becomes version 1 and @champion
    version = mlflow.register_model(f"models:/{model_id}", MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"No champion yet: registered version {version} as @champion")
else:
    champion_rmse = val_rmse(f"models:/{MODEL_NAME}@champion")
    print(f"@champion is version {champion.version}  val RMSE: {champion_rmse:,.0f}")
    if new_rmse < champion_rmse:
        # Better: register it, move @champion to it, keep the old one as @previous
        version = mlflow.register_model(f"models:/{model_id}", MODEL_NAME).version
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        client.set_registered_model_alias(MODEL_NAME, "previous", champion.version)
        print(f"Promoted version {version} to @champion (version {champion.version} is now @previous)")
    else:
        print("Champion stays: the best new run is not better")
