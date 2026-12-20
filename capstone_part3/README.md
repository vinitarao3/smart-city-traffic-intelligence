# Part 3 | Traffic forecasting and mobility recommendations

Vinita Arikala · NUS AI, ML and Data Science

The model estimates westbound I-94 traffic volume from time and weather. No accident dataset was supplied. The classifier uses a documented proxy combining high or severe volume with severe weather or reduced visibility. It has no validated use for predicting crashes.

## Reproduce the analysis

1. Run Part 2 first. Keep ../capstone_part2/featured_traffic.csv in place. The expected input has 48,187 rows and 35 columns.
2. Open Anaconda Prompt in capstone_part3. Use the same Python environment as Jupyter. Install missing packages with the command below.

    python -m pip install numpy pandas matplotlib scikit-learn joblib lime mlflow flask notebook

3. Launch Jupyter with `jupyter notebook`. Open Part3_Machine_Learning.ipynb in this folder. Run cells in order with this folder as the working directory. The first cell loads the CSV and defines the chronological split. The supervised training cell writes four models. The neural network cell creates a fifth. Keep the same kernel for the recommendation and monitoring cells.
4. The notebook includes installation commands and a cell that writes deployment.py. Running all cells again replaces generated files, retrains the models and adds MLflow runs. Use a copy for a fresh trial. Only load trusted joblib files. Library versions can affect fitted results.
5. Review the printed HTTP 200 and 400 test results and the PASS or ALERT status. Save the notebook with its outputs visible. For a subgroup check with the saved forest, run `python check_errors.py` after placing that script here.

## Files and evidence

| Task | Files and interpretation |
|---|---|
| Supervised learning | classification_results.csv, regression_results.csv and four joblib files. Compare F1 and ROC AUC for risk, MAE and R² for volume. |
| Clustering and rules | KMeans_Model.joblib, cluster_summary.csv, traffic_clusters.png and association_rules.csv. Minimum joint support is 0.5%. |
| Neural network | Neural_Network.joblib, neural_network_results.csv, lime_results.csv and lime_explanation.png. Local R² measures explanation fidelity. |
| MLflow | mlflow.db, model_version_history.csv, mlflow_experiment_results.csv and the local model artifact directory. Run IDs link model versions to evaluations. |
| Recommendations | The notebook's recommend_travel function ranks eligible hours. Results are in travel_recommendations.csv. |
| Deployment and monitoring | deployment.py, deployment_results.csv and monitoring_results.csv. The Flask test client exercises the API locally. |
| Documentation | Final_Capstone_Report.pdf and Bias_and_Fairness_Report.pdf cover the evidence, assumptions and limits. |

The training notebook writes INFO progress messages and WARNING alerts to model_training.log and the console. Direct API execution writes deployment.log. The test client uses the notebook's logging configuration. The error check writes a separate CSV and logs counts to the console.

## Run the API locally

From this directory run `python deployment.py`. Open the following URLs in a browser.

- http://127.0.0.1:5050/predict?datetime=2018-01-02%2016:00:00 returns HTTP 200 and approximately 5,921.69 vehicles in the submitted run.
- http://127.0.0.1:5050/predict?datetime=invalid returns HTTP 400.

Stop with Ctrl+C. This endpoint retrieves historical feature rows and averages their predictions for a timestamp. It requires the featured CSV and Random_Forest_Regressor.joblib. Future dates without recorded inputs cannot be served.

## Review experiments

Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` from this folder and use the local address it displays. Select Smart_City_Traffic_Intelligence. The five version labels are manual experiment parameters. Local artifact URIs may retain the original computer path. The CSV exports and adjacent model files allow offline review. To rebuild tracking on another machine, use a fresh working copy without the original database and rerun the notebook.
