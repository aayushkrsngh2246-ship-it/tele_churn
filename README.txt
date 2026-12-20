TELECOM CUSTOMER CHURN PREDICTION - PROJECT FILES

FILES
1. train_model.py  - Cleans the IBM Telco CSV, creates EDA charts, trains and compares
                     Logistic Regression, Decision Tree, Random Forest and XGBoost,
                     performs stratified 5-fold RandomizedSearchCV, evaluates the
                     models, creates SHAP output, and saves the best model pipeline.
2. app.py          - Streamlit web app for entering one customer's details and getting
                     a churn probability and suggested retention actions.
3. requirements.txt - Python libraries required by the project.

DATASET
Download the IBM Telco Customer Churn CSV. The standard filename is:
WA_Fn-UseC_-Telco-Customer-Churn.csv
Place it in this folder, or provide its path with --data.

SETUP (Windows)
1. Open a terminal in this folder.
2. Create and activate a virtual environment (recommended):
       py -m venv .venv
       .venv\Scripts\activate
3. Install the packages:
       python -m pip install -r requirements.txt
4. Train and evaluate the models:
       python train_model.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv
5. Start the web app:
       streamlit run app.py
6. Open the local address printed by Streamlit in your browser.

OUTPUTS
- best_churn_pipeline.joblib: the saved preprocessing + selected model pipeline
- model_metadata.json: selected model, CV results and test metrics
- outputs/: EDA plots, ROC curve, confusion matrix, SHAP summary and CSV metrics

NOTES
- The code uses a stratified 80/20 train-test split and 5-fold stratified CV.
- SMOTE is used only inside the training pipelines for Decision Tree and Random Forest.
  Logistic Regression uses class_weight='balanced'; XGBoost uses scale_pos_weight.
- The decision threshold is 0.42, following the project report.
- Exact metrics can differ from those printed in the report because they depend on
  dataset version, package versions, and the selected hyperparameters. Re-run the
  training script to obtain the metrics for your local run.
