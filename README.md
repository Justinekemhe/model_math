# Mathematics Performance ML (Tanzania)

End-to-end pipeline to:
1) Identify key factors (via feature importance and model comparison)  
2) Train and evaluate several ML models  
3) Save the best model  
4) Serve predictions via FastAPI

## Files
- `train.py`: CLI training script.
- `serve.py`: minimal FastAPI server for inference.
- `artifacts/`: output directory for the model and reports.
- `requirements.txt`: dependencies.

## Install
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Train
```bash
python train.py --data /path/to/your_dataset.csv --target math_score --id-cols student_id school_code
```
If your target is categorical (e.g., "pass"/"fail"), the script will detect classification automatically.

Other useful flags:
```bash
--test-size 0.2
--random-state 42
--output-dir artifacts
--no-xgb     # if you can't install XGBoost
```

Outputs:
- `artifacts/model.joblib` – full preprocessing+model pipeline
- `artifacts/report.json` – detailed metrics and best model
- `artifacts/report.txt` – human-readable summary

## Serve (after training)
```bash
uvicorn serve:app --host 0.0.0.0 --port 8000
```

### Example request
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample.json
```

Where `sample.json`:
```json
{
  "instances": [
    {"gender": "F", "school_type": "public", "study_hours": 2.5, "parent_education":"secondary", "attendance_rate": 0.92}
  ]
}
```

## Notes
- The script handles numeric/categorical features automatically.
- For **key factors**, check `artifacts/report.txt` for "Top features" (works best with tree-based models).
- For regression, target could be a test score like `math_score`. For classification, target could be `passed_math` (Yes/No).

## Mapping to your study objectives
- **Objective i (identify key factors)**: Use `artifacts/report.txt` "Top features" and the full JSON to see which variables drive predictions.
- **Objective ii (develop models)**: The script trains multiple algorithms with cross-validation and tuned hyperparameters.
- **Objective iii (evaluate)**: The holdout test metrics in `report.json`/`report.txt` quantify accuracy (classification) or RMSE/R^2 (regression).
- **Objective iv (deploy)**: Use `serve.py` to expose the best model as an API.
