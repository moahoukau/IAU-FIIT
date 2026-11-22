# Inference bundle

Install requirements.txt in a compatible Python environment. Keep model.joblib, metadata.json and inference_support.py together.

Run: python inference_support.py --data-dir PATH_TO_CSV_FOLDER --output predictions.csv

Input: units.csv (comma), gateways.csv (semicolon), readings.csv (tab). failure is optional. The script normalizes formats, removes exact duplicates, joins metadata and predicts without refitting. Predictions are exploratory: metadata timing, alarm costs and prospective performance remain unverified.
