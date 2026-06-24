"""inference.py — MLOps Week 1 Inference Script"""
import os, argparse
import pandas as pd
import joblib
from sklearn import metrics

def run(bucket_uri, timestamp=None, data_version='v1'):
    if timestamp is None:
        with open('last_run_timestamp.txt') as f:
            timestamp = f.read().strip()

    GCS_MODEL = f'{bucket_uri}/artifacts/{timestamp}/model.joblib'
    GCS_DATA  = f'{bucket_uri}/data/{data_version}'

    print(f'Loading model  : {GCS_MODEL}')
    os.makedirs('artifacts', exist_ok=True)
    os.system(f'gsutil cp {GCS_MODEL} artifacts/model.joblib')
    model = joblib.load('artifacts/model.joblib')

    print(f'Loading eval   : {GCS_DATA}/eval.csv')
    eval_df  = pd.read_csv(f'{GCS_DATA}/eval.csv')
    FEATURES = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    X_eval   = eval_df[FEATURES]
    y_eval   = eval_df['species']

    preds  = model.predict(X_eval)
    acc    = metrics.accuracy_score(y_eval, preds)
    report = metrics.classification_report(y_eval, preds)

    print(f'\n=== Inference Results  [timestamp={timestamp}] ===')
    print(f'Accuracy : {acc:.4f}')
    print(report)
    return acc

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bucket',       default='gs://mlops-course-dulcet-bastion-452612-v4-unique')
    p.add_argument('--timestamp',    default=None)
    p.add_argument('--data_version', default='v1')
    args = p.parse_args()
    run(args.bucket, args.timestamp, args.data_version)
