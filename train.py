"""train.py — MLOps Week 1 Training Script"""
import os, argparse
import pandas as pd
import joblib
from datetime import datetime
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics

def run(bucket_uri, data_version='v1', max_depth=3):
    TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
    GCS_DATA  = f'{bucket_uri}/data/{data_version}'
    GCS_OUT   = f'{bucket_uri}/artifacts/{TIMESTAMP}'

    print(f'[{TIMESTAMP}] Loading data from {GCS_DATA} ...')
    train_df = pd.read_csv(f'{GCS_DATA}/train.csv')
    eval_df  = pd.read_csv(f'{GCS_DATA}/eval.csv')

    FEATURES = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    TARGET   = 'species'
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_eval,  y_eval  = eval_df[FEATURES],  eval_df[TARGET]

    print('Training Decision Tree ...')
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=1)
    model.fit(X_train, y_train)

    preds  = model.predict(X_eval)
    acc    = metrics.accuracy_score(y_eval, preds)
    report = metrics.classification_report(y_eval, preds)
    print(f'Eval Accuracy : {acc:.4f}')
    print(report)

    # Save locally then push to GCS
    os.makedirs('artifacts', exist_ok=True)
    joblib.dump(model, 'artifacts/model.joblib')

    with open('artifacts/metrics.txt', 'w') as f:
        f.write(f'timestamp    : {TIMESTAMP}\n')
        f.write(f'data_version : {data_version}\n')
        f.write(f'accuracy     : {acc:.4f}\n\n')
        f.write(report)

    os.system(f'gsutil cp artifacts/model.joblib   {GCS_OUT}/model.joblib')
    os.system(f'gsutil cp artifacts/metrics.txt    {GCS_OUT}/metrics.txt')

    # Persist latest timestamp for inference.py
    with open('last_run_timestamp.txt', 'w') as f:
        f.write(TIMESTAMP)

    print(f'Artifacts saved to {GCS_OUT} ✅')
    return TIMESTAMP, acc

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bucket',       default='gs://mlops-course-dulcet-bastion-452612-v4-unique')
    p.add_argument('--data_version', default='v1')
    p.add_argument('--max_depth',    default=3, type=int)
    args = p.parse_args()
    run(args.bucket, args.data_version, args.max_depth)
