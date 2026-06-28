"""inference.py — MLOps Week 2, DVC-integrated Inference Script"""
import os, argparse
import pandas as pd
import joblib
from sklearn import metrics

FEATURES = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
TARGET   = 'species'

def run(model_path='model/model.joblib', eval_path='data/eval.csv'):
    model   = joblib.load(model_path)
    eval_df = pd.read_csv(eval_path)

    preds  = model.predict(eval_df[FEATURES])
    acc    = metrics.accuracy_score(eval_df[TARGET], preds)
    report = metrics.classification_report(eval_df[TARGET], preds)

    print(f'=== Inference Results ===')
    print(f'Eval rows : {len(eval_df)}')
    print(f'Accuracy  : {acc:.4f}')
    print(report)
    return acc

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='model/model.joblib')
    p.add_argument('--eval',  default='data/eval.csv')
    args = p.parse_args()
    run(args.model, args.eval)