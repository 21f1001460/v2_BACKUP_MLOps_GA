"""train.py — MLOps Week 2, DVC-integrated Training Script"""
import os, argparse
import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics

FEATURES = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
TARGET   = 'species'

def run(train_path='data/train.csv', eval_path='data/eval.csv',
        model_dir='model', max_depth=3, iteration='?'):
    os.makedirs(model_dir, exist_ok=True)

    train_df = pd.read_csv(train_path)
    eval_df  = pd.read_csv(eval_path)

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=1)
    model.fit(train_df[FEATURES], train_df[TARGET])

    preds  = model.predict(eval_df[FEATURES])
    acc    = metrics.accuracy_score(eval_df[TARGET], preds)
    report = metrics.classification_report(eval_df[TARGET], preds)

    joblib.dump(model, os.path.join(model_dir, 'model.joblib'))
    with open(os.path.join(model_dir, 'metrics.txt'), 'w') as f:
        f.write(f'iteration  : {iteration}\n')
        f.write(f'train_rows : {len(train_df)}\n')
        f.write(f'accuracy   : {acc:.4f}\n\n')
        f.write(report)

    print(f'Accuracy: {acc:.4f}')
    return acc

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train',     default='data/train.csv')
    p.add_argument('--eval',      default='data/eval.csv')
    p.add_argument('--model_dir', default='model')
    p.add_argument('--max_depth', default=3, type=int)
    p.add_argument('--iteration', default='?')
    args = p.parse_args()
    run(args.train, args.eval, args.model_dir, args.max_depth, args.iteration)