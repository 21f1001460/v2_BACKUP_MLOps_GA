"""inference_feast.py — Week 3: online inference via Feast feature store."""
import os, argparse
import pandas as pd
import joblib
import feast

FEATURES   = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
FEAST_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feature_repo')

def run(iris_ids, model_path='model/model.joblib'):
    fs    = feast.FeatureStore(repo_path=FEAST_REPO)
    model = joblib.load(model_path)

    resp = fs.get_online_features(
        features=[
            'iris_features:sepal_length',
            'iris_features:sepal_width',
            'iris_features:petal_length',
            'iris_features:petal_width',
            'iris_features:species',
        ],
        entity_rows=[{'iris_id': iid} for iid in iris_ids],
    )
    df = pd.DataFrame.from_dict(resp.to_dict())
    df['predicted_species'] = model.predict(df[FEATURES])
    print("=== Feast Online Inference ===")
    print(df[['iris_id', 'species', 'predicted_species']].to_string())
    return df

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ids',   nargs='+', type=int, default=[1001, 1002, 1003])
    p.add_argument('--model', default='model/model.joblib')
    args = p.parse_args()
    run(args.ids, args.model)