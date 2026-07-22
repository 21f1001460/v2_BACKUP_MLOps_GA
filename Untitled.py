# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import pandas as pd, joblib

train_df = pd.read_csv('data/train.csv')
eval_df  = pd.read_csv('data/eval.csv')
model    = joblib.load('model/model.joblib')

print('=== train.csv stats ===')
print(train_df[['sepal_length','sepal_width','petal_length','petal_width']].describe())
print('\nSpecies in train:', train_df['species'].unique())

print('\n=== eval.csv stats ===')
print(eval_df[['sepal_length','sepal_width','petal_length','petal_width']].describe())
print('\nSpecies in eval:', eval_df['species'].unique())

print('\nModel classes:', model.classes_)

from sklearn.metrics import accuracy_score
FEAT = ['sepal_length','sepal_width','petal_length','petal_width']
preds = model.predict(eval_df[FEAT])
print('Accuracy:', round(accuracy_score(eval_df['species'], preds), 4))

# %%
import pandas as pd, joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

FEAT = ['sepal_length','sepal_width','petal_length','petal_width']

train_df = pd.read_csv('data/train.csv')
eval_df  = pd.read_csv('data/eval.csv')

model = DecisionTreeClassifier(max_depth=3, random_state=1)
model.fit(train_df[FEAT], train_df['species'])

preds = model.predict(eval_df[FEAT])
acc   = accuracy_score(eval_df['species'], preds)

print('Model classes :', model.classes_)
print('Accuracy      :', round(acc, 4))
print(classification_report(eval_df['species'], preds))

# Save the retrained model
joblib.dump(model, 'model/model.joblib')
with open('model/metrics.txt', 'w') as f:
    f.write('week       : 4\n')
    f.write('train_rows : ' + str(len(train_df)) + '\n')
    f.write('eval_rows  : ' + str(len(eval_df)) + '\n')
    f.write('accuracy   : ' + str(round(acc, 4)) + '\n\n')
    f.write(classification_report(eval_df['species'], preds))

print('Model retrained and saved ✅')

# %%
