import pandas as pd
import json
import os

os.makedirs('scratch', exist_ok=True)
_df = pd.read_csv('Training.csv')
_df = _df.drop(columns=[c for c in _df.columns if 'Unnamed' in c], errors='ignore')
_sym_cols = [c for c in _df.columns if c != 'prognosis']

_DISEASE_SYMPTOMS = {}
for _disease, _grp in _df.groupby('prognosis'):
    _max_vals = _grp[_sym_cols].max()
    _DISEASE_SYMPTOMS[_disease] = _max_vals[_max_vals == 1].index.tolist()

with open('scratch/dict_dump.json', 'w') as f:
    json.dump(_DISEASE_SYMPTOMS, f, indent=4)
print("Dumped dictionary successfully.")
