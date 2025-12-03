
# Kansas Optimal Planting Dashboard – ET, Frost, and Soil Water Criteria (v8)

This is the corrected v8 package with a fixed ET-rule markdown block.

## Quick start

```bash
conda create -n ks_et_criteria_v8 python=3.11 -y
conda activate ks_et_criteria_v8
pip install -r requirements.txt

python prep_ks_et_planting_dataset.py

streamlit run app.py
```
