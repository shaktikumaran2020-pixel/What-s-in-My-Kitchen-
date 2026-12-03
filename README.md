
pip install -r requirements.txt


 prepare the dataset**
*Option A – manual (easiest):* open `https://www.kaggle.com/datasets/pes12017000148/food-ingredients-and-recipe-dataset-with-images`,
sign in, click **Download**, and unzip everything into `data/raw/`.


Then run (finds the CSV and images by itself, cleans with Pandas, makes small thumbnails):
```bash
python scripts/prepare_dataset.py
```
This creates `data/recipes_clean.csv`, `data/images/` and `reports/cleaning_report.json`. Add `--skip-images` for a quick run.

**Test the code**
```bash
python -m unittest discover -s tests -v
```

**Evaluate the recommender** (saves tables to `reports/`)
```bash
python -m src.evaluate
```

**Launch the website**
```bash

py --version
py -m pip install -r requirements.txt
py -m streamlit run app.py
```
The browser opens at `http://localhost:8501`.

