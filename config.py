"""Central place for paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "images"
PROCESSED_CSV = DATA_DIR / "recipes_clean.csv"
USER_DATA_JSON = DATA_DIR / "user_data.json"
REPORTS_DIR = ROOT / "reports"

APP_NAME = "What's in My Kitchen?"
TAGLINE = "Your Ingredients. Endless Possibilities."

KAGGLE_SLUG = "pes12017000148/food-ingredients-and-recipe-dataset-with-images"
RANDOM_SEED = 42
