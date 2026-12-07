import datasets
import pandas as pd
import logging

from xtokenization.configs.langid2language import langiso32script, scriptshortner
from xtokenization.configs.filepaths import DATA_DIR

#DATA_DIR = "/scratch/general/nfs1/u1201309/xtokenization/data/unstructured/"
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_lm_dataset(dataset_name, language="en", split=None, samples=None):
    """
    Loads a dataset by name and split.

    Args:
        dataset_name (str): The name of the dataset to load.
        split (str, optional): The specific split of the dataset to load. Defaults to None.

    Returns:
        Dataset: Loaded Hugging Face dataset.
    """

    if dataset_name.lower() == "mc4":
        if split == "train":
            df = pd.read_csv(f"{DATA_DIR}/{language}_samples.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
        elif split =="validation":
            df = pd.read_csv(f"{DATA_DIR}/{language}_validation_samples.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
        elif split =="calibration":
            df = pd.read_csv(f"{DATA_DIR}/{language}_calibration_samples.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
        elif split == "test":
            df = pd.read_csv(f"{DATA_DIR}/{language}_test_samples.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
    elif dataset_name.lower() == "glot500c":
        if split == "train":
            df = pd.read_csv(f"{DATA_DIR}/glot500c/{language}_{scriptshortner[langiso32script[language]]}_{samples}samples_train.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
        elif split=="test":
            df = pd.read_csv(f"{DATA_DIR}/glot500c/{language}_{scriptshortner[langiso32script[language]]}_samples_test.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
        elif split=="validation":
            df = pd.read_csv(f"{DATA_DIR}/glot500c/{language}_{scriptshortner[langiso32script[language]]}_samples_validation.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
        elif split=="calibration":
            df = pd.read_csv(f"{DATA_DIR}/glot500c/{language}_{scriptshortner[langiso32script[language]]}_samples_calibration_{samples}.csv")
            dataset = datasets.Dataset.from_pandas(df)
            return dataset
    else:
        raise ValueError(
            "Dataset not recognized. Available options: 'mC4'.")