# FragMend 

## Installation
Supported Python Version: 3.13+<br>
To get started with the project, follow the steps mentioned below:
1. Clone the repository to your local working directory.
  ```console
  git clone https://github.com/utahnlp/fragmend.git
  ```
2. Enter the project directory. Create a new virtual environment and activate it.
  ```console
  cd fragmend
  python -m venv <venv_name>
  source activate <venv_name>/bin/activate
  ```
3. Install the project package and requirements
  ```console
  pip install -e .
  ```
4. Check installation
  ```console
  python -c "import xtokenization"
  ```

## Set Up Config File
Open the filepath config file (`src/xtokenization/configs/filepaths.py`) and set the `RESULTS_DATA_HOME` variable to the directory where you want your data, models, and results to be saved.


## Prepare Glot-500c Data
We use fixed-size subsets of the Glot-500c corpus for each language. Prepare the training, tuning, validation and test sets for the unstructured corpus.
```console
  cd src/xtokenization/utils/
  sh download_glot500c.sh
```

## Vocabulary Expansion Experiments
All interpretability-dependent vocabulary expansion scripts are provided under the `src/xtokenization/analysis/patchscopes/experiment_scripts/`. Set the parameters per your experimental setting and directory according to the ones set in the config file (`src/xtokenization/configs/filepaths.py`). Once set, run:
```console
  cd src/xtokenization/analysis/patchscopes/experiment_scripts/
  sh run_*.sh
```

To run the experimetns corresponding to BPE-expanded models, set the parameters per your experimental setting and directory according to the ones set in the config file (`src/xtokenization/configs/filepaths.py`). Once set, run:
```console
  cd src/xtokenization/analysis/bpe/
  sh run_bpe_expansion_exp.sh
```

## Models
All vocabulary expanded models mentioned in our work are provided at [https://huggingface.co/buckets/caffeine96/fragmend](https://huggingface.co/buckets/caffeine96/fragmend)

### Loading Models 
Here's how to load an expanded model for any experiment:
```python
from xtokenization.evaluation.model_utils import load_model_tokenizer

EXPERIMENT_FOLDER="<PATH_TO_EXP_FOLDER>"

model, tokenizer = load_model_tokenizer(
                        model_name_or_path = "Qwen/Qwen3-30B-A3B-Instruct-2507", # HF Base Config
                        tokenizer_path=EXPERIMENT_FOLDER/models/<exp_prefix>_tokenizer.pt/,
                        intialization_path=EXPERIMENT_FOLDER/embeddings/, 
                        embedding_calibrator_path=EXPERIMENT_FOLDER/calibrators/embedding_calibrator.pt, 
                        lm_calibrator_path=EXPERIMENT_FOLDER/calibrators/lm_head_calibrator.pt, 
                        num_new_words= # NUM_NEW_WORDS_ADDED_IN_VOCAB, Can be found in EXPERIMENT_FOLDER/metrics_other.json under "n_new_words" -> "expanded" 
                        )
```


## Questions?
Please feel free to report an issue if you find any bugs. For quickest reply, email at maitrey.mehta@utah.edu.

## To-Do
[x] BPE-based experiments
[ ] Evaluation scripts
[x] Model Loading Scripts





---
## Cite Us
```bibtex
@inproceedings{
mehta2026defragmenting,
title={Defragmenting Language Models: An Interpretability-based Approach for Vocabulary Expansion},
author={Maitrey Mehta and Nishant Subramani and Zhichao Xu and Ashim Gupta and Vivek Srikumar},
booktitle={Third Conference on Language Modeling},
year={2026},
url={https://openreview.net/forum?id=L51eBqvjLb}
}
```
