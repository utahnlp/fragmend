import argparse
import datasets 
import pandas as pd
import os

from src.xtokenization.configs.langid2language import langiso32language, langiso32script, scriptshortner

def parse_args(parser):
    parser.add_argument('--save_dir', type=str, default="<DATA_DIR>/eval_dataset/sib200/")
    parser.add_argument('--split',type=str, default="train", choices=["train", "validation" ,"test"])
    parser.add_argument('--file_suffix',type=str, default="samples")
    return parser


def get_samples_from_hf(args):
    """ Download samples from the mC4 dataset for a given language and save to a csv file.
    """
    for lang in langiso32language.keys():
        try:
            lang_data = datasets.load_dataset(
                "Davlan/sib200", 
                f"""{lang}_{scriptshortner[langiso32script[lang]]}""", 
                split=args['split'],
                streaming=True
            )
        except ValueError:
            print(f"Language {lang} not found in mC4 dataset.")
            continue

        lang_data_df = pd.DataFrame(list(lang_data))
        lang_data_df.to_csv(f"""{args['save_dir']}/{lang}_{args['split']}_{args['file_suffix']}.csv""", index=False)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = parse_args(parser)
    args = vars(parser.parse_args())
    os.makedirs(args["save_dir"], exist_ok=True)
    get_samples_from_hf(args)