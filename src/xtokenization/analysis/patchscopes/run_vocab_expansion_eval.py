"""
Runs the Tokens2Words Vocabulary-exapnsion experi,emts
"""

import argparse
import os
import gc
import json
from datasets import concatenate_datasets
import logging
import pandas as pd
from tabulate import tabulate
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from accelerate import Accelerator 
from accelerate.utils import set_seed
from collections import defaultdict
from copy import deepcopy

from xtokenization.helpers.Tokens2Words.src.tokens2words.word_retriever import PatchscopesRetriever
from xtokenization.helpers.Tokens2Words.src.tokens2words.representation_translator import LinearRepresentationTranslators, ProcrustesRepresentationTranslators, MLPRepresentationTranslators
from xtokenization.helpers.Tokens2Words.src.tokens2words.vocab_modifier import DetokenizationVocabularyExpander
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.file_utils import parse_string_list_from_file
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.data_utils import extract_new_words_from_dataset, tokenize_and_prepare_dataset
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.eval_utils import count_tokens_in_dataset, eval_next_word_prediction
from xtokenization.analysis.patchscopes.process_data import load_lm_dataset



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_word_filter(args):
    """ Return a function that acts as a filter. If the word is broken into more tokens
    than the specified limit, it will be returned as invalid
    """
    def word_filter(word, token_count):
        is_valid = True
        if args.words_filter_max_n_tokens and not (token_count <= args.words_filter_max_n_tokens):
            is_valid = False
        return is_valid

    return word_filter


def prepare_new_words(args, tokenizer):
    """ Compute the list of new words not in the list of the vocabulary of the original tokenizer.
    The word list is commouted by passing filters
    """
    logger.info(f"""Preparing words from dataset: {args.words_dataset} for language {args.words_dataset_language}, split {args.words_dataset_split}""")
    _word_filter = get_word_filter(args)    # Instantiate the sub-word length filter

    # If word_list specified instead of a dataset, load from the file using the filename as 'args.words_list' and the delimiter of words 
    # in that file as 'args.words_list_delimiter'
    if args.words_list:
        new_words = parse_string_list_from_file(args.words_list, args.words_list_delimiter)
        new_words = [w for w in new_words if not tokenizer.vocab.get(w, False) and _word_filter(w, len(tokenizer.tokenize(w)))]
    elif args.words_dataset:
        new_words = list()
        # Returns a HuggingFace dataset object with the sequences 
        words_dataset = load_lm_dataset(args.words_dataset, language=args.words_dataset_language, split=args.words_dataset_split, samples=args.dataset_max_samples)
       
        # Gets all the non-vocab white-space separated words from the dataset
        new_words_from_data, new_words_from_data_freqs = extract_new_words_from_dataset(
            words_dataset, tokenizer, args.words_dataset_text_col, filter_func=_word_filter)

        # Apply word frequency filter to discard candidate words that do not occur 'args.words_filter_min_freq' times
        if args.words_filter_min_freq is not None:
            new_words_from_data = [word for word in new_words_from_data if new_words_from_data_freqs[word] >= args.words_filter_min_freq]
        if args.words_filter_numeric:
            new_words_from_data = [s for s in new_words_from_data if not any(c.isdigit() for c in s)]
        
        # Estimate new tokens rates
        topline_tokenizer = deepcopy(tokenizer)     # Creates a copy of the baseline tokenizer
        
        n_new_words = topline_tokenizer.add_tokens(new_words_from_data) #  Adds new words to the tokenizer
        # Counts how many tokens does the baseline tokenizer take to tokenize the dataset
        baseline_vocab_total_tokens, a = count_tokens_in_dataset(words_dataset, tokenizer, args.words_dataset_text_col)
        # Counts how many tokens does the updated tokenizer take to tokenize the dataset
        max_vocab_total_tokens, b = count_tokens_in_dataset(words_dataset, topline_tokenizer, args.words_dataset_text_col)
        
        logger.info(f"Baseline tokenizer - total tokens: {baseline_vocab_total_tokens}")
        logger.info(f"Topline expanded tokenizer - total tokens: {max_vocab_total_tokens} - new words: {n_new_words}")
    else:
        raise ValueError("No words dataset or list provided. Please provide a dataset/list to extract new words from.")

    # The final list of new words
    new_words += new_words_from_data

    if args.max_words is not None:
        new_words = new_words[:args.max_words]

    baseline_tokenization = {w: tokenizer.encode(w, add_special_tokens=False, return_tensors="pt")[0]
                             for w in new_words}
    
    return new_words, baseline_tokenization


def prepare_patchscopes_retriever(args, model, tokenizer):
    patchscopes_retriever = PatchscopesRetriever(
        model, 
        tokenizer,
        args.extraction_prompt,
        args.patchscopes_prompt,
        args.prompt_target,
        representation_token_idx_to_extract=args.representation_token_idx_to_extract,
        num_tokens_to_generate=args.patchscopes_generate_n_tokens,
    )

    patchscopes_results = None
    try:
        if args.patchscopes_results_cache is not None:
            patchscopes_results = pd.read_parquet(args.patchscopes_results_cache)
    except:
        pass

    return patchscopes_retriever, patchscopes_results


def prepare_translators(args, model, tokenizer):
    save_translators = True
    translators = None
    # Load the translators if already trained
    if args.translators_path:
        try:
            logger.info(f"Loading translators from {args.translators_path}...")
            translators = torch.load(args.translators_path +"/translators.pt", map_location=torch.device('cpu'), weights_only=False)
            save_translators = False
            return translators, save_translators
        except:
            logger.info(f"Could not load translators from {args.translators_path}. Please check the path and try again.")
            

    if args.translators_use_procrustes:
        translators = ProcrustesRepresentationTranslators()
        translators.fit_on_tokens(
            model, 
            tokenizer,
            prompt=args.extraction_prompt,
            prompt_target=args.prompt_target,
            translation_layers=args.translators_procrustes_layers,
            normalize=args.translators_procrustes_normalize,
            normalize_embeddings=args.translators_procrustes_normalize_embeddings,
            post_normalize_mode=args.translators_post_normalize_mode,
            batch_size=args.extraction_batch_size,
            layer_batch_size=args.translators_layer_batch_size,
            space_prefixed_only=args.translators_learn_on_space_prefixed_words_only,
            min_word_len=args.translators_fit_min_word_len,
        )
    # elif args.translators_learn_mlp:
    #     translators = MLPRepresentationTranslators()
    #     translators.fit_on_tokens(
    #         model, tokenizer,
    #         prompt=args.extraction_prompt,
    #         prompt_target=args.prompt_target,
    #         batch_size=args.extraction_batch_size,
    #     )
    # else:
    #     translators = LinearRepresentationTranslators(do_residual=args.translators_do_residual)
    #     translators.fit_on_tokens(
    #         model, tokenizer,
    #         prompt=args.extraction_prompt,
    #         prompt_target=args.prompt_target,
    #         batch_size=args.extraction_batch_size,
    #         fit_intercept=args.translators_fit_intercept,
    #         space_prefixed_only=args.translators_learn_on_space_prefixed_words_only,
    #         min_word_len=args.translators_fit_min_word_len,
    #     )

    if translators is None:
        save_translators = False

    return translators, save_translators



def main(args):
    set_seed(args.seed)
    output_dir = os.path.join(args.output_dir, args.exp_name)
    embedding_dir = os.path.join(output_dir, "embeddings/")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(args.translators_path, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(embedding_dir, exist_ok=True)

    if args.add_constituent_subwords:
        assert not args.representation_token_idx_to_extract, "Need all representation token index to extract when --add_constituent_subwords is set to True. Please set --representation_token_idx_to_extract to None."
        assert args.subword_rep_reduction_strategy in ["mean", "earliest","fwpref_mean", "fwpref_earliest"], "Invalid option for --subword_rep_reduction_strategy. Please choose from 'mean', 'earliest', 'fwpref_mean', or 'fwpref_earliest'."

    # Baseline tokenizer and an additional tokenizer which will have 
    # vocabulary added
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    logger.info("Preparing list of words to add to vocabulary...")
    # Return words that satisfy the frequency filter and are not already in the tokenizer vocabulary
    new_words, _ = prepare_new_words(args, tokenizer)
    logger.info(f"Found {len(new_words)} new words: {new_words[:100]}...")

    # dump candidate new words to file
    with open(os.path.join(output_dir, "new_words.txt"), "w") as fp:
        fp.write("\n".join(new_words))

    logger.info("Loading model...")
    mixed_precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    # Load the model that we want to expand the vocabulary of
    accelerator = Accelerator(mixed_precision=mixed_precision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, 
        torch_dtype=torch.bfloat16 if mixed_precision == "bf16" else torch.float16
        )
    model = accelerator.prepare(model)
    model.eval()

    
    logger.info("Preparing projections to embedding and lm_head spaces...")
    # Learns the translator based on all the tokens in the vocabulary
    # All vocab tokens are plugged into the prompt template that we define for patchscopes 
    # in 'args.extraction_prompt' 'and args.prompt_target'
    # translators will be of the type ProcrustesRepresentationTranslators, LinearRepresentationTranslators, etc.
    translators, save_translators = prepare_translators(args, model, tokenizer)
    os.makedirs(output_dir, exist_ok=True)
    if save_translators:
        if args.translators_path is not None:
            os.makedirs(os.path.dirname(args.translators_path), exist_ok=True)
            torch.save(translators, os.path.join(args.translators_path,f"translators.pt"))
        else:
            os.makedirs(output_dir, exist_ok=True)
            torch.save(translators, os.path.join(output_dir, f"translators.pt"))

    
    # Prepare the pathcscopes retriever for the new words 
    # Note that this just instantiates the retriever, it does not run it yet
    # patchscopes_results will be None unless cached
    logger.info("Preparing patchscopes for the new words...")
    patchscopes_retriever, patchscopes_results = prepare_patchscopes_retriever(args, model, base_tokenizer)

    # Intialize the expander
    vocab_modifier = DetokenizationVocabularyExpander(
        model, 
        tokenizer,
        patchscopes_retriever, 
        patchscopes_results,
        args.patchscopes_force_starts_with_word,
        translators,
        args.detokenization_decision_rule,
        args.detokenization_decision_rule_E,
        args.detokenization_max_valid_layer,
        add_to_core_vocab=args.add_new_words_to_core_vocab,
        add_space_before_lowercase_words=args.add_space_before_lowercase_words,
        add_space_before_all_words = args.add_space_before_all_words,
        space_token = args.space_prefix,
        batch_size=args.patchscopes_batch_size,
        add_constituent_subwords=args.add_constituent_subwords,
        min_constituent_subword_length=args.min_constituent_subword_length,
        subword_rep_reduction_strategy=args.subword_rep_reduction_strategy,
    )
    # Add words based on patchscopes retrieval 
    logger.info("Adding new words to model vocabulary...")
    model, tokenizer = vocab_modifier.add_words_to_vocab(new_words)
    logger.info(f"Added {len(vocab_modifier.new_words)} new words to the vocabulary after patchscopes.... ")
    
    # Save Tokenizer
    #torch.save(tokenizer, args.model_dir+args.exp_name+"_tokenizer.pt")
    tokenizer.save_pretrained(args.model_dir+args.exp_name+"_tokenizer.pt")

    # Update patchscopes 
    updated_patchscopes_results = vocab_modifier.get_patchscopes_results()
    if patchscopes_results is None or len(updated_patchscopes_results) > len(patchscopes_results):
        logger.info("Saving updated patchscopes cache to file...")
        patchscopes_results = updated_patchscopes_results
        if args.patchscopes_results_cache is not None:
            try:
                os.makedirs(os.path.dirname(args.patchscopes_results_cache), exist_ok=True)
                patchscopes_results.to_parquet(args.patchscopes_results_cache)
            except:
                patchscopes_results.to_parquet(
                    os.path.join(output_dir, "patchscopes_results.parquet"))
        else:
            patchscopes_results.to_parquet(
                os.path.join(output_dir, "patchscopes_results.parquet"))
    

    new_token_ids = deepcopy(vocab_modifier.new_token_ids)
    # Mapping between the new token IDs and the old token sequences they replace (e.g., 1123 -> ['13','27','83'] for "develop"-> "de", "vel", "op") 
    new_tokens_to_replaced_token_seqs = vocab_modifier.get_new_tokens_to_replaced_token_seqs_map()
    # Set of different lengths of earlier token sequences 
    seq_lens = {len(v) for v in new_tokens_to_replaced_token_seqs.values()}
    # Map length of earlier token sequences to list of older token sequences
    # (e.g., 3 -> [ ['13','27','83'], ['71','76','123'], ...])
    replaced_token_seqs_by_len = {
        curr_seq_len: [seq for seq in new_tokens_to_replaced_token_seqs.values() if len(seq) == curr_seq_len]
        for curr_seq_len in seq_lens}
    # Map new token to the first token of the original token sequence it replaces (e.g., 1123 -> 'de')
    new_token_to_original_first_token = {k: v[0] for k, v in new_tokens_to_replaced_token_seqs.items()}
    other_metrics = dict()
    other_metrics["n_new_words"] = len(vocab_modifier.new_words)
    other_metrics["patchscopes_success_rate"] = len(vocab_modifier.new_words) / (len(vocab_modifier.new_words) + len(vocab_modifier.failed_words))
    other_metrics["n_attempted_words"] = len(new_words)

    logger.info(json.dumps(other_metrics, indent=4))

    #vocab_modifier.model.save_pretrained(args.model_dir+args.exp_name+"_uncalibrated")
    # Save embedding and lm head embeddings
    torch.save(model.get_input_embeddings().state_dict(), os.path.join(embedding_dir, "input_embeddings.pt"))
    torch.save(model.get_output_embeddings().state_dict(), os.path.join(embedding_dir, "output_embeddings.pt"))

    calibrators = None
    if args.calibrate_new_entries:
        if not args.overwrite_calibration:
            calibrators = vocab_modifier.load_calibrators(save_dir=args.calibration_save_dir)
        if calibrators is None:
            logger.info("Calibrating new LM head entries...")
            calibration_dataset = load_lm_dataset(args.calibration_dataset, language=args.calibration_dataset_language, split=args.calibration_dataset_split, samples=args.calibration_num_samples)
            if args.merge_train_for_calibration:
                train_dataset = load_lm_dataset(args.words_dataset, language=args.words_dataset_language, split=args.words_dataset_split, samples=args.dataset_max_samples)
                calibration_dataset = concatenate_datasets([train_dataset, calibration_dataset])
                logger.info(f"Merged calibration dataset with training dataset for calibration. Calibration dataset samples: {len(calibration_dataset)}, Training dataset samples: {len(train_dataset)}")
                
            # Returns the model with all the calibrated and embedding and unembedding vectors
            _, calibrators = vocab_modifier.train_calibrators(
                calibration_dataset, 
                save_dir=args.calibration_save_dir, 
                overwrite_cache=args.overwrite_calibration,
                max_samples=args.calibration_max_samples, 
                lr=args.calibration_lr, 
                lr_schedule=args.calibration_lr_schedule, 
                num_epochs=args.calibration_num_epochs,
                batch_size=args.calibration_batch_size, 
                max_length=args.eval_max_length, 
                n_warmup_steps=args.calibration_n_warmup_steps, 
                clip_grad_norm=args.calibration_clip_grad_norm, 
                target_loss_weight=args.calibration_target_loss_weight, 
                subsequent_loss_weight=args.calibration_subsequent_loss_weight, 
                lora_r = args.calibration_lora_r,
                mixed_precision=mixed_precision,
                learn_gate_activation=args.calibration_learn_gate_activation,
                learn_per_token_bias=args.calibration_learn_per_token_bias,
                new_tokens_to_orig_first_map=new_token_to_original_first_token,
                soft_allow_orig_first_tokens=args.calibration_soft_allow_original_token,
                existing_tokens_for_similarity_loss=None,
                )
        else:
            logger.info(f"Loaded calibrators from: {args.calibration_save_dir}")
        
        vocab_modifier.set_calibrators(calibrators)
        model = vocab_modifier.apply_calibrators_to_new_entries()

    # if args.save_calibrated_model:
    #     logger.info("Saving the expanded model...")
    #     #torch.save(model, args.model_dir+args.exp_name)
    #     model.save_pretrained(args.model_dir+args.exp_name)

    logger.info("Done adding words! Patchscopes success rate: "
                f"{len(vocab_modifier.new_words) / (len(vocab_modifier.new_words) + len(vocab_modifier.failed_words))}")

    del patchscopes_results
    gc.collect()
    torch.cuda.empty_cache()

    # compute metrics
    eval_dataset = load_lm_dataset(args.eval_dataset, language=args.eval_dataset_language, split=args.eval_dataset_split, samples=args.dataset_max_samples)
    
    # set containers to hold metrics per word
    background_metrics = defaultdict(dict)
    target_metrics = defaultdict(dict)
    overall_metrics = defaultdict(dict)
    downstream_metrics = defaultdict(dict)

    model, tokenizer = vocab_modifier.get_model_and_tokenizer()

    # tokenize eval dataset
    lm_dataset = tokenize_and_prepare_dataset(
        eval_dataset, tokenizer, accelerator, max_length=args.eval_max_length, text_col_name=args.eval_dataset_text_col, )

    baseline_lm_dataset = tokenize_and_prepare_dataset(
        eval_dataset, base_tokenizer, accelerator, max_length=args.eval_max_length, text_col_name=args.eval_dataset_text_col, )


    baseline_vocab_total_tokens, bas_toks = count_tokens_in_dataset(eval_dataset, base_tokenizer, args.eval_dataset_text_col)
    new_vocab_total_tokens, exp_toks = count_tokens_in_dataset(eval_dataset, tokenizer, args.eval_dataset_text_col)
    logger.info(f"Baseline tokenizer - total tokens: {baseline_vocab_total_tokens}")
    logger.info(f"Expanded tokenizer - total tokens: {new_vocab_total_tokens}")
    other_metrics["total_tokens"] = {"expanded": new_vocab_total_tokens, "baseline": baseline_vocab_total_tokens}
    other_metrics["tokens_saved"] = 1 - other_metrics["total_tokens"]["expanded"] / other_metrics["total_tokens"]["baseline"]

    # for ix in range(len(bas_toks)):
    #     b_toks = bas_toks[ix]
    #     e_toks = exp_toks[ix]
    #     if b_toks < e_toks:
    #         logger.info(f"Sample baseline: {[base_tokenizer.decode([token_id]) for token_id in baseline_lm_dataset[ix]['input_ids']]}")
    #         logger.info(f"Sample extended: {[tokenizer.decode([token_id]) for token_id in lm_dataset[ix]['input_ids']]}\n\n")
    # exit()
    logger.info(json.dumps(other_metrics, indent=4))



    # compute metrics - expanded
    background_metrics["expanded"], target_metrics["expanded"], overall_metrics["expanded"] = \
        eval_next_word_prediction(
            model, tokenizer, lm_dataset, accelerator,
            batch_size=args.eval_batch_size, new_token_ids=new_token_ids,
            replaced_token_seqs_by_len=replaced_token_seqs_by_len,
            new_token_to_original_first_token=new_token_to_original_first_token,
            max_length=args.eval_max_length,
            eval_max_samples=args.eval_max_samples,
            eval_shuffle_samples=args.eval_shuffle_samples,
            drop_last=False,
            reduction="mean",
    )

    # if args.eval_downstream:
    #     downstream_log_dir = os.path.join(output_dir, "downstream_preds", "expanded") if args.save_downstream_outputs else None
    #     downstream_metrics["expanded"] = downstream_eval(model, tokenizer, limited=True, output_path=downstream_log_dir)

    # compute metrics - baseline
    model, tokenizer = vocab_modifier.undo_vocabulary_changes()
    background_metrics["baseline"], target_metrics["baseline"], overall_metrics["baseline"] = \
        eval_next_word_prediction(
            model, base_tokenizer, baseline_lm_dataset, accelerator,
            batch_size=args.eval_batch_size, new_token_ids=new_token_ids,
            replaced_token_seqs_by_len=replaced_token_seqs_by_len,
            new_token_to_original_first_token=None,
            max_length=args.eval_max_length,
            eval_max_samples=args.eval_max_samples,
            eval_shuffle_samples=args.eval_shuffle_samples,
            drop_last=False,
            reduction="mean",
        )

    # if args.eval_baseline_downstream:
    #     downstream_log_dir = os.path.join(output_dir, "downstream_preds", "baseline") if args.save_downstream_outputs else None
    #     downstream_metrics["baseline"] = downstream_eval(model, base_tokenizer, limited=True, output_path=downstream_log_dir)

    background_df = pd.DataFrame.from_dict(background_metrics)
    target_df = pd.DataFrame.from_dict(target_metrics)
    overall_df = pd.DataFrame.from_dict(overall_metrics)
    other_df = pd.DataFrame.from_dict(other_metrics)
    logger.info(f"==== Background Results ====\n{tabulate(background_df, headers='keys', tablefmt='psql')}")
    logger.info(f"==== Target Results ====\n{tabulate(target_df, headers='keys', tablefmt='psql')}")
    logger.info(f"==== Overall Results ====\n{tabulate(overall_df, headers='keys', tablefmt='psql')}")
    logger.info(f"==== Other Results ====\n{other_metrics}")

    background_df.to_json(os.path.join(output_dir, "metrics_background.json"), indent=4)
    target_df.to_json(os.path.join(output_dir, "metrics_target.json"), indent=4)
    overall_df.to_json(os.path.join(output_dir, "metrics_overall.json"), indent=4)
    other_df.to_json(os.path.join(output_dir, "metrics_other.json"), indent=4)

    if args.eval_downstream or args.eval_baseline_downstream:
        final_downstream_metrics = defaultdict(dict)
        for eval_type, eval_results in downstream_metrics.items():
            for task_name, task_results in eval_results.items():
                final_downstream_metrics[task_name][eval_type] = task_results
        with open(os.path.join(output_dir, f"metrics_downstream.json"), "w") as f:
            json.dump(final_downstream_metrics, f, indent=4, ensure_ascii=False)

    if args.eval_downstream:
        logger.info(f"==== Downstream Results - Expanded ====\n{tabulate(pd.DataFrame.from_dict(downstream_metrics['expanded']), headers='keys', tablefmt='psql')}")

    if args.eval_baseline_downstream:
        logger.info(f"==== Downstream Results - Baseline ====\n{tabulate(pd.DataFrame.from_dict(downstream_metrics['baseline']), headers='keys', tablefmt='psql')}")

    config = vars(args)
    with open(os.path.join(output_dir, f"config.json"), "w") as config_file:
        json.dump(config, config_file, indent=4)

    logger.info(f"Results saved to: {output_dir}")

    return


def none_or_int(value):
    """
    Converts a string 'None' to None, otherwise returns the value as a string.
    """
    if value == 'None':
        return None
    return value

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate vocabulary expansion.")
    # Meta arguments
    parser.add_argument("--exp_name", type=str)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--output_dir", type=str, default="output/")

    # Detokenization arguments
    parser.add_argument("--use_patchscopes", action="store_true", default=True)
    parser.add_argument("--add_new_words_to_core_vocab", action="store_true", default=False)
    parser.add_argument("--add_space_before_lowercase_words", action="store_true", default=False)
    parser.add_argument("--add_space_before_all_words", action="store_true", default=False)
    parser.add_argument("--detokenization_decision_rule", type=str, default="first_id_layer")
    parser.add_argument("--detokenization_decision_rule_E", type=str, default="first_id_layer")
    parser.add_argument("--detokenization_max_valid_layer", type=int, default=None)
    parser.add_argument("--extraction_prompt", type=str, default="X")
    parser.add_argument("--patchscopes_prompt", type=str, default="X, X, X, X,")
    parser.add_argument("--prompt_target", type=str, default="X")
    parser.add_argument("--patchscopes_results_cache", type=str, default=None)
    parser.add_argument("--patchscopes_generate_n_tokens", type=int, default=20)
    parser.add_argument("--patchscopes_max_words", type=int, default=None)
    parser.add_argument("--patchscopes_batch_size", type=int, default=64)
    parser.add_argument("--extraction_batch_size", type=int, default=128)
    parser.add_argument("--patchscopes_force_starts_with_word", action="store_true", default=False)

    # Translators Arguments
    parser.add_argument("--translators_path", type=str, default=None)
    parser.add_argument("--translators_fit_intercept", action="store_true", default=False)
    parser.add_argument("--translators_do_residual", action="store_true", default=False)
    parser.add_argument("--translators_learn_mlp", action="store_true", default=False)
    parser.add_argument("--translators_learn_linear", action="store_true", default=False)
    parser.add_argument("--translators_use_procrustes", action="store_true", default=False)
    parser.add_argument("--translators_post_normalize_mode", type=str, default=None)
    parser.add_argument("--translators_use_rms", action="store_true", default=False)
    parser.add_argument("--translators_procrustes_normalize", action="store_true", default=False)
    parser.add_argument("--translators_procrustes_normalize_embeddings", action="store_true", default=False)
    parser.add_argument("--translators_procrustes_layers", nargs="+", type=int, default=None)
    parser.add_argument("--translators_learn_on_space_prefixed_words_only", action="store_true", default=False)
    parser.add_argument("--translators_fit_min_word_len", type=int, default=None)
    parser.add_argument("--translators_layer_batch_size", type=int, default=8)

    # Calibration arguments
    parser.add_argument("--overwrite_calibration", action="store_true", default=False)
    parser.add_argument("--calibrate_new_entries", action="store_true", default=False)
    parser.add_argument("--calibrate_existing_language_tokens", type=str, default=None)
    parser.add_argument("--calibration_similarity_language_tokens", type=str, default=None)
    parser.add_argument("--calibration_save_dir", type=str, default=None)
    parser.add_argument("--calibration_dataset", type=str, default=None)
    parser.add_argument("--calibration_dataset_split", type=str, default="train")
    parser.add_argument("--calibration_dataset_language", type=str, default=None)
    parser.add_argument("--calibration_batch_size", type=int, default=4)
    parser.add_argument("--calibration_lr", type=float, default=0.0001)
    parser.add_argument("--calibration_clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--calibration_target_loss_weight", type=float, default=0.15)
    parser.add_argument("--calibration_subsequent_loss_weight", type=float, default=0.15)
    parser.add_argument("--calibration_lr_schedule", type=str, default="linear")
    parser.add_argument("--calibration_n_warmup_steps", type=float, default=0.03)
    parser.add_argument("--calibration_num_epochs", type=int, default=1)
    parser.add_argument("--calibration_max_samples", type=int, default=None)
    
    parser.add_argument("--calibration_learn_gate_activation", action="store_true", default=False)
    parser.add_argument("--calibration_learn_per_token_bias", action="store_true", default=False)
    parser.add_argument("--calibration_soft_allow_original_token", action="store_true", default=False)
    parser.add_argument("--calibration_lora_r", type=int, default=None)
    # MM added
    parser.add_argument("--save_calibrated_model", action="store_true", default=False)
    parser.add_argument("--model_dir", type=str, default="model_dir/")
    # Parse argument as 'None' or any other integer. Defaults to the last token in the sequence if -1, 
    # or the specified token index otherwise. The representations for only that token is considered for 
    # Patchscopes retrieval. 
    parser.add_argument("--representation_token_idx_to_extract", type=none_or_int, default=-1)
    parser.add_argument("--add_constituent_subwords",  action="store_true", default=False)
    parser.add_argument("--min_constituent_subword_length", type=none_or_int, default=None, help="Min number of length required for subwords to add ")
    parser.add_argument("--subword_rep_reduction_strategy", type=str, default="mean", help="Strategy to aggregate representations of subwords when add_constituent_subwords is set to True. Options are 'mean', 'earliest','fwpref_mean', or 'fwpref_earliest'")

    # Evaluation arguments
    parser.add_argument("--eval_dataset", type=str, default="glot500c")
    parser.add_argument("--eval_dataset_language", type=str, default=None)
    parser.add_argument("--eval_max_samples", type=int, default=None)
    parser.add_argument("--eval_shuffle_samples", action="store_true", default=False)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--eval_max_length", type=int, default=256)
    parser.add_argument("--eval_dataset_split", type=str, default="validation")
    parser.add_argument("--eval_dataset_text_col", type=str, default="text")
    # New eval
    parser.add_argument("--eval_downstream", action="store_true", default=False)
    parser.add_argument("--eval_baseline_downstream", action="store_true", default=False)
    parser.add_argument("--save_downstream_outputs", action="store_true", default=False)

    # Input dataset arguments
    parser.add_argument("--words_dataset", type=str, default='mC4')
    parser.add_argument("--words_dataset_language", type=str, default=None)
    parser.add_argument("--words_dataset_split", type=str, default="train")
    #parser.add_argument("--words_dataset_overlap_split", type=str, default=None)
    parser.add_argument("--words_dataset_text_col", type=str, default="text")

    parser.add_argument("--words_filter_min_freq", type=int, default=50)
    parser.add_argument("--words_filter_max_n_tokens", type=int, default=None)
    parser.add_argument("--words_filter_numeric", action="store_true", default=True)
    parser.add_argument("--words_filter_non_en", action="store_true", default=False)

    parser.add_argument("--words_list", type=str, default=None)
    parser.add_argument("--words_list_delimiter", type=str, default=None)
    parser.add_argument("--preprocess_remove_noisy_chars", action="store_true", default=True)
    parser.add_argument("--space_prefix", type=str, default="Ġ")
    parser.add_argument("--max_words", type=int, default=None)
    parser.add_argument("--dataset_max_samples", type=int, default=None)
    parser.add_argument("--calibration_num_samples", type=int, default=None, help="Calibration split number of samples")
    parser.add_argument("--merge_train_for_calibration", action="store_true", default=False, help="Whether to merge the training split of the dataset with the calibration split for training the calibrator")

    

    args = parser.parse_args()

    assert args.words_dataset is not None or args.words_list is not None, \
        "Please pass either a dataset name (--words_dataset) " \
        "or a path to a file containing a list of words (--words_list)"

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
