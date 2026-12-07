import argparse
from accelerate.utils import set_seed
from copy import deepcopy
from collections import defaultdict
from datasets import concatenate_datasets
import logging
import os
import gc
import json
import pandas as pd
from tabulate import tabulate
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from accelerate import Accelerator 

from xtokenization.configs.langid2language import langiso32script, scriptshortner
from xtokenization.configs.filepaths import DATA_DIR
from xtokenization.analysis.patchscopes.run_vocab_expansion_eval import prepare_new_words, prepare_patchscopes_retriever, none_or_int 
from xtokenization.helpers.Tokens2Words.src.tokens2words.vocab_modifier import DetokenizationVocabularyExpander
from xtokenization.analysis.patchscopes.process_data import load_lm_dataset
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.data_utils import tokenize_and_prepare_dataset
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.eval_utils import count_tokens_in_dataset, eval_next_word_prediction
from xtokenization.helpers.focus.src.deepfocus import FOCUS
logger = logging.getLogger(__name__)


def main(args):
    set_seed(args.seed)
    assert sum([args.rep_pasting, args.random_emb, args.subword_emb, args.random_emb_norm, args.focus_emb]) == 1, "Please choose only one method for new embeddings: rep_pasting, random_emb or subword_emb"
    output_dir = os.path.join(args.output_dir, args.exp_name)
    embedding_dir = os.path.join(output_dir, "embeddings/")
    os.makedirs(output_dir, exist_ok=True)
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

    logger.info("Preparing patchscopes for the new words...")
    patchscopes_retriever, patchscopes_results = prepare_patchscopes_retriever(args, model, base_tokenizer)

    # Intialize the expander
    vocab_modifier = DetokenizationVocabularyExpander(
        model=model, 
        tokenizer=tokenizer,
        patchscopes_retriever=patchscopes_retriever, 
        patchscopes_results=patchscopes_results,
        patchscopes_force_starts_with_word=args.patchscopes_force_starts_with_word,
        translators=None,
        detokenization_decision_rule=args.detokenization_decision_rule,
        detokenization_decision_rule_E=args.detokenization_decision_rule_E,
        max_valid_layer=args.detokenization_max_valid_layer,
        add_to_core_vocab=args.add_new_words_to_core_vocab,
        add_space_before_lowercase_words=args.add_space_before_lowercase_words,
        add_space_before_all_words = args.add_space_before_all_words,
        space_token = args.space_prefix,
        batch_size=args.patchscopes_batch_size,
        rep_pasting=args.rep_pasting,
        random_emb=args.random_emb,
        subword_emb=args.subword_emb,
        random_emb_norm=args.random_emb_norm,
        focus_emb=args.focus_emb,
        add_constituent_subwords=args.add_constituent_subwords,
        min_constituent_subword_length=args.min_constituent_subword_length,
        subword_rep_reduction_strategy=args.subword_rep_reduction_strategy,
    )

    if args.focus_emb:
        # Copy weights from base modelbase_model_emb_weights
        # base_model_emb_weights = model.get_input_embeddings().weight
        base_model_emb_weights = vocab_modifier.model.get_input_embeddings().weight.clone()
        base_model_lm_head_weights = vocab_modifier.model.get_output_embeddings().weight.clone()

    # Add words based on patchscopes retrieval 
    logger.info("Adding new words to model vocabulary...")
    model, tokenizer = vocab_modifier.add_words_to_vocab(new_words)
    logger.info(f"Added {len(vocab_modifier.new_words)} new words to the vocabulary after patchscopes.... ")
    

    if args.focus_emb:
        print(f"Base tokenizer vocab size: {len(base_tokenizer)}")
        print(f"New tokenizer vocab size: {len(tokenizer)}")
        print(f"Embedding weight shape before FOCUS: {vocab_modifier.model.get_input_embeddings().weight[:len(base_tokenizer)].data.shape}")
        print(f"LM head weight shape before FOCUS: {vocab_modifier.model.get_output_embeddings().weight[:len(base_tokenizer)].data.shape}")
        
        train_data_file_name = f"{DATA_DIR}/{args.words_dataset}/{args.words_dataset_language}_{scriptshortner[langiso32script[args.words_dataset_language]]}_{args.dataset_max_samples}samples_train.csv"
        emb_target_embeddings = FOCUS(
            source_embeddings = base_model_emb_weights[:len(base_tokenizer)],
            source_tokenizer = base_tokenizer,
            target_tokenizer = tokenizer,
            target_training_data_path=train_data_file_name,
            device=vocab_modifier.model.get_input_embeddings().weight.data.device,
            fasttext_model_min_count=0,
            seed=args.seed,
        )
        vocab_modifier.model.get_input_embeddings().weight.data[len(base_tokenizer):] = emb_target_embeddings[len(base_tokenizer):].type(vocab_modifier.model.get_input_embeddings().weight.data.dtype)
        lm_head_target_embeddings = FOCUS(
            source_embeddings = base_model_lm_head_weights[:len(base_tokenizer)],
            source_tokenizer = base_tokenizer,
            target_tokenizer = tokenizer,
            target_training_data_path=train_data_file_name,
            device=vocab_modifier.model.get_output_embeddings().weight.data.device,
            fasttext_model_min_count=0,
            seed=args.seed,
        )
        vocab_modifier.model.get_output_embeddings().weight.data[len(base_tokenizer):] = lm_head_target_embeddings[len(base_tokenizer):].type(vocab_modifier.model.get_input_embeddings().weight.data.dtype)
        print(f"Embedding weight shape after FOCUS: {emb_target_embeddings.shape}")
        print(f"LM head weight shape after FOCUS: {lm_head_target_embeddings.shape}")

    # Save Tokenizer
    #torch.save(tokenizer, args.model_dir+args.exp_name+"_tokenizer.pt")
    tokenizer.save_pretrained(args.model_dir+args.exp_name+"_tokenizer.pt")

    # Save uncalibrated model
    # vocab_modifier.model.save_pretrained(args.model_dir+args.exp_name+"_uncalibrated")
    
    # Save input and lm head embeddings
    torch.save(vocab_modifier.model.get_input_embeddings().state_dict(), os.path.join(embedding_dir, "input_embeddings.pt"))
    torch.save(vocab_modifier.model.get_output_embeddings().state_dict(), os.path.join(embedding_dir, "output_embeddings.pt"))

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
    parser.add_argument("--save_calibrated_model", action="store_true", default=False)
    parser.add_argument("--model_dir", type=str, default="model_dir")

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

    # Flag sets representational pasting approach where the embeddings of the new tokens 
    # are initialized by the hidden representation of the patching token and the unembedding
    # is initialized by the hidden representations corresponding to the final token of the patchscopes prompt
    # This approach does not work well and will be deprecated
    parser.add_argument("--rep_pasting", action="store_true", default=False)
    # Initializes embeddings by sampling from a unioform distribution
    parser.add_argument("--random_emb", action="store_true", default=False)
    # Initializes embeddings by sampling from a normal distribution with mean and std of existing embeddings
    parser.add_argument("--random_emb_norm", action="store_true", default=False)
    # Intializes embeddings by averaging the embeddings of the subword tokens that make up the new word
    parser.add_argument("--subword_emb", action="store_true", default=False)
    # Intitialize with FOCUS methodology
    parser.add_argument("--focus_emb", action="store_true", default=False)

    parser.add_argument("--representation_token_idx_to_extract", type=none_or_int, default=-1)
    parser.add_argument("--add_constituent_subwords",  action="store_true", default=False)
    parser.add_argument("--min_constituent_subword_length", type=none_or_int, default=None, help="Min number of length required for subwords to add ")
    parser.add_argument("--subword_rep_reduction_strategy", type=str, default="mean", help="Strategy to aggregate representations of subwords when add_constituent_subwords is set to True. Options are 'mean', 'earliest'")

    args = parser.parse_args()

    assert args.words_dataset is not None or args.words_list is not None, \
        "Please pass either a dataset name (--words_dataset) " \
        "or a path to a file containing a list of words (--words_list)"

    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)
