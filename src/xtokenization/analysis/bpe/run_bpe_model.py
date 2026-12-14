from accelerate import Accelerator
from accelerate.utils import set_seed
import argparse
from collections import defaultdict
from copy import deepcopy
import logging
import numpy as np
import json
from ftfy import fix_encoding
import gc
import os
from pathlib import Path
import pandas as pd
from tabulate import tabulate
from time import time
import random
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import cached_file
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models as tk_models

from xtokenization.configs.langid2language import langiso32script, scriptshortner
from xtokenization.configs.filepaths import DATA_DIR
from xtokenization.analysis.patchscopes.process_data import load_lm_dataset
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.data_utils import tokenize_and_prepare_dataset
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.eval_utils import count_tokens_in_dataset, eval_next_word_prediction
from xtokenization.analysis.bpe.vocab_modifier import DetokenizationVocabularyExpander
from xtokenization.helpers.focus.src.deepfocus import FOCUS
from xtokenization.analysis.bpe.bpe_utils import dataset_to_token_symbol_sequences_in_memory, count_pair_frequencies_in_seqs, merge_pair_in_seqs

logger = logging.getLogger(__name__)


def extend_tokenizer(base_tokenizer, training_dataset, additonal_vocab_size=0):
    """ Extends the base BPE tokenizer on the training dataset using the base
    tokenizer's specifications (vocab size, merges, etc.). Determines which new
    tokens are to be added to the vocabulary in accordance to 
    'additonal_vocab_size' and returns them.
    Inputs
    -------
    base_tokenizer: Pretrained tokenizer to extend
    training_dataset: Dataset to use for training the new tokenizer
    additonal_vocab_size: Number of new vocabulary items to add
    Returns
    -------
    new_tokenizer: New tokenizer with extended vocabulary
    new_token_ids: List of token IDs corresponding to the new tokens
    """
    # Get existing vocabulary and merges. These will be used to initialize
    # the new tokenizer
    backend = base_tokenizer.backend_tokenizer  # tokenizers.Tokenizer
    model = backend.model  # tokenizers.models.BPE
    model_state = json.loads(model.__getstate__())
    
    # Extract original merges as list of tuples (strings)
    try:
        orig_merges = model_state['merges'] # list(model.merges)
    except Exception:
        raise RuntimeError("Backend model not a BPE or merges not accessible via .merges")
    print(f"Old vocabulary size: {len(model_state['vocab'])}")
    print(f"Length of the tokenizer vocabulary: {len(base_tokenizer)}")
    print(f"Original number of merges: {len(orig_merges)}")
    # Import base tokenizer class
    base_tokenizer_class = base_tokenizer.__class__
    
    # Handle special tokens separately
    if len(base_tokenizer) > len(model_state['vocab']):
        special_tokens_base = [base_tokenizer.decode([i]) for i in range(len(model_state['vocab']), len(base_tokenizer))]

    seqs = dataset_to_token_symbol_sequences_in_memory(training_dataset, "text", backend, orig_merges)
    working_seqs = seqs
    
    # existing_set = orig_merges
    new_merges = []
    # Copy model vocab dict
    new_vocab_dict = deepcopy(model_state['vocab'])
    for token in special_tokens_base:
        if token not in new_vocab_dict:
            new_vocab_dict[token] = len(new_vocab_dict)

    new_token_ids = []
    start_time = time()
    orig_merges_dict = {i: m for i, m in enumerate(orig_merges)}


    for step in tqdm(range(additonal_vocab_size)):
        # compute pair frequencies
        pair_counts = count_pair_frequencies_in_seqs(working_seqs, orig_merges_dict)
        
        best_pair, best_freq = pair_counts.most_common(1)[0]
        
        new_merges.append(best_pair)
      
        if ''.join(best_pair) not in new_vocab_dict.keys():
            new_token_ids.append(len(new_vocab_dict))
            new_vocab_dict[''.join(best_pair)] = len(new_vocab_dict)
        working_seqs = list(merge_pair_in_seqs(working_seqs, best_pair))
  
    # Converting original merges to list of tuples if not already
    if not isinstance(orig_merges[0], tuple):
        orig_merges = [tuple(merge) for merge in orig_merges]

    extended_merges = orig_merges + new_merges
    print(f"Extended number of merges: {len(extended_merges)}")

    # Build new BPE model and Tokenizer
    new_model = tk_models.BPE(
        vocab=new_vocab_dict, 
        merges=extended_merges, 
        dropout=model_state.get("dropout", None),
        unk_token=model_state.get("unk_token", None),
        continuing_subword_prefix=model_state.get("continuing_subword_prefix", None),
        end_of_word_suffix=model_state.get("end_of_word_suffix", None),
        fuse_unk=model_state.get("fuse_unk", True),
        byte_fallback=model_state.get("byte_fallback", False),
        ignore_merges=model_state.get("ignore_merges", False),
        )
    new_tokenizer_hf = HFTokenizer(new_model)
    # copy pre-tokenizer/decoder/post-processor
    new_tokenizer_hf.pre_tokenizer = backend.pre_tokenizer
    new_tokenizer_hf.decoder = backend.decoder
    if backend.post_processor is not None:
        new_tokenizer_hf.post_processor = backend.post_processor

    new_tokenizer = base_tokenizer_class(
        tokenizer_object=new_tokenizer_hf,
        unk_token=base_tokenizer.unk_token,
        pad_token=base_tokenizer.pad_token,
        bos_token=base_tokenizer.bos_token,
        eos_token=base_tokenizer.eos_token,
        # Model input names
        model_max_length=base_tokenizer.model_max_length,
        # Padding and truncation settings
        padding_side=base_tokenizer.padding_side,
        truncation_side=base_tokenizer.truncation_side,
        # Other important attributes
        clean_up_tokenization_spaces=base_tokenizer.clean_up_tokenization_spaces,
    )

    # Copy over any additional attributes that might not be in __init__
    new_tokenizer.model_input_names = base_tokenizer.model_input_names
    new_tokenizer.deprecation_warnings = base_tokenizer.deprecation_warnings
    new_tokenizer.add_special_tokens({"additional_special_tokens": special_tokens_base})

    if base_tokenizer.chat_template:
        new_tokenizer.chat_template = base_tokenizer.chat_template

    # Copy the tokenizer's configuration
    if hasattr(base_tokenizer, 'init_kwargs'):
        for key, value in base_tokenizer.init_kwargs.items():
            if key not in ['tokenizer_object', 'tokenizer_file']:
                if not hasattr(new_tokenizer, key) or getattr(new_tokenizer, key) != value:
                    try:
                        setattr(new_tokenizer, key, value)
                    except:
                        pass

    print(f"New vocabulary size: {len(new_tokenizer)}")
   
    return new_tokenizer, new_token_ids
    
    

def train_new_tokenizer(base_tokenizer, training_dataset, additonal_vocab_size=0):
    """ Trains a fresh BPE tokenizer on the training dataset using the base
    tokenizer's specifications (vocab size, merges, etc.). Determines which new
    tokens are to be added to the vocabulary in accordance to 
    'additonal_vocab_size' and returns them.
    Inputs
    -------
    base_tokenizer: Pretrained tokenizer to extend
    training_dataset: Dataset to use for training the new tokenizer
    additonal_vocab_size: Number of new vocabulary items to add
    Returns
    -------
    new_tokens: List of new tokens added to the vocabulary
    new_token_ids: List of token IDs corresponding to the new tokens
    """
    # Get existing vocabulary and merges. These will be used to initialize
    # the new tokenizer
    existing_vocab = base_tokenizer.get_vocab()
    print(f"Existing vocabulary size: {len(existing_vocab)}")
    logger.info(f"Existing vocabulary size: {len(existing_vocab)}")

    # Re-train tokenizer on training dataset
    retrained_tokenizer = base_tokenizer.train_new_from_iterator(
        training_dataset['text'], 
        len(existing_vocab)+additonal_vocab_size
        )

    new_vocab = retrained_tokenizer.get_vocab()
    reverse_vocab = {v:k for k,v in new_vocab.items()}
   

    added_tokens_count = 0
    new_tokens = []
    new_token_ids = []

    for ix in range(len(reverse_vocab)):
        token = reverse_vocab[ix]
        if (token not in existing_vocab) and \
            (retrained_tokenizer.convert_tokens_to_string([token]) not in existing_vocab) and \
            (len(base_tokenizer.tokenize(retrained_tokenizer.convert_tokens_to_string([token]))) != 1) and \
            (retrained_tokenizer.convert_tokens_to_string([token]) not in new_tokens):
            new_tokens.append(retrained_tokenizer.convert_tokens_to_string([token]))
            new_token_ids.append(len(existing_vocab)+added_tokens_count)
            added_tokens_count += 1
        if added_tokens_count >= additonal_vocab_size:
            break
    
    print(f"Added {added_tokens_count} new tokens to the vocabulary.")
    logger.info(f"Added {added_tokens_count} new tokens to the vocabulary.")

    return new_tokens, new_token_ids



def main(args):
    set_seed(args.seed)
    assert sum([args.rep_pasting, args.random_emb, args.subword_emb, args.random_emb_norm, args.focus_emb]) == 1, "Please choose only one method for new embeddings: rep_pasting, random_emb or subword_emb"
    assert sum([args.train_new_bpe_tokenizer, args.extend_bpe_tokenizer]) == 1, "Please choose only one method for BPE expansion: train_new_bpe_tokenizer or extend_bpe_tokenizer"
    output_dir = os.path.join(args.output_dir, args.exp_name)
    embeddings_dir = os.path.join(output_dir, "embeddings/")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(embeddings_dir, exist_ok=True)

    # Baseline tokenizer and an additional tokenizer which will have 
    # vocabulary added
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    logger.info("Preparing list of words to add to vocabulary...")

    training_dataset = load_lm_dataset(
        args.words_dataset, 
        language=args.words_dataset_language, 
        split=args.words_dataset_split, 
        samples=args.dataset_max_samples
        )
    
    if args.train_new_bpe_tokenizer:
        new_tokens, new_token_ids = train_new_tokenizer(base_tokenizer, training_dataset,args.max_additional_vocab_size)
    elif args.extend_bpe_tokenizer:
        tokenizer, new_token_ids = extend_tokenizer(tokenizer, training_dataset,args.max_additional_vocab_size)

    if args.test_mode:
        exit()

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

    

     # Intialize the expander
    vocab_modifier = DetokenizationVocabularyExpander(
        model=model, 
        tokenizer=tokenizer,
        base_tokenizer=base_tokenizer,
        translators=None,
        add_space_before_all_words = args.add_space_before_all_words,
        space_token = args.space_prefix,
        rep_pasting=args.rep_pasting,
        random_emb=args.random_emb,
        subword_emb=args.subword_emb,
        random_emb_norm=args.random_emb_norm,
        focus_emb=args.focus_emb,
    )
    if args.focus_emb:
        # Copy weights from base modelbase_model_emb_weights
        # base_model_emb_weights = model.get_input_embeddings().weight
        base_model_emb_weights = vocab_modifier.model.get_input_embeddings().weight.clone()
        base_model_lm_head_weights = vocab_modifier.model.get_output_embeddings().weight.clone()

    # Add words based on patchscopes retrieval 
    logger.info("Adding new words to model vocabulary...")
    if args.train_new_bpe_tokenizer:
        model, tokenizer = vocab_modifier.add_words_to_vocab(new_tokens)
    elif args.extend_bpe_tokenizer:
        model, tokenizer = vocab_modifier.init_embeddings_for_added_words(new_token_ids)
   
    logger.info(f"Added {len(vocab_modifier.new_words)} new words to the vocabulary after BPE.... ")
    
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
    tokenizer.save_pretrained(args.model_dir+args.exp_name+"_tokenizer.pt")
    
    # Save uncalibrated model
    # vocab_modifier.model.save_pretrained(args.model_dir+args.exp_name+"_uncalibrated")
    
    # Save embeddings and lm head weights
    torch.save(vocab_modifier.model.get_input_embeddings().state_dict(), os.path.join(embeddings_dir, "input_embeddings.pt"))
    torch.save(vocab_modifier.model.get_output_embeddings().state_dict(), os.path.join(embeddings_dir, "output_embeddings.pt"))
    
    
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
    other_metrics["n_attempted_words"] = args.max_additional_vocab_size #len(new_tokens)

    logger.info(json.dumps(other_metrics, indent=4))

    calibrators = None
    if args.calibrate_new_entries:
        if not args.overwrite_calibration:
            calibrators = vocab_modifier.load_calibrators(save_dir=args.calibration_save_dir)
        if calibrators is None:
            logger.info("Calibrating new LM head entries...")
            calibration_dataset = load_lm_dataset(args.calibration_dataset, language=args.calibration_dataset_language, split=args.calibration_dataset_split, samples=args.dataset_max_samples)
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

    logger.info("Done adding words! Patchscopes success rate: "
                f"{len(vocab_modifier.new_words) / (len(vocab_modifier.new_words) + len(vocab_modifier.failed_words))}")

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

    # compute metrics - baseline
    model, tokenizer = vocab_modifier.undo_vocabulary_changes()
    background_metrics["baseline"], target_metrics["baseline"], overall_metrics["baseline"] = \
        eval_next_word_prediction(
            model, tokenizer, baseline_lm_dataset, accelerator,
            batch_size=args.eval_batch_size, new_token_ids=new_token_ids,
            replaced_token_seqs_by_len=replaced_token_seqs_by_len,
            new_token_to_original_first_token=None,
            max_length=args.eval_max_length,
            eval_max_samples=args.eval_max_samples,
            eval_shuffle_samples=args.eval_shuffle_samples,
            drop_last=False,
            reduction="mean",
        )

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
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--max_additional_vocab_size", type=int, default=None)


    # Detokenization arguments
    parser.add_argument("--add_space_before_all_words", action="store_true", default=False)
    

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
    parser.add_argument("--model_dir", type=str, default="")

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

    parser.add_argument("--test_mode", action="store_true", default=False)


    # Kind of BPE expansion
    parser.add_argument("--train_new_bpe_tokenizer", action="store_true", default=False)
    parser.add_argument("--extend_bpe_tokenizer", action="store_true", default=False)
    
    args = parser.parse_args()

    assert args.words_dataset is not None or args.words_list is not None, \
        "Please pass either a dataset name (--words_dataset) " \
        "or a path to a file containing a list of words (--words_list)"

    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)
