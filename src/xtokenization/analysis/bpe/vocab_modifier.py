from tqdm import tqdm
from abc import ABC, abstractmethod
from typing import Iterable, Union, List, Dict
from transformers import PreTrainedModel, PreTrainedTokenizer, AutoTokenizer
import numpy as np
import pandas as pd
import re
import torch
from torch import nn
from collections import defaultdict
from typing import DefaultDict
import tempfile
import json
from copy import deepcopy

from xtokenization.helpers.Tokens2Words.src.tokens2words.representation_translator import RepresentationTranslators
from xtokenization.helpers.Tokens2Words.src.tokens2words.word_retriever import PatchscopesRetriever
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.calibration_utils import get_calibration_model, train_calibration_model, merge_calibrators_to_hf_model
from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.model_utils import extract_token_i_hidden_states

import logging

logger = logging.getLogger(__name__)

class VocabularyModifier(ABC):
    """
    Abstract class for...  # TODO
    """

    def __init__(
            self,
            model: PreTrainedModel,
            tokenizer: PreTrainedTokenizer,
            base_tokenizer: PreTrainedTokenizer = None,
            add_space_before_lowercase_words: bool = False,
            add_space_before_all_words: bool = False,
            space_token: str = "Ġ",
            batch_size: int = 64,
            rep_pasting=False,
            random_emb=False,
            subword_emb=False,
            random_emb_norm=False,
            focus_emb=False,
            **kwargs
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.base_tokenizer = base_tokenizer if base_tokenizer is not None else deepcopy(tokenizer)

        self.add_space_before_lowercase_words = add_space_before_lowercase_words
        self.add_space_before_all_words = add_space_before_all_words
        self.space_token = space_token

        self.orig_vocab_size = len(self.base_tokenizer)
        self.num_special_tokens = len(self.base_tokenizer._tokenizer.get_added_tokens_decoder())
        self.new_token_ids: List[int] = list()
        self.new_words: List[str] = list()
        self.failed_words: List[str] = list()
        self.entries_cache = {"embedding": dict(), "lm_head": dict()}
        self.batch_size = batch_size

        self.calibrators = None
        self.rep_pasting = rep_pasting
        self.random_emb = random_emb
        self.subword_emb = subword_emb
        self.random_emb_norm = random_emb_norm
        self.focus_emb = focus_emb

    @abstractmethod
    def compute_entries_for_word(
            self, word: str
    ) -> (torch.Tensor, torch.Tensor):
        """
        Computes the entries in the embedding and LM head matrices for a given word.

        Args:
            word (str): The word to add to the vocabulary

        Returns:
            embedding entry (torch.Tensor): The transformed representation in embedding space.
            lm_head entry (torch.Tensor): The transformed representation in LM head space.
        """
        pass

    @abstractmethod
    def compute_entries_for_words(
            self, word: str | List[str]
    ) -> (torch.Tensor, torch.Tensor):
        """
        Computes the entries in the embedding and LM head matrices for a given word.

        Args:
            word (str): The word to add to the vocabulary

        Returns:
            embedding entry (torch.Tensor): The transformed representation in embedding space.
            lm_head entry (torch.Tensor): The transformed representation in LM head space.
        """
        pass

    def undo_vocabulary_changes(self):
        self.tokenizer = deepcopy(self.base_tokenizer)
        
        self.orig_vocab_size = len(self.tokenizer) 
        self.num_special_tokens = len(self.tokenizer._tokenizer.get_added_tokens_decoder())
        self.new_token_ids = list()
        self.new_words = list()
        self.failed_words = list()
        self.entries_cache = {"embedding": dict(), "lm_head": dict()}
        self.model.resize_token_embeddings(len(self.tokenizer))

        return self.model, self.tokenizer


    def add_word_to_vocab(
            self, word: str | List[str],
            finalize: bool = True,
            embedding_entry: torch.Tensor = None, lm_head_entry: torch.Tensor = None,
    ) -> bool:
        if embedding_entry is not None and lm_head_entry is not None:
            # use precomputed entry representations
            pass
        else:
            # MM Comment
            # embedding_entry, lm_head_entry = self.compute_entries_for_word(word)
            embedding_entry, lm_head_entry, failed_words = self.compute_entries_for_words(word)
            self.failed_words.extend(failed_words)
            if embedding_entry is None or lm_head_entry is None:
                return False

        if isinstance(word, str):
            word = [word]
        
        emb_ix = 0
        num_added_tokens = 0
        for ix, w in enumerate(word):
            if w in failed_words:
                continue

            if self.add_space_before_lowercase_words and w[0].islower():
                w = self.space_token + w
            elif self.add_space_before_all_words:
                w = self.space_token + w

            # Add new word to the tokenizer
            num_tokens_in_w = int(w not in self.tokenizer.get_vocab() and (len(self.tokenizer.tokenize(w)) != 1))
            num_added_tokens += 1

            if num_tokens_in_w > 0:  # don't add word if it already exists
                self.new_words.append(w)
                if finalize:
                    self.tokenizer.add_tokens([w])
                    self.model.resize_token_embeddings(len(self.tokenizer) + num_tokens_in_w, mean_resizing=False)
                    new_token_idx = len(self.tokenizer) - 1
                    
                    self.new_token_ids.append(new_token_idx)

                    with torch.no_grad():
                        self.model.get_input_embeddings().weight[new_token_idx] = embedding_entry[emb_ix]
                        self.model.get_output_embeddings().weight[new_token_idx] = lm_head_entry[emb_ix]
                else:
                    self.entries_cache["embedding"][w] = embedding_entry[emb_ix]
                    self.entries_cache["lm_head"][w] = lm_head_entry[emb_ix]

            emb_ix += 1

        return num_added_tokens > 0

    def add_words_to_vocab(
            self, words: Iterable[str],
            precomputed_embedding_entries: Dict[str, torch.Tensor] = None,
            precomputed_lm_head_entries: Dict[str, torch.Tensor] = None,
    ):
        if precomputed_embedding_entries is not None and precomputed_lm_head_entries is not None:
            self.entries_cache["embedding"] = precomputed_embedding_entries
            self.entries_cache["lm_head"] = precomputed_lm_head_entries
        else:
            ## MM Comment
            # for word in tqdm(words, total=len(words), desc="Computing entry representations for words...", unit="word"):
            #     # Adds words to entries cache and the word to new_word if retrieval was successful
            #     self.add_word_to_vocab(word, finalize=False)
            for i in tqdm(range(0,len(words), self.batch_size), total=int(len(words)/self.batch_size)+1, desc="Computing entry representations for words...", unit="word"):
                # Adds words to entries cache and the word to new_word if retrieval was successful
                word_batch = words[i:i+self.batch_size]
                self.add_word_to_vocab(word_batch, finalize=False)
      
        self.new_token_ids = list(range(self.orig_vocab_size, self.orig_vocab_size+len(self.new_words)))

        
        print("Length of tokenizer before adding new words**: ", len(self.tokenizer))
        print("Total new words to add: ", len(self.new_words))
        for word in self.new_words:
            self.tokenizer.add_tokens([word])

        self.model.resize_token_embeddings(len(self.base_tokenizer) + len(self.new_words))
       
        for new_token_idx, word in zip(
                self.new_token_ids,
                self.new_words,
            ):
            with torch.no_grad():
                self.model.get_input_embeddings().weight[new_token_idx] = self.entries_cache["embedding"][word]
                self.model.get_output_embeddings().weight[new_token_idx] = self.entries_cache["lm_head"][word]
        self.entries_cache = {"embedding": dict(), "lm_head": dict()}

        return self.model, self.tokenizer
    

    def init_embeddings_for_added_words(
            self, 
            new_token_ids=Iterable[int],
            precomputed_embedding_entries: Dict[str, torch.Tensor] = None,
            precomputed_lm_head_entries: Dict[str, torch.Tensor] = None,
            ):
        self.new_token_ids = new_token_ids
        if precomputed_embedding_entries is not None and precomputed_lm_head_entries is not None:
            self.entries_cache["embedding"] = precomputed_embedding_entries
            self.entries_cache["lm_head"] = precomputed_lm_head_entries
        else:
            self.new_words = [self.tokenizer.convert_ids_to_tokens(tid) for tid in new_token_ids]
        
            for i in tqdm(range(0,len(self.new_words), self.batch_size), total=int(len(self.new_words)/self.batch_size)+1, desc="Computing entry representations for words...", unit="word"):
                # Adds words to entries cache and the word to new_word if retrieval was successful
                word_batch = self.new_words[i:i+self.batch_size]
                embedding_entry, lm_head_entry, failed_words = self.compute_entries_for_words(word_batch)
                
                if embedding_entry is None or lm_head_entry is None or len(failed_words)>0:
                    raise ValueError("Failed to compute entries for some words.")
        
                for ix, w in enumerate(word_batch):
                    self.entries_cache["embedding"][w] = embedding_entry[ix]
                    self.entries_cache["lm_head"][w] = lm_head_entry[ix]
            
        print("Length of tokenizer before adding new words**: ", len(self.base_tokenizer))
        print("Total new words to add: ", len(self.new_words))
        self.model.resize_token_embeddings(len(self.base_tokenizer) + len(self.new_words))
       
        for new_token_idx, word in zip(
                self.new_token_ids,
                self.new_words,
            ):
            with torch.no_grad():
                self.model.get_input_embeddings().weight[new_token_idx] = self.entries_cache["embedding"][word]
                self.model.get_output_embeddings().weight[new_token_idx] = self.entries_cache["lm_head"][word]
        self.entries_cache = {"embedding": dict(), "lm_head": dict()}

        return self.model, self.tokenizer




    def get_new_tokens_to_replaced_token_seqs_map(self, remove_prefix_space=True):
        # Get length of base tokenizer
        mapping = {token_id: self.base_tokenizer.encode(word, add_special_tokens=False)
                   for word, token_id in zip(self.new_words, self.new_token_ids)}
        if remove_prefix_space:
            mapping = {token_id: encoding[1:] if not bool(self.base_tokenizer.decode(encoding[0])) else encoding
                       for token_id, encoding in mapping.items()}
        return mapping

    def train_and_apply_calibrators_to_new_entries(self, dataset, save_dir=None, overwrite_cache=False, max_samples=None, lr=1e-4, lr_schedule="linear", num_epochs=1, batch_size=4, max_length=256, n_warmup_steps=0, clip_grad_norm=1.0, target_loss_weight=0.15, subsequent_loss_weight=0.15, mixed_precision=None, lora_r=None, learn_gate_activation=False,
            existing_tokens_to_calibrate=None,
            new_tokens_to_orig_first_map=None, soft_allow_orig_first_tokens=False,
            existing_tokens_for_similarity_loss=None,):
        self.calibrators = self.train_calibrators(dataset, save_dir, overwrite_cache, max_samples, lr, lr_schedule, num_epochs, batch_size, max_length, n_warmup_steps, clip_grad_norm, target_loss_weight, subsequent_loss_weight, mixed_precision, lora_r, learn_gate_activation,
            existing_tokens_to_calibrate=existing_tokens_to_calibrate if existing_tokens_to_calibrate is not None else self.existing_tokens_to_calibrate,
            new_tokens_to_orig_first_map=new_tokens_to_orig_first_map, soft_allow_orig_first_tokens=soft_allow_orig_first_tokens,
            existing_tokens_for_similarity_loss=existing_tokens_for_similarity_loss,)
        self.apply_calibrators_to_new_entries()
        return self.model

    def load_calibrators(self, save_dir):
        calibration_model = get_calibration_model(
            self.model, 
            self.orig_vocab_size, 
            len(self.new_words)
            )
        calibrators_loaded = calibration_model.load_calibrators(save_dir, fail_ok=True)
        if calibrators_loaded:
            return calibration_model.get_calibrators()
        return None

    def train_calibrators(self, dataset, save_dir=None, overwrite_cache=False, max_samples=None, 
                          lr=1e-4, lr_schedule="linear", num_epochs=1, batch_size=4, 
                          max_length=256, n_warmup_steps=0, clip_grad_norm=1.0, 
                          target_loss_weight=0.15, subsequent_loss_weight=0.15, 
                          mixed_precision=None, lora_r=None, learn_gate_activation=False,
                          learn_per_token_bias=False, existing_tokens_to_calibrate=None,
                          new_tokens_to_orig_first_map=None, soft_allow_orig_first_tokens=False,
                          existing_tokens_for_similarity_loss=None):
        
        calibration_model = get_calibration_model(
            self.model, 
            self.orig_vocab_size, 
            len(self.new_words), 
            learn_gate_activation=learn_gate_activation,
            existing_tokens_to_calibrate=existing_tokens_to_calibrate,
            new_tokens_to_orig_first_map=new_tokens_to_orig_first_map, 
            soft_allow_orig_first_tokens=soft_allow_orig_first_tokens,
            )

        if (learn_per_token_bias or existing_tokens_to_calibrate is not None) and max_samples is not None:
            max_samples = max_samples // 2

        train_calibrators = True
        if save_dir is not None and not overwrite_cache:
            calibrators_loaded = calibration_model.load_calibrators(save_dir, fail_ok=True)
            train_calibrators = not calibrators_loaded
        if train_calibrators:
            calibration_model = train_calibration_model(
                calibration_model, 
                self.tokenizer, 
                dataset, 
                save_dir,
                max_samples=max_samples, 
                lr=lr, 
                lr_schedule=lr_schedule, 
                num_epochs=num_epochs, 
                batch_size=batch_size, 
                max_length=max_length,
                n_warmup_steps=n_warmup_steps, 
                clip_grad_norm=clip_grad_norm, 
                mixed_precision=mixed_precision,
                freeze_existing_tokens=existing_tokens_to_calibrate is not None,
                existing_tokens_for_similarity_loss=existing_tokens_for_similarity_loss,)

            # 2-step training when adding per-token bias term, or fine-tuning existing tokens
            if learn_per_token_bias or existing_tokens_to_calibrate is not None:
                if learn_per_token_bias:
                    calibration_model.set_use_bias(True)
                calibration_model = train_calibration_model(
                    calibration_model,
                    self.tokenizer,
                    dataset,
                    save_dir,
                    max_samples=max_samples,
                    lr=lr,
                    lr_schedule=lr_schedule,
                    num_epochs=num_epochs,
                    batch_size=batch_size,
                    max_length=max_length,
                    n_warmup_steps=n_warmup_steps,
                    clip_grad_norm=clip_grad_norm,
                    mixed_precision=mixed_precision,
                    existing_tokens_for_similarity_loss=existing_tokens_for_similarity_loss,
                )

        calibrators = calibration_model.get_calibrators()
        return calibration_model, calibrators

    def set_calibrators(self, calibrators):
        self.calibrators = calibrators

    def apply_calibrators_to_new_entries(self, 
            new_tokens_start=None, 
            new_tokens_end=None, 
            embedding_calibrator=None, 
            lm_head_calibrator=None,
            existing_tokens_to_calibrate=None,
            existing_tokens_embedding_calibrator=None,
            existing_tokens_lm_head_calibrator=None):
        if self.calibrators is not None:
            self.model = merge_calibrators_to_hf_model(self.model, **self.calibrators)
        else:
            assert (new_tokens_start is not None) and \
                   ((embedding_calibrator is not None) or
                    (lm_head_calibrator is not None)), \
                "To apply calibrators, you must either train them first or pass calibrators as parameters"

            self.model = merge_calibrators_to_hf_model(
                self.model,
                new_tokens_start=new_tokens_start,
                new_tokens_end=new_tokens_end,
                embedding_calibrator=embedding_calibrator,
                lm_head_calibrator=lm_head_calibrator,
                existing_tokens_to_calibrate=existing_tokens_to_calibrate if existing_tokens_to_calibrate is not None else self.existing_tokens_to_calibrate,
                existing_tokens_embedding_calibrator=existing_tokens_embedding_calibrator,
                existing_tokens_lm_head_calibrator=existing_tokens_lm_head_calibrator
            )
        return self.model

    def get_model_and_tokenizer(self):
        return self.model, self.tokenizer


class DetokenizationVocabularyExpander(VocabularyModifier):
    def __init__(
            self,
            model: PreTrainedModel,
            tokenizer: PreTrainedTokenizer,
            translators: RepresentationTranslators = None,
            **kwargs
    ):
        super().__init__(model, tokenizer, **kwargs)
        self.translators = translators

    def compute_entries_for_word(
            self, word: str
    ) -> (torch.Tensor, torch.Tensor):
        """
        Computes the entries in the embedding and LM head matrices for a given word.

        Args:
            word (str): The word to add to the vocabulary

        Returns:
            embedding entry (torch.Tensor): The transformed representation in embedding space.
            lm_head entry (torch.Tensor): The transformed representation in LM head space.
        """
        return None, None
    
  
    def compute_entries_for_words(
            self, word: str | List[str]
    ) -> (torch.Tensor, torch.Tensor, list):
        """

        Args:
            word (str):
                ...
        """
        failed_words = []
        target_as_embedding = None
        target_as_lm_head = None

        # Compute mean and variance of embeddings and unembedddings
        if self.random_emb_norm:
            emb_means = torch.mean(self.model.get_input_embeddings().weight, dim=0, keepdim=True)
            emb_stds = torch.std(self.model.get_input_embeddings().weight, dim=0, keepdim=True)
            lm_head_means = torch.mean(self.model.get_output_embeddings().weight, dim=0, keepdim=True)
            lm_head_stds = torch.std(self.model.get_output_embeddings().weight, dim=0, keepdim=True)
            # Define a normal distribution with the computed mean and variance
            emb_distribution = torch.distributions.Normal(emb_means, emb_stds)
            lm_head_distribution = torch.distributions.Normal(lm_head_means, lm_head_stds)

        for ix, w in enumerate(word):
    
            if (self.random_emb or self.random_emb_norm or self.subword_emb or self.focus_emb):
                if self.random_emb or self.focus_emb:
                    target_as_embedding_inst = torch.rand_like(self.model.get_input_embeddings().weight[0]).to(self.model.get_input_embeddings().weight.dtype).unsqueeze(0)
                    target_as_lm_head_inst = torch.rand_like(self.model.get_output_embeddings().weight[0]).to(self.model.get_output_embeddings().weight.dtype).unsqueeze(0)
                elif self.random_emb_norm:
                    target_as_embedding_inst = emb_distribution.sample().to(self.model.get_input_embeddings().weight.dtype)
                    target_as_lm_head_inst = lm_head_distribution.sample().to(self.model.get_output_embeddings().weight.dtype)
                elif self.subword_emb:
                    sub_token_ids = self.base_tokenizer.encode(w, add_special_tokens=False)
                    target_as_embedding_inst = self.model.get_input_embeddings().weight[sub_token_ids].mean(dim=0, keepdim=True).to(self.model.get_input_embeddings().weight.dtype)
                    target_as_lm_head_inst = self.model.get_output_embeddings().weight[sub_token_ids].mean(dim=0, keepdim=True).to(self.model.get_output_embeddings().weight.dtype)

                if target_as_embedding is None:
                    target_as_embedding = target_as_embedding_inst
                    target_as_lm_head = target_as_lm_head_inst
                else:
                    target_as_embedding = torch.cat([target_as_embedding, target_as_embedding_inst], dim=0)
                    target_as_lm_head = torch.cat([target_as_lm_head, target_as_lm_head_inst], dim=0)
        

        return target_as_embedding, target_as_lm_head, failed_words

