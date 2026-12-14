from accelerate import Accelerator 
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from xtokenization.helpers.Tokens2Words.src.tokens2words.utils.calibration_utils import merge_calibrators_to_hf_model
logger = logging.getLogger(__name__)

def load_model_tokenizer(model_name_or_path, tokenizer_path=None, tokenizer=None, intialization_path=None, embedding_calibrator_path=None, lm_calibrator_path=None, num_new_words=None):
    if type(model_name_or_path) == str:
        logger.info("Loading model...")
        mixed_precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        # Load the model that we want to expand the vocabulary of
        accelerator = Accelerator(mixed_precision=mixed_precision)
    
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, 
            torch_dtype=torch.bfloat16 if mixed_precision == "bf16" else torch.float16
            )
        model = accelerator.prepare(model)
        model.eval()
        if tokenizer_path is not None:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        

    elif type(model_name_or_path) == AutoModelForCausalLM:
        model = model_name_or_path
        tokenizer = tokenizer
    else:
        raise ValueError("model_name_or_path must be a string or an AutoModelForCausalLM instance.")
    
    # Load initialization if path provided
    if intialization_path is not None:
        logger.info("Loading initialization...")
        inp_emb_file_path = intialization_path + "/input_embeddings.pt"
        lm_head_emb_file_path = intialization_path + "/output_embeddings.pt"
        input_embeddings_state_dict = torch.load(inp_emb_file_path)
        lm_head_embeddings_state_dict = torch.load(lm_head_emb_file_path)
        # Check the first dimension
        total_words = model.get_input_embeddings().weight.shape[0]
        # Resize embedding and lm head to match the loaded state dict
        model.get_input_embeddings().weight = torch.nn.Parameter(torch.zeros_like(input_embeddings_state_dict['weight']))
        model.get_output_embeddings().weight = torch.nn.Parameter(torch.zeros_like(lm_head_embeddings_state_dict['weight']))
        model.get_input_embeddings().load_state_dict(input_embeddings_state_dict)
        model.get_output_embeddings().load_state_dict(lm_head_embeddings_state_dict)
        # Ensure that the weights are on the same device using accelerator
        model = accelerator.prepare(model)


    if embedding_calibrator_path is not None:
        logger.info("Applying embedding calibrator...")
        embedding_calibrator = torch.load(embedding_calibrator_path, weights_only=False)
    if lm_calibrator_path is not None:
        logger.info("Applying LM calibrator...")
        lm_calibrator = torch.load(lm_calibrator_path, weights_only=False)
    
    if embedding_calibrator_path is not None or lm_calibrator_path is not None:
        logger.info("Merging calibrators into model...")
        assert num_new_words is not None, "num_new_words must be provided when applying calibrators."
        model = merge_calibrators_to_hf_model(
            model, 
            new_tokens_start= int(model.get_input_embeddings().weight.shape[0])-num_new_words,
            new_tokens_end= int(model.get_input_embeddings().weight.shape[0]),
            embedding_calibrator=embedding_calibrator if embedding_calibrator_path is not None else None,
            lm_head_calibrator=lm_calibrator if lm_calibrator_path is not None else None
            )


    return model, tokenizer