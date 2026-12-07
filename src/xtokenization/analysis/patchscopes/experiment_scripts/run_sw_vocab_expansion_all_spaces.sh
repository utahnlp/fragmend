# This file runs the experiments for fragmend based item selection and fragmend-based embedding initialization

seed=42 # In our experiments, we considered 42, 20 and 1984
RESULTS_DIR=<RESULTS_DATA_HOME>/analysis/${seed}/patchscopes_subword_readablevocab_minswlen3_earliest_fwpref # Substitute RESULTS_DATA_HOME with the same value from xtokenization.configs.filepaths
sample_size=1000 
folder_name="final_patchscopes_all_spaces"
hf_model="Qwen/Qwen3-30B-A3B-Instruct-2507" # Hugging Face model IDs. Can we substituted by any other model mentioned in xtokenization.configs.param_list
model_name="qwen3_30b"  # Shorthand used for foldernames as mentioned in MODEL2ABBR in xtokenization.configs.param_list 

# The 14 languages, their codes and instructions 
langs=("english" "hungarian" "vietnamese" "persian" "hindi" "serbian" "scottishgaelic" "maori" "tokpisin" "southernsotho" "amharic" "gujarati" "odia" "burmese")
lang_codes=("eng" "hun" "vie" "fas" "hin" "srp" "gla" "mri" "tpi" "sot" "amh" "guj" "ory" "mya")
instructions=("In English" "Magyarul" "vietnami nyelven" "به زبان فارسی" "हिंदी में" "На српском" "Ann an Gàidhlig na h-Alba" "I te reo Maori" "Long Tok Pisin" "Ka Sesotho sa Borwa" "በአማርኛ" "ગુજરાતીમાં" "ଓଡିଆରେ" "မြန်မာလို")
cd ..
for i in "${!langs[@]}"; do
    lang="${langs[$i]}"
    lang_code="${lang_codes[$i]}"
    instruction="${instructions[$i]}"

    CUDA_LAUNCH_BLOCKING=1 accelerate launch run_vocab_expansion_eval.py \
        --exp_name ${lang}_${model_name}_glot500c_${sample_size} \
        --model_name ${hf_model} \
        --words_dataset glot500c \
        --eval_dataset glot500c \
        --words_dataset_language $lang_code \
        --dataset_max_samples ${sample_size} \
        --calibration_dataset_language $lang_code \
        --eval_dataset_language $lang_code \
        --patchscopes_prompt "${instruction}: X, X, X, X," \
        --words_filter_min_freq 5 \
        --output_dir $RESULTS_DIR/${folder_name}/ \
        --patchscopes_results_cache $RESULTS_DIR/${folder_name}/${lang}_${model_name}_glot500c_${sample_size}/patchscopes_results.parquet \
        --translators_path $RESULTS_DIR/${folder_name}/translators/${model_name} \
        --calibration_save_dir $RESULTS_DIR/${folder_name}/${lang}_${model_name}_glot500c_${sample_size}/calibrators/ \
        --model_dir $RESULTS_DIR/${folder_name}/${lang}_${model_name}_glot500c_${sample_size}/models/ \
        --translators_use_procrustes \
        --translators_procrustes_normalize \
        --calibration_dataset glot500c \
        --calibration_num_epochs 3 \
        --calibrate_new_entries \
        --save_calibrated_model \
        --patchscopes_batch_size 2 \
        --use_patchscopes \
        --add_space_before_all_words \
        --space_prefix " " \
        --calibration_dataset_split "calibration" \
        --calibration_num_samples ${sample_size} \
        --merge_train_for_calibration \
        --calibration_batch_size 8 \
        --representation_token_idx_to_extract None \
        --add_constituent_subwords \
        --min_constituent_subword_length 3 \
        --subword_rep_reduction_strategy "fwpref_earliest" \
        --seed ${seed}
done