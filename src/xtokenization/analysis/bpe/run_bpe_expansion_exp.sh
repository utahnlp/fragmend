seed=42 # In our experiments, we considered 42, 20 and 1984
vocab_proportion=0.03125 # Porportion of the expansion size we considered for the interpretability-based experiments. In the paper, we considered 0.03125, 0.0625, 0.125, 0.25, 0.5, 1
RESULTS_DIR=<RESULTS_DATA_HOME>/analysis/${seed}/bpe_expanded_${vocab_proportion}/ # Substitute RESULTS_DATA_HOME with the same value from xtokenization.configs.filepaths

sample_size=1000 # Corpus size: 1000 and 10000 in the paper

folder_name="focus_emb" # Substitiute with "subword_emb", "random_emb_norm", "focus_emb" for different intializations


# The 14 languages, their codes and instructions 
langs=("english" "hungarian" "vietnamese" "persian" "hindi" "serbian" "scottishgaelic" "maori" "tokpisin" "southernsotho" "amharic" "gujarati" "odia" "burmese")
lang_codes=("eng" "hun" "vie" "fas" "hin" "srp" "gla" "mri" "tpi" "sot" "amh" "guj" "ory" "mya")

# The vocabulary sizes are unfortunately hard-coded for now, per our experimental numbers. We will adopt a generalized fix in a later version.
if [ $sample_size -eq 10000 ]; then
    add_vocab_max=(97 2904 1256 3772 4342 3441 5039 4751 1272 5629 9895 5101 4253 3135)
elif [ $sample_size -eq 1000 ]; then
    if [ $vocab_proportion == 1 ]; then
        add_vocab_max=(3 190 57 427 584 206 629 554 357 695 982 533 522 193)
    elif [ $vocab_proportion == 0.5 ]; then
        add_vocab_max=(2 95 29 214 292 103 315 277 179 348 491 266 261 96)
    elif [ $vocab_proportion == 0.25 ]; then
        add_vocab_max=(1 48 15 107 146 52 158 139 90 174 246 133 131 48)
    elif [ $vocab_proportion == 0.125 ]; then
        add_vocab_max=(0 24 8 54 73 26 79 70 45 87 123 67 66 24)
    elif [ $vocab_proportion == 0.0625 ]; then
        add_vocab_max=(0 12 4 27 37 13 40 35 23 44 62 34 33 12)
    elif [ $vocab_proportion == 0.03125 ]; then
        add_vocab_max=(0 6 2 14 19 7 20 18 12 22 31 17 17 6)
    else
        echo "Unsupported vocab proportion: $vocab_proportion"
        exit 1
    fi
else
    echo "Unsupported sample size: $sample_size"
    exit 1
fi

for i in ${!languages[@]}; do
    lang=${languages[$i]}
    lang_code=${lang_codes[$i]}
    add_vocab=${add_vocab_max[$i]}

    CUDA_LAUNCH_BLOCKING=1 accelerate launch run_bpe_model.py \
        --exp_name ${lang}_qwen3_30b_glot500c_${sample_size} \
        --model_name Qwen/Qwen3-30B-A3B-Instruct-2507 \
        --words_dataset glot500c \
        --eval_dataset glot500c \
        --max_additional_vocab_size ${add_vocab} \
        --words_dataset_language $lang_code \
        --dataset_max_samples $sample_size \
        --calibration_dataset_language $lang_code \
        --eval_dataset_language $lang_code \
        --words_filter_min_freq 5 \
        --output_dir $RESULTS_DIR/${folder_name}/ \
        --calibration_save_dir $RESULTS_DIR/${folder_name}/${lang}_qwen3_30b_glot500c_${sample_size}/calibrators/ \
        --model_dir $RESULTS_DIR/${folder_name}/${lang}_qwen3_30b_glot500c_${sample_size}/models/ \
        --calibration_dataset glot500c \
        --calibration_num_epochs 3 \
        --calibrate_new_entries \
        --calibration_batch_size 16 \
        --eval_batch_size 16 \
        --save_calibrated_model \
        --space_prefix " " \
        --focus_emb \
        --extend_bpe_tokenizer \
        --seed ${seed}
done
