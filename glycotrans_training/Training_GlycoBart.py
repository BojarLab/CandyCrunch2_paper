# Usage: In the command terminal, navigate to the folder in which the TrainGlycoBartFull.py is saved
# Run the below line in the command terminal by specifying the required model parameters
# python TrainGlycoBartFull.py save_dir num_encoder_layers num_decoder_layers num_attention_heads dim_model batch_size num_epochs [seeds]
# seeds (optional): comma-separated random seeds, one model each (default 42,123,456,789,999)
# Every argument is optional: those not given are the released GlycoBART's (huggingface.co/CABSEL/glycobart):
# 12 encoder and 12 decoder layers, 16 attention heads, d_model 768, 30 epochs, saved in
# prepared_datasets_full20261109/glycobart_models; but batch size 32 rather than its 80, which needs more memory than two
# 24 GB GPUs have (DataParallel splits the batch over all visible GPUs; about 17 GB each at 32 on two).
# The corpus files (prepare_candycrunch_corpus.py) are read from the working directory, or from
# prepared_datasets_full20261109/corpus_glycobart when the working directory has none
# Each input is re-pooled from a random subset of its member spectra every time it is drawn, as CandyCrunch's training
# (training_utils.ResampledDataset, --resample-dataset avg), from the corpus' resample_inputs.pkl (training/resampled_dataset.py);
# GLYCOTRANS_RESAMPLE=fixed trains on the fixed pooled spectra of the corpus' tensors instead, as the authors' script
# The model of the last epoch will be saved in save_dir/SD<seed>/epoch_<num_epochs>, with the vocabulary, the glycans of
# the targets (glycans.pkl) and glycotrans_model.json (seed, epoch, and the corpus_info.json of
# prepare_candycrunch_corpus.py), so the folder can be evaluated on its own

import sys
import time
import os
import json
import pickle
import random
import shutil
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from glycotrans.MSTokenizer import GlycanTranslationData
from glycotrans.MSTokenizer import GlycoBartTokenizer
from transformers import BartForConditionalGeneration, BartConfig

# training/resampled_dataset.py: CandyCrunch's member re-pooling for the MS sentences
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# (PyCharm cannot see the sys.path line above; the import works when the script runs)
# noinspection PyUnresolvedReferences
from resampled_dataset import ResampledSentences, ResampledGlycoBartData

# Get model hyperparameters from command line; those not given are the released GlycoBART's
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'prepared_datasets_full20261109')
defaults = [os.path.join(DATASET_DIR, 'glycobart_models'), 12, 12, 16, 768, 64, 30]
save_dir, num_encoder_layers, num_decoder_layers, num_attention_heads, d_model, batch_size, num_epochs = sys.argv[1:8] + defaults[len(sys.argv[1:8]):]
save_dir = os.path.abspath(save_dir)
num_encoder_layers = int(num_encoder_layers)
num_decoder_layers = int(num_decoder_layers)
num_attention_heads = int(num_attention_heads)
d_model = int(d_model)
batch_size = int(batch_size)
num_epochs = int(num_epochs)
seeds = [int(seed) for seed in sys.argv[8].split(',')] if len(sys.argv) > 8 else [456] # 123, 456, 789,999

print(f"num_encoder_layers = {num_encoder_layers}")
print(f"num_decoder_layers = {num_decoder_layers}")
print(f"num_attention_heads = {num_attention_heads}")
print(f"model_dimension = {d_model}")
print(f"batch_size = {batch_size}")
print(f"num_epochs = {num_epochs}")
print(f"seeds = {seeds}")

# Set directories
saveDir = save_dir                                 # Trained models will be saved in the save_dir mentioned in the command line
print(f"Output will be saved in = {saveDir}")

# The corpus of prepare_candycrunch_corpus.py: the working directory's, else the default dataset's
if not os.path.exists('vocab_glycobart.txt'):
    os.chdir(os.path.join(DATASET_DIR, 'corpus_glycobart'))
print(f"Corpus = {os.getcwd()}")

# Specify the path where the vocab_glycobart.txt file was saved from PrepareTensors.ipynb
vocab_txt = 'vocab_glycobart.txt'
with open(vocab_txt, 'r') as file:
    vocab_list = file.read().splitlines()
# Use the vocabulary to create a tokenizer
tokenizer = GlycoBartTokenizer(vocab_list, max_seq_length=512)

# Spectra: avg (default) re-pools each input from its member spectra at every draw; fixed reads input_corpus.pt
resample = os.environ.get('GLYCOTRANS_RESAMPLE', 'avg')
if resample not in ('avg', 'fixed'):
    sys.exit(f"GLYCOTRANS_RESAMPLE must be avg or fixed, not {resample!r}")
print(f"resample = {resample}")

# Load input and output tokens
input_corpus_path = 'input_corpus.pt'              # Specify the path where input_corpus.pt file was saved from PrepareTensors.ipynb
output_corpus_path = 'output_corpus.pt'            # Specify the path where output_corpus.pt file was saved from PrepareTensors.ipynb
output_corpus = torch.load(output_corpus_path)

pad_token_id = tokenizer.vocab[tokenizer.special_tokens['pad_token']]
eos_token_id = tokenizer.vocab[tokenizer.special_tokens['eos_token']]

if resample == 'avg':
    if not os.path.exists('resample_inputs.pkl'):
        sys.exit("No resample_inputs.pkl in the corpus: run training/prepare_candycrunch_corpus.py again (or set GLYCOTRANS_RESAMPLE=fixed)")
    with open('resample_inputs.pkl', 'rb') as file:
        sentences = ResampledSentences(pickle.load(file), tokenizer)
    if len(sentences) != len(output_corpus["token_ids"]):
        sys.exit(f"resample_inputs.pkl has {len(sentences)} inputs, output_corpus.pt {len(output_corpus['token_ids'])}: run prepare_candycrunch_corpus.py again")
    dataset = ResampledGlycoBartData(sentences, output_corpus, pad_token_id, eos_token_id)
else:
    input_corpus = torch.load(input_corpus_path)
    dataset = GlycanTranslationData(input_corpus, output_corpus, pad_token_id, eos_token_id)

# corpus_info.json of prepare_candycrunch_corpus.py, saved with each model
corpus_info = json.load(open('corpus_info.json')) if os.path.exists('corpus_info.json') else {}


def set_seed(seed):
    # As CandyCrunch's training_script.py
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# The glycans of the targets (glycans.pkl of prepare_candycrunch_corpus.py)
glycans_file = 'glycans.pkl'

def save_model_files(directory, seed, epoch):
    # The vocabulary, the glycans of the targets and what the model is, so the folder can be evaluated on its own
    shutil.copy(vocab_txt, os.path.join(directory, vocab_txt))
    if os.path.exists(glycans_file):
        shutil.copy(glycans_file, os.path.join(directory, glycans_file))
    info = {**corpus_info, "model": "GlycoBART", "seed": seed, "epoch": epoch, "epochs": num_epochs, "batch_size": batch_size,
            "learning_rate": 1e-5, "vocab": vocab_txt, "glycans": glycans_file, "resample": resample}
    with open(os.path.join(directory, 'glycotrans_model.json'), 'w') as file:
        json.dump(info, file, indent=1)


for seed in seeds:
    print(f"\n=== seed {seed} ===")
    set_seed(seed)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))

    # Create GlycoBart model (the released GlycoBART's config.json: the authors' arguments, which BartConfig keeps but does not use
    # for num_encoder_layers, num_decoder_layers and dropout_rate, and its own names, which set the model)
    config = BartConfig(
        # Basic configuration
        vocab_size=tokenizer.vocab_size,    # Your vocabulary size
        d_model=d_model,               # Size of embeddings
        num_attention_heads=num_attention_heads,    # Number of attention heads
        num_encoder_layers=num_encoder_layers,     # Number of encoder layers
        num_decoder_layers=num_decoder_layers,     # Number of decoder layers
        encoder_attention_heads=num_attention_heads,
        decoder_attention_heads=num_attention_heads,
        encoder_layers=num_encoder_layers,
        decoder_layers=num_decoder_layers,
        encoder_ffn_dim=4*d_model,      # Dimension of encoder feed-forward networks
        decoder_ffn_dim=4*d_model,      # Dimension of decoder feed-forward networks

        # Positional encodings
        max_position_embeddings=tokenizer.max_seq_length,

        # Regularization
        dropout_rate=0.1,          # Dropout rate for BART
        dropout=0.1,

        # Special tokens - if you have defined special tokens in your tokenizer, you need to configure their ids here
        bos_token_id=tokenizer.vocab[tokenizer.special_tokens['bos_token']],
        eos_token_id=tokenizer.vocab[tokenizer.special_tokens['eos_token']],
        pad_token_id=tokenizer.vocab[tokenizer.special_tokens['pad_token']],
        unk_token_id=tokenizer.vocab[tokenizer.special_tokens['unk_token']],
        mask_token_id=tokenizer.vocab[tokenizer.special_tokens['mask_token']],
        decoder_start_token_id=tokenizer.vocab[tokenizer.special_tokens['eos_token']]
        )

    model = BartForConditionalGeneration(config)

    # Use DataParallel to use multiple GPUs

    # Check if multiple GPUs are available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using {torch.cuda.device_count()} GPUs for training")
    else:
        device = torch.device("cpu")
        print("Using CPU for training")

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    model.to(device)

    # Define the optimizer
    optimizer = optim.AdamW(model.parameters(), lr=1e-5)

    # Training
    model.train()

    # Training loop
    for epoch in range(num_epochs):
        start_time_epoch = time.time()  # Start time for the epoch
        total_loss = 0.0

        for batch in dataloader:

            optimizer.zero_grad()

            # Ensure each tensor in the batch is on the correct device
            batch = {k: v.to(device) for k, v in batch.items()}

            # Forward pass and compute loss
            outputs = model(**batch)
            loss = outputs.loss

            # Sum the loss if using DataParallel
            if torch.cuda.device_count() > 1:
                loss = loss.sum()

            total_loss += loss.item()

            # Backward pass and optimizer step
            loss.backward()
            optimizer.step()

        # Calculate average loss and elapsed time for the epoch
        avg_loss = total_loss / len(dataloader)
        elapsed_time_epoch = time.time() - start_time_epoch

        print(f"Seed {seed} - Epoch {epoch + 1}/{num_epochs} - Avg Loss: {avg_loss:.4f} - Time: {elapsed_time_epoch:.2f}s")

        # Save the trained model of the last epoch only
        if epoch + 1 == num_epochs:
            save_directory = os.path.join(saveDir, f'SD{seed}', f'epoch_{epoch+1}')
            os.makedirs(save_directory, exist_ok=True)  # Ensure the directory exists

            model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
            model_to_save.save_pretrained(save_directory)
            save_model_files(save_directory, seed, epoch + 1)

    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
