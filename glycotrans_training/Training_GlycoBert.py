# Usage: In the command terminal, navigate to the folder in which the TrainGlycoBertFull.py is saved
# Run the below line in the command terminal by specifying the required model parameter
# python TrainGlycoBertFull.py save_dir max_seq_length num_hidden_layers num_attention_heads hidden_size batch_size num_epochs [seeds]
# seeds (optional): comma-separated random seeds, one model each (default 42,123,456,789,999)
# Every argument is optional: those not given are the released GlycoBERT's (huggingface.co/CABSEL/glycobert):
# max_seq_length 512, 12 layers, 12 attention heads, hidden size 768, 50 epochs, saved in
# prepared_datasets_full20261109/glycobert_models; but batch size 64 rather than its 256, which needs more memory than two
# 24 GB GPUs have (DataParallel splits the batch over all visible GPUs; about 11 GB each at 64 on two).
# The corpus files (prepare_candycrunch_corpus.py) are read from the working directory, or from
# prepared_datasets_full20261109/corpus_glycobert when the working directory has none
# Each input is re-pooled from a random subset of its member spectra every time it is drawn, as CandyCrunch's training
# (training_utils.ResampledDataset, --resample-dataset avg), from the corpus' resample_inputs.pkl (training/resampled_dataset.py);
# GLYCOTRANS_RESAMPLE=fixed trains on the fixed pooled spectra of the corpus' tensors instead, as the authors' script
# The model of the last epoch will be saved in save_dir/SD<seed>/output_e<num_epochs>, with the vocabulary, the glycan of
# each class (glycan_classes.pkl) and glycotrans_model.json (seed, epoch, and the corpus_info.json of
# prepare_candycrunch_corpus.py), so the folder can be evaluated on its own

import pickle
import torch
from transformers import BertConfig, BertForSequenceClassification
from glycotrans.MSTokenizer import GlycoBertTokenizer
import torch.optim as optim
import time
import numpy as np
import pandas as pd
import sys
import os
import json
import random
import shutil
from math import ceil

# training/resampled_dataset.py: CandyCrunch's member re-pooling for the MS sentences
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# (PyCharm cannot see the sys.path line above; the import works when the script runs)
# noinspection PyUnresolvedReferences
from resampled_dataset import ResampledSentences, ResampledGlycoBertData

# Get model hyperparameters from command line; those not given are the released GlycoBERT's
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'prepared_datasets_full20261109')
defaults = [os.path.join(DATASET_DIR, 'glycobert_models'), 512, 12, 12, 768, 128, 50]
save_dir, max_seq_length, num_hidden_layers, num_attention_heads, hidden_size, batch_size, num_epochs = sys.argv[1:8] + defaults[len(sys.argv[1:8]):]
save_dir = os.path.abspath(save_dir)
max_seq_length = int(max_seq_length)
num_hidden_layers = int(num_hidden_layers)
num_attention_heads = int(num_attention_heads)
hidden_size = int(hidden_size)
batch_size = int(batch_size)
num_epochs = int(num_epochs)
seeds = [int(seed) for seed in sys.argv[8].split(',')] if len(sys.argv) > 8 else [42, 123, 456, 789, 999]

print(f"max_seq_length = {max_seq_length}")
print(f"num_hidden_layers = {num_hidden_layers}")
print(f"num_attention_heads = {num_attention_heads}")
print(f"hidden_size = {hidden_size}")
print(f"batch_size = {batch_size}")
print(f"num_epochs = {num_epochs}")
print(f"seeds = {seeds}")

# Set directories
saveDir = save_dir                     # Trained models will be saved in the save_dir mentioned in the command line
print(f"Output will be saved in = {saveDir}")

# The corpus of prepare_candycrunch_corpus.py: the working directory's, else the default dataset's
if not os.path.exists('vocab_glycobert.txt'):
    os.chdir(os.path.join(DATASET_DIR, 'corpus_glycobert'))
print(f"Corpus = {os.getcwd()}")

# Specify the path where the vocab_glycobert.txt file was saved from PrepareTensors.ipynb
vocab_txt = 'vocab_glycobert.txt'
with open(vocab_txt, 'r') as file:
    vocab_list = file.read().splitlines()
# Use the vocabulary to create a tokenizer
tokenizer = GlycoBertTokenizer(vocab_list, max_seq_length=512)

print('Vocab size: ', tokenizer.vocab_size)

# Spectra: avg (default) re-pools each input from its member spectra at every draw; fixed reads full_tensor.pt
resample = os.environ.get('GLYCOTRANS_RESAMPLE', 'avg')
if resample not in ('avg', 'fixed'):
    sys.exit(f"GLYCOTRANS_RESAMPLE must be avg or fixed, not {resample!r}")
print(f"resample = {resample}")

labels_file = 'label.pkl'              # Specify the path where label.pkl file was saved from GenerateMSCorpus.ipynb
with open(labels_file, 'rb') as file:
    labels = pickle.load(file)
labels = torch.tensor(labels)

if resample == 'avg':
    if not os.path.exists('resample_inputs.pkl'):
        sys.exit("No resample_inputs.pkl in the corpus: run training/prepare_candycrunch_corpus.py again (or set GLYCOTRANS_RESAMPLE=fixed)")
    with open('resample_inputs.pkl', 'rb') as file:
        sentences = ResampledSentences(pickle.load(file), tokenizer)
    if len(sentences) != len(labels):
        sys.exit(f"resample_inputs.pkl has {len(sentences)} inputs, label.pkl {len(labels)}: run prepare_candycrunch_corpus.py again")
else:
    # Load train tensor
    train_file = 'full_tensor.pt'          # Specify the path where full_tensor.pt file was saved from PrepareTensors.ipynb
    train_tensor = torch.load(train_file)
    input_ids = train_tensor["token_ids"]
    attention_masks = train_tensor["attention_mask"]

# The glycan of each class (glycan_classes.pkl of prepare_candycrunch_corpus.py); its length is the number of classes
classes_file = 'glycan_classes.pkl'
if os.path.exists(classes_file):
    with open(classes_file, 'rb') as file:
        num_labels = len(pickle.load(file))
else:
    num_labels = int(labels.max()) + 1
print('Number of glycan classes: ', num_labels)

# corpus_info.json of prepare_candycrunch_corpus.py, saved with each model
corpus_info = json.load(open('corpus_info.json')) if os.path.exists('corpus_info.json') else {}


def set_seed(seed):
    # As CandyCrunch's training_script.py
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_model_files(directory, seed, epoch):
    # The vocabulary, the glycan of each class and what the model is, so the folder can be evaluated on its own
    shutil.copy(vocab_txt, os.path.join(directory, vocab_txt))
    if os.path.exists(classes_file):
        shutil.copy(classes_file, os.path.join(directory, classes_file))
    info = {**corpus_info, "model": "GlycoBERT", "seed": seed, "epoch": epoch, "epochs": num_epochs, "batch_size": batch_size,
            "learning_rate": 1e-5, "vocab": vocab_txt, "glycans": classes_file, "resample": resample}
    with open(os.path.join(directory, 'glycotrans_model.json'), 'w') as file:
        json.dump(info, file, indent=1)


for seed in seeds:
    print(f"\n=== seed {seed} ===")
    set_seed(seed)

    # Create GlycoBert model
    config = BertConfig(
        vocab_size=tokenizer.vocab_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        hidden_size=hidden_size,
        intermediate_size=4*hidden_size,
        max_position_embeddings=max_seq_length,
        num_labels=num_labels
    )

    model = BertForSequenceClassification(config)

    # Check if multiple GPUs are available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using {torch.cuda.device_count()} GPUs for training")
    else:
        device = torch.device("cpu")
        print("Using CPU for training")

    # Use DataParallel to use multiple GPUs
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    model.to(device)

    # Rest of your training script
    optimizer = optim.AdamW(model.parameters(), lr=1e-5)
    loss_function = torch.nn.CrossEntropyLoss()

    if resample == 'avg':
        data = ResampledGlycoBertData(sentences, labels)
    else:
        data = torch.utils.data.TensorDataset(input_ids, attention_masks, labels)
    dataloader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))

    # Training loop
    for epoch in range(num_epochs):
        total_loss = 0
        total_samples = 0
        correct_predictions = 0
        start_time = time.time()  # Start the timer for the epoch
        model.train()

        for batch in dataloader:
            batch_input_ids, batch_attention_masks, batch_labels = batch
            batch_input_ids = batch_input_ids.to(device)
            batch_attention_masks = batch_attention_masks.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_masks,
                labels=batch_labels
            )

            logits = outputs.logits
            loss = loss_function(logits, batch_labels)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_labels.size(0)
            total_samples += batch_labels.size(0)
            correct_predictions += torch.sum(torch.argmax(logits, dim=1) == batch_labels).item()

        # Calculate average metrics for the epoch
        average_loss = total_loss / total_samples
        accuracy = correct_predictions / total_samples

        end_time = time.time()  # Stop the timer for the epoch
        epoch_time = end_time - start_time  # Calculate the time for the epoch

        # Print or log the metrics and time for the epoch
        print(f"Seed {seed} - Epoch {epoch + 1}/{num_epochs} - Loss: {average_loss:.4f} - Accuracy: {accuracy:.4f} - Time: {epoch_time:.2f} seconds")

        # Save the trained model of the last epoch only
        if epoch + 1 == num_epochs:
            output_dir = os.path.join(saveDir, f'SD{seed}', f'output_e{epoch+1}')

            # Check if model is wrapped with DataParallel
            if isinstance(model, torch.nn.DataParallel):
                model_to_save = model.module
            else:
                model_to_save = model

            # Save the model
            model_to_save.save_pretrained(output_dir)
            save_model_files(output_dir, seed, epoch + 1)

    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
