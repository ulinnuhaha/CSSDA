#!/usr/bin/env python
# coding: utf-8
"""

Usage examples:
  # Indonesian dataset with IndoBERT
  python main.py --model_name indobenchmark/indobert-base-p1 \
                 --train_data dataset/indonesia/training_data.csv \
                 --test_data dataset/indonesia/testing_data.csv \
                 --output_dir Saves/indobert \
                 --num_classes 3 --num_train_epochs 5 \
                 --max_seq_length 132 --ratio 0.25 \
                 --language indonesia --seed 42

  # Indonesian dataset with RoBERTa
  python main.py --model_name cahya/roberta-base-indonesian-522M \
                 --train_data dataset/indonesia/training_data.csv \
                 --test_data dataset/indonesia/testing_data.csv \
                 --output_dir Saves/roberta \
                 --num_classes 3 --num_train_epochs 5 \
                 --max_seq_length 132 --ratio 0.5 \
                 --language indonesia --seed 44

  # English dataset with BERT
  python main.py --model_name google-bert/bert-base-cased \
                 --train_data dataset/english/training_data_en.csv \
                 --test_data dataset/english/testing_data_en.csv \
                 --output_dir Saves/english \
                 --num_classes 2 --num_train_epochs 5 \
                 --max_seq_length 132 --ratio 0.25 \
                 --language english --seed 42
"""

import numpy as np
import random
import torch
import argparse

from utils.data import Dataset
from CSSDA.run_cssda import TrainModel

def parse_arguments():
    """
    Parse command-line arguments for dataset paths, model configuration,
    and training hyperparameters.

    Returns:
        args : Namespace object containing all argument values.
    """
    parser = argparse.ArgumentParser(
        description="Semi-supervised GAN-based text classification training pipeline."
    )

    # ---- Model & Data ----
    parser.add_argument('--model_name', type=str, required=True,
                        help='HuggingFace model identifier (BERT or RoBERTa variant).')
    parser.add_argument('--train_data', type=str, required=True,
                        help='Path to the training CSV file.')
    parser.add_argument('--test_data', type=str, required=True,
                        help='Path to the testing CSV file.')
    parser.add_argument('--language', type=str, required=True,
                        help='Language of the dataset (e.g., "indonesia", "english").')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Root directory for saving model outputs and results.')
    parser.add_argument('--num_classes', type=int, required=True,
                        help='Number of target classes.')

    # ---- Hyperparameters ----
    parser.add_argument('--num_hidden_layers', type=int, default=1,
                        help='Number of hidden layers in the Generator and Discriminator (default: 1).')
    parser.add_argument('--dropout_rate', type=float, default=0.2,
                        help='Dropout rate for the Generator and Discriminator (default: 0.2).')
    parser.add_argument('--learning_rate', type=float, default=5e-5,
                        help='AdamW learning rate for all models (default: 5e-5).')
    parser.add_argument('--num_train_epochs', type=int, default=5,
                        help='Number of training epochs (default: 5).')
    parser.add_argument('--max_seq_length', type=int, default=64,
                        help='Maximum token sequence length for the Transformer (default: 64).')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training and evaluation (default: 64).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42).')
    parser.add_argument('--ratio', type=float, default=0.5,
                        help='Ratio of labeled to unlabeled training samples (default: 0.5).')

    return parser.parse_args()


def main():
    # ---- Parse arguments ----
    args = parse_arguments()

    # ---- Global reproducibility ----
    # Seeds are set here for numpy and Python random; each TrainModel class
    # also sets torch seeds internally using the same seed value.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- Build dataloaders ----
    # Dataset splits the training CSV into labeled / unlabeled subsets based
    # on args.ratio and returns five dataloaders:
    #   train_dataloader          : mixed labeled + unlabeled (used by CSSDA and GAN-BERT)
    #   val_dataloader            : validation set
    #   test_dataloader           : held-out test set
    #   labeled_train_dataloader  : labeled-only subset (used by GAN-BElectra)
    #   unlabeled_train_dataloader: unlabeled-only subset (used by GAN-BElectra)
    dataset = Dataset(
        model_name=args.model_name,
        train_data=args.train_data,
        test_data=args.test_data,
        num_classes=args.num_classes,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        ratio=args.ratio,
        language=args.language,
        seed=args.seed,
    )
    (train_dataloader,
     val_dataloader,
     test_dataloader,
     labeled_train_dataloader,
     unlabeled_train_dataloader) = dataset.initialize()

    # Shared keyword arguments passed to every training class
    shared_kwargs = dict(
        model_name=args.model_name,
        test_data=test_dataloader,
        val_data=val_dataloader,
        num_classes=args.num_classes,
        ratio=args.ratio,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
        num_hidden_layers=args.num_hidden_layers,
        dropout_rate=args.dropout_rate,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
    )

    # ====================================================================
    # Run CSSDA
    # Uses the mixed train_dataloader (labeled + unlabeled batches together,
    # distinguished at batch level via b_label_mask).
    # ====================================================================
    print('\n' + '='*60)
    print('Starting CSSDA training...')
    print('='*60)
    TrainModel(train_data=train_dataloader, **shared_kwargs)
    print('CSSDA training complete.')




if __name__ == '__main__':
    main()
