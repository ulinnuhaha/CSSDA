#!/usr/bin/env python
# coding: utf-8
"""
CSSDA: Conditional Semi-Supervised Data Augmentation for Low-Resource Spam Message Detection

Architecture Overview:
  - Transformer (BERT/RoBERTa): Encodes input text into contextual embeddings.
  - Generator: Given a Transformer hidden state, predicts a pseudo-label for
    unlabeled data and produces a fake latent variable via label-embedding
    element-wise multiplication.
  - Discriminator: A semi-supervised classifier that distinguishes real labeled
    samples from generator-produced fake ones, using an extra "fake" output class.
  - Label Embeddings (var_le): Learnable per-class embedding vectors used to
    condition the latent space for both labeled and unlabeled samples.

Acknowledgement:
This implementation was inspired by the GAN-BERT implementation by CRUX82.
Original repository: https://github.com/crux82/ganbert-pytorch
License: Apache License 2.0

"""

import torch
import torch.nn.functional as F
import random
import numpy as np
import time
import datetime
import torch.nn as nn
from transformers import AutoConfig, BertModel, BertConfig, RobertaConfig, RobertaModel
from torch.autograd import Variable
from sklearn.metrics import precision_score, recall_score, f1_score, balanced_accuracy_score
from matplotlib.pylab import plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from itertools import cycle
import os
from sklearn.metrics import confusion_matrix
import seaborn as sns


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    """
    Predicts a pseudo-label for unlabeled data from its Transformer pooler output.

    Architecture: MLP with LeakyReLU activations → linear classification head.
    The output logits are used to:
      (a) assign a pseudo-label to unlabeled samples via argmax, and
      (b) drive the generator's unsupervised loss term.

    Args:
        input_size   : Dimensionality of the Transformer pooler output (768 for BERT-base).
        output_size  : Width of the final MLP output (should match hidden_size).
        hidden_sizes : List of hidden layer widths between input and output.
        dropout_rate : Dropout probability applied after each hidden layer.
        num_classes  : Number of real target classes (NOT including the fake class).
    """
    def __init__(self, input_size=100, output_size=512, hidden_sizes=[512], dropout_rate=0.1, num_classes=2):
        super(Generator, self).__init__()
        layers = []
        self.input_dropout = nn.Dropout(p=0.1)
        hidden_sizes = [input_size] + hidden_sizes
        for i in range(len(hidden_sizes)-1):
            layers.extend([nn.Linear(hidden_sizes[i], hidden_sizes[i+1]), nn.Dropout(dropout_rate), nn.LeakyReLU(0.2, inplace=True)])

        layers.append(nn.Linear(hidden_sizes[-1], output_size))
        self.layers = nn.Sequential(*layers)
        # Classification head: maps last hidden state → per-class logits
        self.logit = nn.Linear(hidden_sizes[-1], num_classes)

    def forward(self, input):
        """
        Args:
            input : Transformer pooler output, shape (batch, input_size).
        Returns:
            logits: Per-class scores, shape (batch, num_classes).
        """
        output_rep = self.layers(input)
        logits = self.logit(output_rep)
        return logits


# ---------------------------------------------------------------------------
# Discriminator
# ---------------------------------------------------------------------------

class Discriminator(nn.Module):
    """
    Semi-supervised discriminator that classifies latent representations into
    (num_labels + 1) classes: the real target classes plus one extra "fake" class.

    The last column of logits/probabilities always corresponds to the fake class.
    Training uses:
      - Supervised cross-entropy on labeled (real) samples (first num_labels logits).
      - Unsupervised loss on both real and fake samples via the fake-class probability.

    Args:
        input_size   : Dimensionality of the input latent vector.
        hidden_sizes : List of hidden layer widths.
        num_labels   : Number of real target classes.
        dropout_rate : Dropout probability applied at input and after each hidden layer.
    """
    def __init__(self, input_size=512, hidden_sizes=[512], num_labels=2, dropout_rate=0.1):
        super(Discriminator, self).__init__()
        self.input_dropout = nn.Dropout(p=dropout_rate)
        layers = []
        hidden_sizes = [input_size] + hidden_sizes
        for i in range(len(hidden_sizes)-1):
            l1 = nn.Linear(hidden_sizes[i], hidden_sizes[i+1])
            l4 = nn.LeakyReLU(0.2, inplace=True)
            l5 = nn.Dropout(dropout_rate)
            layers = [l1, l4, l5]
        self.layers = nn.Sequential(*layers)
        # Output head: num_labels real classes + 1 fake class
        self.logit = nn.Linear(hidden_sizes[-1], num_labels+1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, input_rep):
        """
        Args:
            input_rep : Latent representation, shape (batch, input_size).
        Returns:
            last_rep : Final hidden representation (used for feature matching).
            logits   : Raw scores for all (num_labels + 1) classes.
            probs    : Softmax probabilities, shape (batch, num_labels + 1).
        """
        input_rep = self.input_dropout(input_rep)
        last_rep = self.layers(input_rep)
        logits = self.logit(last_rep)
        probs = self.softmax(logits)
        return last_rep, logits, probs


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def LSE(before_softmax_output):
    """
    LogSumExp (LSE) over all elements of a tensor.

    Used in the unsupervised loss terms for both the generator and discriminator
    to approximate log p(y ∈ {real classes}) from the output logits/probabilities.

    Args:
        before_softmax_output : Unnormalized scores or probabilities (any shape).
    Returns:
        Scalar LSE value.
    """
    exp = torch.exp(before_softmax_output)
    sum_exp = torch.sum(exp)
    log_sum_exp = torch.log(sum_exp)
    return log_sum_exp


def format_time(elapsed):
    """Convert elapsed time in seconds to a human-readable hh:mm:ss string."""
    elapsed_rounded = int(round((elapsed)))
    return str(datetime.timedelta(seconds=elapsed_rounded))


def eval_metrics(true_labels, predictions):
    """
    Compute weighted classification metrics from per-batch label arrays.

    Flattens the list of per-batch label arrays into a single array
    before computing metrics.

    Args:
        true_labels : List of label arrays (one per batch), each shape (batch,) or (batch, 1).
        predictions : 1-D numpy array of predicted class indices.
    Returns:
        acc  : Balanced accuracy.
        pres : Weighted precision.
        rec  : Weighted recall.
        f1   : Weighted F1 score.
    """
    real_value = []
    for i in range(len(true_labels)):
        truel = true_labels[i]
        if len(truel) > 1:
            for i in truel:
                ori_lab = truel[i]
                real_value.append(ori_lab)
        else:
            truel = list(truel)
            real_value = real_value + truel

    acc  = balanced_accuracy_score(real_value, predictions)
    pres = precision_score(real_value, predictions, average='weighted')
    rec  = recall_score(real_value, predictions, average='weighted')
    f1   = f1_score(real_value, predictions, average='weighted')
    return acc, pres, rec, f1


# ---------------------------------------------------------------------------
# Training Entry Point
# ---------------------------------------------------------------------------

class TrainModel():
    """
    Orchestrates the full CSSDA training loop:
      1. Encode input with a fine-tuned Transformer (BERT or RoBERTa).
      2. Use the Generator to produce pseudo-labels and fake latent vectors
         for unlabeled samples (identified by b_label_mask == False).
      3. Construct real latent vectors for labeled samples via label-embedding
         element-wise multiplication: z_real = h ⊙ embed(y).
      4. Train the Discriminator with supervised + unsupervised losses.
      5. Train the Generator with a feature-matching + unsupervised loss.
      6. Evaluate on validation set each epoch; run final test evaluation.
      7. Save training curves, ROC/AUC, confusion matrix, and metrics to disk.

    Args:
        model_name        : HuggingFace model identifier (BERT or RoBERTa variant).
        train_data        : DataLoader yielding (input_ids, mask, labels, label_mask).
        test_data         : DataLoader for final evaluation.
        val_data          : DataLoader for per-epoch validation.
        num_classes       : Number of real target classes.
        ratio             : Labeled-to-unlabeled ratio (used in output directory name).
        max_seq_length    : Maximum token sequence length.
        batch_size        : Batch size.
        seed              : Random seed for reproducibility.
        output_dir        : Root directory for saving results and plots.
        num_hidden_layers : Number of hidden layers in Generator and Discriminator.
        dropout_rate      : Dropout rate for both Generator and Discriminator.
        learning_rate     : AdamW learning rate.
        num_train_epochs  : Number of training epochs.
    """
    def __init__(self, model_name, train_data=None, test_data=None, val_data=None,
                 num_classes=3, ratio=0.5, max_seq_length=64, batch_size=64,
                 seed=42, output_dir=None, num_hidden_layers=1,
                 dropout_rate=0.2, learning_rate=5e-5, num_train_epochs=5):

        self.train_dataloader = train_data
        self.val_dataloader   = val_data
        self.test_dataloader  = test_data
        self.model_name       = model_name
        self.num_classes      = num_classes
        self.model_type       = output_dir.split('/')[-1]
        self.output_dir       = f'{output_dir}/ratio_of_{str(ratio)}/CSSDA/seed_{str(seed)}'
        self.ratio            = ratio
        self.max_seq_length   = max_seq_length
        self.batch_size       = batch_size
        self.seed             = seed
        self.num_hidden_layers = num_hidden_layers
        self.dropout_rate     = dropout_rate
        self.learning_rate    = learning_rate
        self.num_train_epochs = num_train_epochs

        # ---- Reproducibility ----
        seed_val = self.seed
        random.seed(seed_val)
        np.random.seed(seed_val)
        torch.manual_seed(seed_val)

        # ---- Output Directory ----
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # ---- Model Configuration ----
        config = AutoConfig.from_pretrained(self.model_name)

        # Select BERT or RoBERTa backbone based on model name
        if 'roberta' in self.model_name.lower():
            configuration = RobertaConfig.from_pretrained(self.model_name)
            model = RobertaModel(configuration)
        else:
            configuration = BertConfig.from_pretrained(self.model_name)
            model = BertModel(configuration)

        transformer = model.from_pretrained(self.model_name)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        hidden_size = int(config.hidden_size)  # typically 768 for base models

        # Hidden layer widths are uniform and match the Transformer hidden size
        hidden_levels_g = [hidden_size for i in range(0, self.num_hidden_layers)]
        hidden_levels_d = [hidden_size for i in range(0, self.num_hidden_layers)]

        # ---- Instantiate Generator and Discriminator ----
        generator = Generator(
            input_size=768,
            output_size=hidden_size,
            hidden_sizes=hidden_levels_g,
            dropout_rate=self.dropout_rate,
            num_classes=self.num_classes,
        )
        discriminator = Discriminator(
            input_size=hidden_size,
            hidden_sizes=hidden_levels_d,
            dropout_rate=self.dropout_rate,
            num_labels=self.num_classes,
        )

        # ---- Learnable Label Embeddings ----
        # One embedding vector per class (shape: num_classes × hidden_size).
        # Used to condition latent representations: z = h ⊙ embed(label).
        var_le = Variable(torch.rand(self.num_classes, 768, requires_grad=True)).to(device)

        # ---- Optimizers ----
        # Discriminator optimizer also fine-tunes the Transformer end-to-end.
        transformer_vars = [i for i in transformer.parameters()]
        d_vars = transformer_vars + [v for v in discriminator.parameters()]
        g_vars = [v for v in generator.parameters()]

        dis_optimizer = torch.optim.AdamW(d_vars, lr=self.learning_rate, eps=1e-8)
        gen_optimizer = torch.optim.AdamW(g_vars, lr=self.learning_rate, eps=1e-8)

        # ---- Loss Functions ----
        criterionD = nn.CrossEntropyLoss()  # supervised classification loss for discriminator
        criterionG = nn.MSELoss()           # feature-matching loss for generator

        print_each_n_step = 10

        # ---- Tracking Lists ----
        training_stats    = []
        train_loss_d_list = []
        train_loss_g_list = []
        val_loss_list     = []
        val_acc_list      = []

        total_t0 = time.time()

        # ====================================================================
        # TRAINING LOOP
        # ====================================================================
        for epoch_i in range(0, self.num_train_epochs):
            print("")
            print('======== Epoch {:} / {:} ========'.format(epoch_i + 1, self.num_train_epochs))
            print('Training...')

            t0 = time.time()
            tr_g_loss = 0
            tr_d_loss = 0

            # Switch all sub-models to training mode
            transformer.train().to(device)
            generator.train().to(device)
            discriminator.train().to(device)

            for step, batch in enumerate(self.train_dataloader):
                if step % print_each_n_step == 0 and not step == 0:
                    elapsed = format_time(time.time() - t0)
                    print('  Batch {:>5,}  of  {:>5,}.    Elapsed: {:}.'.format(step, len(self.train_dataloader), elapsed))

                # Unpack batch
                # b_label_mask: bool tensor — True for labeled samples, False for unlabeled
                b_input_ids  = batch[0].to(device)
                b_input_mask = batch[1].to(device)
                b_labels     = batch[2].to(device)
                b_label_mask = batch[3].to(device)

                # ------------------------------------------------------------
                # FAKE LATENT (unlabeled samples)
                # The Generator assigns a pseudo-label to each unlabeled sample
                # and conditions the hidden state with its label embedding:
                #   z_fake = h ⊙ embed(ŷ)
                # ------------------------------------------------------------
                b_input_ids_f  = b_input_ids[~b_label_mask, :]   # unlabeled input ids
                b_input_mask_f = b_input_mask[~b_label_mask, :]  # unlabeled attention masks

                # Encode unlabeled samples; model_outputs[-1] is the pooler output
                model_outputs = transformer(b_input_ids_f, attention_mask=b_input_mask_f)
                hidden_states = model_outputs[-1]

                # Generator predicts pseudo-labels for unlabeled samples
                gen_rep = generator(hidden_states)
                _, fake_label = torch.max(gen_rep, 1)

                # Retrieve the label embedding for each predicted pseudo-label
                embed_label = torch.index_select(var_le, 0, fake_label)

                # Element-wise conditioning: fake latent = hidden ⊙ label_embed
                fake_lat = hidden_states.mul(embed_label)

                # ------------------------------------------------------------
                # REAL LATENT (labeled samples)
                # Condition labeled hidden states with ground-truth label embeddings:
                #   z_real = h ⊙ embed(y)
                # ------------------------------------------------------------
                b_input_ids_r  = b_input_ids[b_label_mask, :]
                b_input_mask_r = b_input_mask[b_label_mask, :]
                real_batch_size = b_input_ids_r.shape[0]

                # Encode labeled samples; model_outputs[-1] is the pooler output
                model_outputs = transformer(b_input_ids_r, attention_mask=b_input_mask_r)
                hidden_states = model_outputs[-1]

                real_label  = b_labels[b_label_mask, :]
                real_label  = torch.squeeze(real_label, 1)
                embed_label = torch.index_select(var_le, 0, real_label)

                # Element-wise conditioning: real latent = hidden ⊙ label_embed
                real_lat = hidden_states.mul(embed_label)

                # ------------------------------------------------------------
                # DISCRIMINATOR FORWARD PASS
                # Concatenate real and fake latents, then split outputs back.
                # ------------------------------------------------------------
                discriminator_input = torch.cat([real_lat, fake_lat], dim=0)
                features, logits, probs = discriminator(discriminator_input)

                features_list    = torch.split(features, real_batch_size)
                D_real_features  = features_list[0]
                D_fake_features  = features_list[1]

                logits_list  = torch.split(logits, real_batch_size)
                D_real_logits = logits_list[0]
                D_fake_logits = logits_list[1]

                probs_list   = torch.split(probs, real_batch_size)
                D_real_probs = probs_list[0]
                D_fake_probs = probs_list[1]

                # ------------------------------------------------------------
                # GENERATOR LOSS
                # 1. Unsupervised loss: encourage fake samples to look real
                #    (i.e., low probability mass on the last "fake" column).
                # 2. Feature-matching loss: align fake feature statistics with
                #    real feature statistics to prevent mode collapse.
                # ------------------------------------------------------------
                g_un_loss = (
                    -0.5 * torch.mean(LSE(D_fake_probs[:, -1]))
                    + 0.5 * torch.mean(F.softplus(LSE(D_fake_probs[:, -1]), 1), 0)
                )
                feature_fake = torch.mean(D_fake_features, 0)
                feature_real = torch.mean(D_real_features, 0)
                g_feat_mat_loss = criterionG(feature_fake, feature_real.detach())

                g_loss = g_feat_mat_loss + g_un_loss

                # ------------------------------------------------------------
                # DISCRIMINATOR LOSS
                # 1. Supervised: cross-entropy on labeled samples (real classes only,
                #    excluding the fake column).
                # 2. Unsupervised real: real samples should not be classified as fake.
                # 3. Unsupervised fake: fake samples should be classified as fake.
                # ------------------------------------------------------------
                logits = D_real_logits[:, 0:-1]  # exclude the fake class column
                D_L_Supervised = criterionD(logits, real_label)

                D_L_unsupervised1U = (
                    -0.5 * torch.mean(LSE(D_real_probs[:, -1]))
                    + 0.5 * torch.mean(F.softplus(LSE(D_real_probs[:, -1]), 1))
                )
                D_L_unsupervised2U = 0.5 * torch.mean(F.softplus(LSE(D_fake_probs[:, -1]), 1))

                d_loss = D_L_Supervised + D_L_unsupervised1U + D_L_unsupervised2U

                # ------------------------------------------------------------
                # BACKPROPAGATION
                # retain_graph=True is required because g_loss and d_loss share
                # part of the computation graph (discriminator outputs).
                # Gradient clipping stabilises Transformer fine-tuning.
                # ------------------------------------------------------------
                gen_optimizer.zero_grad()
                dis_optimizer.zero_grad()

                g_loss.backward(retain_graph=True)
                d_loss.backward()

                torch.nn.utils.clip_grad_norm_(transformer.parameters(), 1.0)

                gen_optimizer.step()
                dis_optimizer.step()

                tr_g_loss += g_loss.item()
                tr_d_loss += d_loss.item()

            # Per-epoch average losses
            avg_train_loss_g = tr_g_loss / len(self.train_dataloader)
            avg_train_loss_d = tr_d_loss / len(self.train_dataloader)
            train_loss_g_list.append(avg_train_loss_g)
            train_loss_d_list.append(avg_train_loss_d)

            training_time = format_time(time.time() - t0)

            print("")
            print("  Average training loss generator    : {0:.3f}".format(avg_train_loss_g))
            print("  Average training loss discriminator: {0:.3f}".format(avg_train_loss_d))
            print("  Training epoch took: {:}".format(training_time))

            # ================================================================
            # VALIDATION
            # At inference time, the Generator assigns a pseudo-label to each
            # sample (same path as unlabeled training samples), and the
            # Discriminator classifies the conditioned latent representation.
            # ================================================================
            print("")
            print("Validation Test...")
            t0 = time.time()

            transformer.eval()
            discriminator.eval()
            generator.eval()

            total_val_loss = 0
            all_preds      = []
            all_labels_ids = []

            for batch in self.val_dataloader:
                b_input_ids  = batch[0].to(device)
                b_input_mask = batch[1].to(device)
                b_labels     = batch[2].to(device)

                with torch.no_grad():
                    # Encode with Transformer; pooler output via model_outputs[-1]
                    model_outputs = transformer(b_input_ids, attention_mask=b_input_mask)
                    hidden_states = model_outputs[-1]

                    # Generator assigns a pseudo-label for conditioning
                    gen_rep = generator(hidden_states)
                    _, fake_label_v = torch.max(gen_rep, 1)

                    embed_label_v = torch.index_select(var_le, 0, fake_label_v)
                    fake_lat_v    = hidden_states.mul(embed_label_v)

                    # Discriminator classifies the conditioned latent
                    _, tlogits, probs = discriminator(fake_lat_v)
                    filtered_logits   = tlogits[:, 0:-1]  # exclude fake class column

                    total_val_loss += criterionD(filtered_logits, b_labels.squeeze(1))

                _, preds = torch.max(filtered_logits, 1)
                all_preds      += preds.detach().cpu()
                all_labels_ids += b_labels.detach().cpu()

            all_preds      = torch.stack(all_preds).numpy()
            all_labels_ids = torch.stack(all_labels_ids).numpy()
            val_accuracy   = np.sum(all_preds == all_labels_ids.squeeze(1)) / len(all_preds)

            avg_val_loss = total_val_loss / len(self.val_dataloader)
            avg_val_loss = avg_val_loss.item()
            test_time    = format_time(time.time() - t0)

            print("  Val Accuracy: {0:.3f}".format(val_accuracy))
            print("  Val Loss    : {0:.3f}".format(avg_val_loss))
            print("  Val took    : {:}".format(test_time))

            training_stats.append({
                'epoch'                      : epoch_i + 1,
                'Training Loss generator'    : avg_train_loss_g,
                'Training Loss discriminator': avg_train_loss_d,
                'Valid Loss'                 : avg_val_loss,
                'Valid Accur'                : val_accuracy,
                'Training Time'              : training_time,
                'Valid Time'                 : test_time,
            })
            val_acc_list.append(val_accuracy)
            val_loss_list.append(avg_val_loss)

        total_training_time = time.time() - total_t0

        # ====================================================================
        # TRAINING CURVES
        # ====================================================================
        epochs = range(1, self.num_train_epochs + 1)

        # Validation Accuracy
        plt.figure()
        plt.plot(epochs, val_acc_list, marker='o')
        plt.title("Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.grid()
        plt.savefig(os.path.join(self.output_dir, "val_accuracy.png"))
        plt.close()

        # Validation Loss
        plt.figure()
        plt.plot(epochs, val_loss_list, marker='o')
        plt.title("Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid()
        plt.savefig(os.path.join(self.output_dir, "val_loss.png"))
        plt.close()

        # Generator and Discriminator Training Loss
        plt.figure()
        plt.plot(epochs, train_loss_d_list, label="Discriminator Loss")
        plt.plot(epochs, train_loss_g_list, label="Generator Loss")
        plt.title("Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid()
        plt.savefig(os.path.join(self.output_dir, "training_loss.png"))
        plt.close()

        # ====================================================================
        # TEST EVALUATION
        # ====================================================================
        all_preds      = []
        all_labels_ids = []
        total_test_loss = 0

        test_start_time = time.time()

        for batch in self.test_dataloader:
            b_input_ids  = batch[0].to(device)
            b_input_mask = batch[1].to(device)
            b_labels     = batch[2].to(device)

            with torch.no_grad():
                # Encode with Transformer; pooler output via model_outputs[-1]
                model_outputs = transformer(b_input_ids, attention_mask=b_input_mask)
                hidden_states = model_outputs[-1]

                # Generator assigns a pseudo-label for conditioning
                gen_rep = generator(hidden_states)
                _, fake_label_t = torch.max(gen_rep, 1)

                embed_label_t = torch.index_select(var_le, 0, fake_label_t)
                fake_lat_t    = hidden_states.mul(embed_label_t)

                # Discriminator classifies the conditioned latent
                _, logits, probs = discriminator(fake_lat_t)
                filtered_logits  = logits[:, 0:-1]  # exclude fake class column

                total_test_loss += criterionD(filtered_logits, b_labels.squeeze(1))

            _, preds = torch.max(filtered_logits, 1)
            all_preds      += preds.detach().cpu()
            all_labels_ids += b_labels.detach().cpu()

        all_preds      = torch.stack(all_preds).numpy()
        all_labels_ids = torch.stack(all_labels_ids).numpy()
        test_accuracy  = np.sum(all_preds == all_labels_ids.squeeze(1)) / len(all_preds)

        acc, pres, rec, f1 = eval_metrics(all_labels_ids, all_preds)

        avg_test_loss = total_test_loss / len(self.test_dataloader)
        avg_test_loss = avg_test_loss.item()

        print("  Test Accuracy: {0:.3f}".format(test_accuracy))
        print("  Test Loss    : {0:.3f}".format(avg_test_loss))

        total_test_time = time.time() - test_start_time
        total_runtime   = time.time() - total_t0

        # ====================================================================
        # ROC / AUC and CONFUSION MATRIX (3-class only)
        # ====================================================================
        if self.num_classes == 3:
            y_test = label_binarize(all_labels_ids, classes=[0, 1, 2])
            y_pred = label_binarize(all_preds, classes=[0, 1, 2])
            fpr, tpr, roc_auc = {}, {}, {}
            for i in range(3):
                fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_pred[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])

            colors  = cycle(['blue', 'red', 'green'])
            classes = ("Normal", "Spam", "Promo")
            for i, color in zip(range(3), colors):
                plt.plot(fpr[i], tpr[i], color=color, lw=2,
                         label='ROC curve of {0} class (area = {1:0.2f})'.format(classes[i], roc_auc[i]))
            plt.plot([0, 1], [0, 1], 'k--', lw=2)
            plt.xlim([-0.05, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC)')
            plt.legend(loc="lower right")
            plt.savefig(os.path.join(self.output_dir, "roc_curve.png"))
            plt.close()

            cm = confusion_matrix(all_labels_ids.squeeze(1), all_preds)
            plt.figure(figsize=(6, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Normal", "Spam", "Promo"],
                        yticklabels=["Normal", "Spam", "Promo"])
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.title("Confusion Matrix")
            plt.savefig(os.path.join(self.output_dir, "confusion_matrix.png"))
            plt.close()

        # ====================================================================
        # SAVE RESULTS TO TEXT FILE
        # ====================================================================
        results_file = os.path.join(self.output_dir, "results.txt")
        with open(results_file, "w") as f:
            f.write("===== TRAINING RESULTS =====\n")
            for stats in training_stats:
                f.write(f"\nEpoch {stats['epoch']}\n")
                f.write(f"Generator Loss:      {stats['Training Loss generator']:.4f}\n")
                f.write(f"Discriminator Loss:  {stats['Training Loss discriminator']:.4f}\n")
                f.write(f"Validation Loss:     {stats['Valid Loss']:.4f}\n")
                f.write(f"Validation Accuracy: {stats['Valid Accur']:.4f}\n")
                f.write(f"Training Time:       {stats['Training Time']}\n")
                f.write(f"Validation Time:     {stats['Valid Time']}\n")

            f.write("\n===== TEST RESULTS =====\n")
            f.write(f"Test Accuracy:     {test_accuracy:.4f}\n")
            f.write(f"Balanced Accuracy: {acc:.4f}\n")
            f.write(f"Precision:         {pres:.4f}\n")
            f.write(f"Recall:            {rec:.4f}\n")
            f.write(f"F1 Score:          {f1:.4f}\n")
            f.write(f"Test Loss:         {avg_test_loss:.4f}\n")

            f.write("\n===== TIME CONSUMPTION =====\n")
            f.write(f"Total Training Time (sec): {total_training_time:.2f}\n")
            f.write(f"Total Test Time (sec):     {total_test_time:.2f}\n")
            f.write(f"Total Runtime (sec):       {total_runtime:.2f}\n")
