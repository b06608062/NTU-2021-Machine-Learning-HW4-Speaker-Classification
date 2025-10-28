import csv
import json
import math
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, random_split
from torch.nn.utils.rnn import pad_sequence

from tqdm.auto import tqdm


class myDataset(Dataset):
    def __init__(self, data_dir, segment_len=128):
        self.data_dir = data_dir
        self.segment_len = segment_len

        # Load the mapping from speaker neme to their corresponding id.
        mapping_path = Path(data_dir) / "mapping.json"
        mapping = json.load(mapping_path.open())
        self.speaker2id = mapping["speaker2id"]

        # Load metadata of training data.
        metadata_path = Path(data_dir) / "metadata.json"
        metadata = json.load(open(metadata_path))["speakers"]

        # Get the total number of speaker.
        self.speaker_num = len(metadata.keys())
        self.data = []
        for speaker in metadata.keys():
            for utterances in metadata[speaker]:
                self.data.append([utterances["feature_path"], self.speaker2id[speaker]])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        feat_path, speaker = self.data[index]
        # Load preprocessed mel-spectrogram.
        mel = torch.load(os.path.join(self.data_dir, feat_path))

        # Segmemt mel-spectrogram into "segment_len" frames.
        if len(mel) > self.segment_len:
            # Randomly get the starting point of the segment.
            start = random.randint(0, len(mel) - self.segment_len)
            # Get a segment with "segment_len" frames.
            mel = torch.FloatTensor(mel[start : start + self.segment_len])
        else:
            mel = torch.FloatTensor(mel)
        # Turn the speaker id into long for computing loss later.
        speaker = torch.FloatTensor([speaker]).long()
        return mel, speaker

    def get_speaker_number(self):
        return self.speaker_num


def collate_batch(batch):
    # Process features within a batch.
    """Collate a batch of data."""
    mel, speaker = zip(*batch)
    # Because we train the model batch by batch, we need to pad the features in the same batch to make their lengths the same.
    mel = pad_sequence(
        mel, batch_first=True, padding_value=-20
    )  # pad log 10^(-20) which is very small value.
    # mel: (batch size, length, 40)
    return mel, torch.FloatTensor(speaker).long()


class InferenceDataset(Dataset):
    def __init__(self, data_dir):
        testdata_path = Path(data_dir) / "testdata.json"
        metadata = json.load(testdata_path.open())
        self.data_dir = data_dir
        self.data = metadata["utterances"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        utterance = self.data[index]
        feat_path = utterance["feature_path"]
        mel = torch.load(os.path.join(self.data_dir, feat_path))

        return feat_path, mel


def inference_collate_batch(batch):
    """Collate a batch of data."""
    feat_paths, mels = zip(*batch)

    return feat_paths, torch.stack(mels)


def get_dataloader(data_dir, batch_size, n_workers):
    """Generate dataloader"""
    dataset = myDataset(data_dir)
    speaker_num = dataset.get_speaker_number()
    # Split dataset into training dataset and validation dataset
    trainlen = int(0.9 * len(dataset))
    lengths = [trainlen, len(dataset) - trainlen]
    trainset, validset = random_split(dataset, lengths)

    train_loader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=n_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    valid_loader = DataLoader(
        validset,
        batch_size=batch_size,
        num_workers=n_workers,
        drop_last=True,
        pin_memory=True,
        collate_fn=collate_batch,
    )

    return train_loader, valid_loader, speaker_num


class ConformerConvModule(nn.Module):
    def __init__(self, d_model, kernel_size=31, dropout=0.1):
        super().__init__()
        # LayerNorm in time-major (B, T, d): stabilize stats before conv stack
        self.ln = nn.LayerNorm(d_model)
        # Pointwise conv to expand channels to 2*d for GLU gating
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        # GLU splits channel dim into (A|B) and returns A ⊗ σ(B)
        self.glu = nn.GLU(dim=1)
        # Depthwise conv (groups=d_model) for local context without mixing channels
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model
        )
        # BatchNorm is standard for Conv1d feature maps
        self.bn = nn.BatchNorm1d(d_model)
        # Swish / SiLU nonlinearity
        self.act = nn.SiLU()
        # Pointwise conv to project back to d_model
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        # Dropout for regularization
        self.do = nn.Dropout(dropout)

    def forward(self, x):  # x: (B, T, d)
        # Pre-norm (on last dim)
        y = self.ln(x)
        # Switch to Conv1d layout: (B, d, T)
        y = y.transpose(1, 2)
        # Pointwise expand → GLU gate → depthwise conv
        y = self.pw1(y)  # (B, 2d, T)
        y = self.glu(y)  # (B, d,  T)
        y = self.dw(y)  # (B, d,  T)
        # BN → Swish → pointwise project → dropout
        y = self.bn(y)
        y = self.act(y)
        y = self.pw2(y)
        y = self.do(y)
        # Back to (B, T, d)
        y = y.transpose(1, 2)
        # Residual connection is added outside this module
        return y


class FeedForwardModule(nn.Module):
    def __init__(self, d_model, dim_ff=256, dropout=0.1):
        super().__init__()
        # Pre-norm before the FFN (Conformer uses macaron-style FFN with 1/2 scaling)
        self.ln = nn.LayerNorm(d_model)
        # FFN with Swish/GELU and dropout
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.SiLU(),  # or nn.GELU()
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):  # x: (B, T, d)
        # Pre-norm + macaron-style 1/2 residual
        y = self.ln(x)
        y = self.ff(y)
        return x + 0.5 * y


class ConformerBlock(nn.Module):
    def __init__(self, d_model, nhead=2, dim_ff=256, kernel_size=31, dropout=0.1):
        super().__init__()
        # First macaron FFN (1/2 residual)
        self.ff1 = FeedForwardModule(d_model, dim_ff, dropout)

        # MHSA (pre-norm) with batch_first=True to keep (B, T, d)
        self.ln_attn = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.do_attn = nn.Dropout(dropout)

        # Convolution module (depthwise separable conv stack)
        self.conv = ConformerConvModule(d_model, kernel_size, dropout)

        # Second macaron FFN (1/2 residual)
        self.ff2 = FeedForwardModule(d_model, dim_ff, dropout)

        # Final LayerNorm on the block output
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, x, key_padding_mask=None):  # x: (B, T, d)
        # 1) Macaron FFN
        x = self.ff1(x)

        # 2) Multi-Head Self-Attention (pre-norm + residual)
        y = self.ln_attn(x)
        # key_padding_mask: (B, T) with True for PAD positions
        y, _ = self.mha(y, y, y, key_padding_mask=key_padding_mask)  # (B, T, d)
        x = x + self.do_attn(y)

        # 3) Convolution module (residual outside)
        y = self.conv(x)
        x = x + y

        # 4) Second macaron FFN
        x = self.ff2(x)

        # 5) Output norm
        return self.ln_out(x)


class SelfAttentionPooling(nn.Module):
    def __init__(self, d_model):
        super(SelfAttentionPooling, self).__init__()
        # Self-attention mechanism: learn weights for each time step
        self.attention = nn.Linear(d_model, 1)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch size, length, d_model)
        Returns:
            weighted_sum: Tensor of shape (batch size, d_model)
        """
        # Compute attention scores (batch size, length, 1)
        attn_scores = self.attention(x)
        # Apply softmax to get attention weights (batch size, length, 1)
        attn_weights = F.softmax(attn_scores, dim=1)
        # Apply attention weights to the input features and sum along the length dimension
        weighted_sum = torch.sum(attn_weights * x, dim=1)
        return weighted_sum


class AdditiveMarginSoftmax(nn.Module):
    def __init__(self, d_model, n_spks, s=20.0, m=0.2):
        super().__init__()
        self.s = s  # scaling
        self.m = m  # margin
        self.fc = nn.Linear(d_model, n_spks)

    def forward(self, x, labels=None):
        """
        x: (B, d_model)
        labels: (B,) or None
        return: logits (B, n_spks)
        """
        logits = self.fc(x)  # (B, C)
        if labels is not None:
            # one-hot on the same device/dtype
            one_hot = torch.zeros_like(logits)
            one_hot.scatter_(1, labels.view(-1, 1), 1)
            logits = logits - one_hot * self.m  # only target class minus m
        logits = logits * self.s
        return logits


class Classifier(nn.Module):
    def __init__(self, d_model=80, n_spks=600, dropout=0.1):
        super().__init__()
        # Project the dimension of features from that of input into d_model.
        self.prenet = nn.Linear(40, d_model)
        # TODO:
        #   Change Transformer to Conformer.
        #   https://arxiv.org/abs/2005.08100
        self.encoder = nn.ModuleList(
            [
                ConformerBlock(d_model, nhead=8, dim_ff=512, dropout=dropout),
                ConformerBlock(d_model, nhead=8, dim_ff=512, dropout=dropout),
            ]
        )

        # Self-attention pooling
        self.self_attn_pooling = SelfAttentionPooling(d_model)

        # Project the the dimension of features from d_model into speaker nums.
        self.pred_layer = AdditiveMarginSoftmax(d_model, n_spks)

    def forward(self, mels, labels=None):
        """
        args:
          mels: (batch size, length, 40)
        return:
          out: (batch size, n_spks)
        """
        # out: (batch size, length, d_model)
        out = self.prenet(mels)

        for blk in self.encoder:
            # out: (batch size, length, d_model)
            out = blk(out)

        # Apply self-attention pooling along the length dimension
        stats = self.self_attn_pooling(out)

        # out: (batch size, n_spks)
        out = self.pred_layer(stats, labels)
        return out


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
):
    """
    Create a schedule with a learning rate that decreases following the values of the cosine function between the
    initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and the
    initial lr set in the optimizer.

    Args:
      optimizer (:class:`~torch.optim.Optimizer`):
        The optimizer for which to schedule the learning rate.
      num_warmup_steps (:obj:`int`):
        The number of steps for the warmup phase.
      num_training_steps (:obj:`int`):
        The total number of training steps.
      num_cycles (:obj:`float`, `optional`, defaults to 0.5):
        The number of waves in the cosine schedule (the defaults is to just decrease from the max value to 0
        following a half-cosine).
      last_epoch (:obj:`int`, `optional`, defaults to -1):
        The index of the last epoch when resuming training.

    Return:
      :obj:`torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """

    def lr_lambda(current_step):
        # Warmup
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        # decadence
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(
            0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        )

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def model_fn(batch, model, criterion, device):
    """Forward a batch through the model."""

    mels, labels = batch
    mels = mels.to(device)
    labels = labels.to(device)

    logits_train = model(mels, labels)
    loss = criterion(logits_train, labels)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits_pred = model(mels, None)
        preds = logits_pred.argmax(1)
        accuracy = torch.mean((preds == labels).float())
    if was_training:
        model.train()

    return loss, accuracy


def valid(dataloader, model, criterion, device):
    """Validate on validation set."""

    model.eval()
    running_loss = 0.0
    running_accuracy = 0.0
    pbar = tqdm(total=len(dataloader.dataset), ncols=0, desc="Valid", unit=" uttr")

    for i, batch in enumerate(dataloader):
        with torch.no_grad():
            loss, accuracy = model_fn(batch, model, criterion, device)
            running_loss += loss.item()
            running_accuracy += accuracy.item()

        pbar.update(dataloader.batch_size)
        pbar.set_postfix(
            loss=f"{running_loss / (i+1):.2f}",
            accuracy=f"{running_accuracy / (i+1):.2f}",
        )

    pbar.close()
    model.train()

    return running_accuracy / len(dataloader)


def inference(
    data_dir,
    model_path,
    output_path,
    device,
):
    """Run inference"""

    folder = os.path.dirname(output_path)
    if folder and not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    mapping_path = Path(data_dir) / "mapping.json"
    mapping = json.load(mapping_path.open())

    dataset = InferenceDataset(data_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=8,
        collate_fn=inference_collate_batch,
    )
    print(f"[Info]: Finish loading data!", flush=True)

    speaker_num = len(mapping["id2speaker"])
    model = Classifier(n_spks=speaker_num).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print(f"[Info]: Finish creating model!", flush=True)

    results = [["Id", "Category"]]
    for feat_paths, mels in tqdm(dataloader):
        with torch.no_grad():
            mels = mels.to(device)
            outs = model(mels)
            preds = outs.argmax(1).cpu().numpy()
            for feat_path, pred in zip(feat_paths, preds):
                results.append([feat_path, mapping["id2speaker"][str(pred)]])

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(results)


def main(
    data_dir,
    save_path,
    output_path,
    batch_size,
    n_workers,
    valid_steps,
    warmup_steps,
    total_steps,
    save_steps,
):
    """Main function."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info]: Use {device} now!")

    folder = os.path.dirname(save_path)
    if folder and not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    train_loader, valid_loader, speaker_num = get_dataloader(
        data_dir, batch_size, n_workers
    )
    train_iterator = iter(train_loader)
    print(f"[Info]: Finish loading data!", flush=True)

    model = Classifier(n_spks=speaker_num).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[Info]: Finish creating model!", flush=True)

    best_accuracy = -1.0
    best_state_dict = None

    pbar = tqdm(total=valid_steps, ncols=0, desc="Train", unit=" step")

    for step in range(total_steps):
        # Get data
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)

        loss, accuracy = model_fn(batch, model, criterion, device)
        batch_loss = loss.item()
        batch_accuracy = accuracy.item()

        # Updata model
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # Log
        pbar.update()
        pbar.set_postfix(
            loss=f"{batch_loss:.2f}",
            accuracy=f"{batch_accuracy:.2f}",
            step=step + 1,
        )

        # Do validation
        if (step + 1) % valid_steps == 0:
            pbar.close()

            valid_accuracy = valid(valid_loader, model, criterion, device)

            # keep the best model
            if valid_accuracy > best_accuracy:
                best_accuracy = valid_accuracy
                best_state_dict = model.state_dict()

            pbar = tqdm(total=valid_steps, ncols=0, desc="Train", unit=" step")

        # Save the best model so far.
        if (step + 1) % save_steps == 0 and best_state_dict is not None:
            torch.save(best_state_dict, save_path)
            pbar.write(
                f"Step {step + 1}, best model saved. (accuracy={best_accuracy:.4f})"
            )

    pbar.close()

    inference(
        data_dir,
        save_path,
        output_path,
        device,
    )


def parse_args():
    """arguments"""
    config = {
        "data_dir": "./Dataset",
        "save_path": "./v4/model.ckpt",
        "output_path": "./v4/output.csv",
        "batch_size": 32,
        "n_workers": 8,
        "valid_steps": 2000,
        "warmup_steps": 1000,
        "save_steps": 10000,
        "total_steps": 200000,
    }

    return config


if __name__ == "__main__":
    main(**parse_args())
