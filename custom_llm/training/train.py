import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
from tqdm import tqdm
import os
from custom_llm.tokenizer.tokenizer import BPETokenizer
from custom_llm.model.transformer import Transformer


# ============================================================
# 1. CONFIG
# ============================================================

DEVICE = torch.device("cpu")

MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 20
LR = 3e-4

# ============================================================
# 2. DATASET CLASS
# ============================================================

class ScenarioDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len=64):
        self.tokenizer = tokenizer
        self.max_len = max_len

        with open(data_path, "r") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        src_text = item["input"]
        tgt_text = item["output"]

        src_tokens = self.tokenizer.encode(src_text)
        tgt_tokens = self.tokenizer.encode(tgt_text)

        # pad
        src_tokens = self.tokenizer.pad(src_tokens, self.max_len)
        tgt_tokens = self.tokenizer.pad(tgt_tokens, self.max_len)

        src = torch.tensor(src_tokens, dtype=torch.long)
        tgt = torch.tensor(tgt_tokens, dtype=torch.long)

        return src, tgt


# ============================================================
# 3. MASKS (for decoder)
# ============================================================

def create_tgt_mask(size):
    # prevent decoder from seeing future tokens
    mask = torch.tril(torch.ones(size, size)).unsqueeze(0)
    return mask


# ============================================================
# 4. TRAIN FUNCTION
# ============================================================

def train():
    print("Loading tokenizer...")
    tokenizer = BPETokenizer()

    print("Loading dataset...")
    dataset = ScenarioDataset(
        data_path="/Users/mukeshdas/Desktop/custom_llm/custom_llm/data/processed/train.json",
        tokenizer=tokenizer,
        max_len=MAX_LEN,
    )

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    vocab_size = tokenizer.vocab_size()

    print("Initializing model...")
    model = Transformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_encoder_layers=3,
        num_decoder_layers=3,
        max_len=MAX_LEN,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    print("Starting training...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for src, tgt in loop:
            src = src.to(DEVICE)
            tgt = tgt.to(DEVICE)

            # Shift target for teacher forcing
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            tgt_mask = create_tgt_mask(tgt_input.size(1)).to(DEVICE)

            # Forward pass
            output = model(src, tgt_input, tgt_mask=tgt_mask)

            # reshape for loss
            output = output.reshape(-1, output.size(-1))
            tgt_output = tgt_output.reshape(-1)

            loss = criterion(output, tgt_output)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} Loss: {avg_loss:.4f}")

        # save model each epoch
        torch.save(model.state_dict(), f"custom_llm/checkpoints/model_epoch_{epoch+1}.pt")

    print("Done training completed!")


# ============================================================
# 5. RUN
# ============================================================

if __name__ == "__main__":
    train()
