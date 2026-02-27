import torch
from custom_llm.tokenizer.tokenizer import BPETokenizer
from custom_llm.model.transformer import Transformer


DEVICE = torch.device("cpu")
MAX_LEN = 64


# -----------------------------
# Load model
# -----------------------------
def load_model(model_path, vocab_size):
    model = Transformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_encoder_layers=3,
        num_decoder_layers=3,
        max_len=MAX_LEN,
    )

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    return model


# -----------------------------
# Greedy decoding
# -----------------------------
def generate_output(model, tokenizer, text):
    src = tokenizer.encode(text)
    src = tokenizer.pad(src, MAX_LEN)
    src = torch.tensor(src).unsqueeze(0).to(DEVICE)

    tgt = [tokenizer.sos_token_id]

    for _ in range(MAX_LEN):
        tgt_tensor = torch.tensor(tgt).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(src, tgt_tensor)

        next_token = output[0, -1].argmax().item()
        tgt.append(next_token)

        if next_token == tokenizer.eos_token_id:
            break

    decoded = tokenizer.decode(tgt)
    return decoded


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    tokenizer = BPETokenizer()
    model = load_model(
        "custom_llm/checkpoints/model_epoch_10.pt",
        tokenizer.vocab_size()
    )

    while True:
        text = input("\nEnter scenario: ")
        output = generate_output(model, tokenizer, text)
        print("\nGenerated Actions:\n", output)
