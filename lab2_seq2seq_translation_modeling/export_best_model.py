"""Retrain and export the most robust configuration found in Step 12 experiments."""
import copy
import json
import pathlib
import random

import torch


NOTEBOOK = pathlib.Path("lab2_seq2seq_translation_modeling.ipynb")
OUTPUT = pathlib.Path("streamlit_app/seq2seq_best_word_model.pt")
notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

for cell_index in (3, 4, 7, 9, 11, 13, 15):
    exec(compile("".join(notebook["cells"][cell_index]["source"]), f"cell-{cell_index}", "exec"), globals())

step12_cell = next(
    cell for cell in notebook["cells"] if "# 🧪 Step 12:" in "".join(cell.get("source", []))
)
step12_source = "".join(step12_cell["source"])
exec(compile(step12_source.split("experiment_configs =", 1)[0], "step12-definitions", "exec"), globals())

seed = 42
torch.manual_seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# The same independent 576/72/72 split used in Step 12-C.
order = torch.randperm(len(data), generator=torch.Generator().manual_seed(2026)).tolist()
train_indices = order[:576]
val_indices = order[576:648]
test_indices = order[648:]

train_loader = DataLoader(
    Subset(data, train_indices),
    batch_size=32,
    shuffle=True,
    collate_fn=collate_translation_batch,
    generator=torch.Generator().manual_seed(seed),
)
val_loader = DataLoader(
    Subset(data, val_indices),
    batch_size=32,
    shuffle=False,
    collate_fn=collate_translation_batch,
)

encoder = ExperimentalEncoder(64, 128, dropout=0.2, layer_norm=True).to(DEVICE)
decoder = ExperimentalDecoder(64, 128, dropout=0.2, layer_norm=True).to(DEVICE)
optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()), lr=3e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=800, eta_min=3e-5
)
criterion = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
train_iterator = iter(train_loader)

best_val_loss = float("inf")
best_step = 0
best_state = None
history = []

for step in range(1, 201):
    try:
        batch = next(train_iterator)
    except StopIteration:
        train_iterator = iter(train_loader)
        batch = next(train_iterator)

    # Match Step 12-C exactly: its schedule was defined over an 800-step horizon.
    teacher_forcing = 0.8 + (0.2 - 0.8) * (step / 800)
    encoder.train()
    decoder.train()
    src, tgt = (tensor.to(DEVICE) for tensor in batch)
    optimizer.zero_grad()
    loss_sum, token_count = sequence_loss(
        encoder, decoder, src, tgt, criterion, teacher_forcing=teacher_forcing
    )
    train_loss = loss_sum / token_count.clamp_min(1)
    train_loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(encoder.parameters()) + list(decoder.parameters()), 1.0
    )
    optimizer.step()
    scheduler.step()

    if step % 25 == 0:
        val_loss = run_loader(encoder, decoder, val_loader, criterion)
        history.append({
            "step": step,
            "train_loss": float(train_loss.item()),
            "validation_loss": float(val_loss),
            "teacher_forcing": teacher_forcing,
        })
        print(
            f"step={step:03d} train={train_loss.item():.4f} "
            f"val={val_loss:.4f} tf={teacher_forcing:.2f}",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = step
            best_state = (
                copy.deepcopy(encoder.state_dict()),
                copy.deepcopy(decoder.state_dict()),
            )

encoder.load_state_dict(best_state[0])
decoder.load_state_dict(best_state[1])

checkpoint = {
    "format_version": 1,
    "model_name": "seq2seq_attention_word_best",
    "encoder_state_dict": {key: value.cpu() for key, value in encoder.state_dict().items()},
    "decoder_state_dict": {key: value.cpu() for key, value in decoder.state_dict().items()},
    "model_config": {
        "encoder_class": "ExperimentalEncoder",
        "decoder_class": "ExperimentalDecoder",
        "embedding_dim": 64,
        "hidden_dim": 128,
        "dropout": 0.2,
        "layer_norm": True,
        "attention": "concat_additive",
    },
    "training_config": {
        "batch_size": 32,
        "learning_rate": 3e-4,
        "selected_steps": 200,
        "best_checkpoint_step": best_step,
        "gradient_clip": 1.0,
        "scheduler": "CosineAnnealingLR",
        "seed": seed,
    },
    "validation": {
        "best_validation_loss": best_val_loss,
        "history": history,
        "split_seed": 2026,
        "train_size": len(train_indices),
        "validation_size": len(val_indices),
        "test_size": len(test_indices),
    },
    "vocab": {
        "ko_itos": vocab_ko.itos,
        "en_itos": vocab_en.itos,
        "special_tokens": SPECIAL_TOKENS,
        "unk_index": vocab_ko[UNK_TOKEN],
        "pad_index": PAD,
        "bos_index": BOS,
        "eos_index": EOS,
    },
    "tokenization": {
        "ko": "whitespace",
        "en": "torchtext_basic_english_compatible",
    },
    "pytorch_version": str(torch.__version__),
}
torch.save(checkpoint, OUTPUT)
print(f"saved={OUTPUT.resolve()} best_step={best_step} val={best_val_loss:.4f}", flush=True)
