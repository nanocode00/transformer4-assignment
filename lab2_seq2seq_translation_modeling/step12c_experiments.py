"""Step 12-C: small-data robustness, holdout, tokenization, and quality checks."""
import json
import pathlib
from collections import Counter

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


NOTEBOOK = pathlib.Path("lab2_seq2seq_translation_modeling.ipynb")
notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

# Load notebook definitions without rerunning the earlier experiment loops.
for cell_index in (3, 4, 7, 9, 11, 13, 15):
    exec(compile("".join(notebook["cells"][cell_index]["source"]), f"cell-{cell_index}", "exec"), globals())
step12_source = "".join(notebook["cells"][25]["source"])
exec(compile(step12_source.split("experiment_configs =", 1)[0], "step12-definitions", "exec"), globals())
step12b_cell = next(
    cell for cell in notebook["cells"] if "# 🔬 Step 12-B" in "".join(cell.get("source", []))
)
step12b_source = "".join(step12b_cell["source"])
exec(compile(step12b_source.split("step_search_results = []", 1)[0], "step12b-definitions", "exec"), globals())

SEARCH_MAX_STEPS = 800
SEARCH_PATIENCE = 3
SEARCH_EVAL_INTERVAL = 100


def teacher_forcing_at_step(step, max_steps=SEARCH_MAX_STEPS):
    progress = min(step / max_steps, 1.0)
    return 0.8 + (0.2 - 0.8) * progress


original_pairs = pairs
original_data = data
original_vocab_ko, original_vocab_en = vocab_ko, vocab_en
original_tok_ko, original_tok_en = tok_ko, tok_en
original_specials = (PAD, BOS, EOS)


# 1) Data quality audit
ko_lines = [source for source, _ in pairs]
en_lines = [target for _, target in pairs]
ko_counts = Counter(token for line in ko_lines for token in tok_ko(line))
en_counts = Counter(token for line in en_lines for token in tok_en(line))
length_rows = []
for index, (source, target) in enumerate(pairs):
    source_length = len(tok_ko(source))
    target_length = len(tok_en(target))
    ratio = target_length / max(source_length, 1)
    if ratio > 3 or ratio < 1 / 3:
        length_rows.append((index, source_length, target_length, source, target))

quality_report = {
    "pair_count": len(pairs),
    "duplicate_pairs": len(pairs) - len(set(pairs)),
    "duplicate_sources": len(pairs) - len(set(ko_lines)),
    "duplicate_targets": len(pairs) - len(set(en_lines)),
    "empty_pairs": sum(not source.strip() or not target.strip() for source, target in pairs),
    "ko_hapax_rate": sum(value == 1 for value in ko_counts.values()) / len(ko_counts),
    "en_hapax_rate": sum(value == 1 for value in en_counts.values()) / len(en_counts),
    "extreme_length_ratio_count": len(length_rows),
    "extreme_length_rows": length_rows,
}
print("\nQUALITY_REPORT", quality_report, flush=True)


# 2) Five-fold cross-validation with the stable configuration
permutation = torch.randperm(len(data), generator=torch.Generator().manual_seed(42)).tolist()
folds = [permutation[offset::5] for offset in range(5)]
cv_results = []
for fold in range(5):
    val_indices = folds[fold]
    train_indices = [index for part in range(5) if part != fold for index in folds[part]]
    print(f"\nCV fold={fold + 1}/5 train={len(train_indices)} val={len(val_indices)}", flush=True)
    result = run_step_search(3e-4, 42)
    cv_results.append({
        key: result[key]
        for key in ("best_step", "best_val_loss", "bleu4", "chrf", "eos_rate", "repetition", "avg_length")
    })


# 3) Independent train/validation/test holdout
holdout_order = torch.randperm(len(data), generator=torch.Generator().manual_seed(2026)).tolist()
train_indices = holdout_order[:576]
val_indices = holdout_order[576:648]
test_indices = holdout_order[648:]
print("\nWORD HOLDOUT", flush=True)
word_result = run_step_search(3e-4, 42)
saved_val_indices = val_indices
val_indices = test_indices
word_test_metrics = evaluate_generation(word_result["encoder"], word_result["decoder"])
val_indices = saved_val_indices


# 4) Word tokenization versus train-only BPE tokenization
def train_bpe(lines, vocab_size):
    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.decoder = decoders.WordPiece(prefix="##")
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        continuing_subword_prefix="##",
    )
    tokenizer.train_from_iterator(lines, trainer=trainer)
    return tokenizer


bpe_ko = train_bpe([pairs[index][0] for index in train_indices], vocab_size=1000)
bpe_en = train_bpe([pairs[index][1] for index in train_indices], vocab_size=800)


def bpe_ko_tokens(text):
    return bpe_ko.encode(text).tokens


def bpe_en_tokens(text):
    return bpe_en.encode(text).tokens


tok_ko, tok_en = bpe_ko_tokens, bpe_en_tokens
vocab_ko = SimpleVocab((tok_ko(source) for index, (source, _) in enumerate(pairs) if index in set(train_indices)), SPECIAL_TOKENS)
vocab_en = SimpleVocab((tok_en(target) for index, (_, target) in enumerate(pairs) if index in set(train_indices)), SPECIAL_TOKENS)
PAD, BOS, EOS = vocab_ko[PAD_TOKEN], vocab_ko[BOS_TOKEN], vocab_ko[EOS_TOKEN]


def encode_pair(pair):
    source, target = pair
    source_ids = [BOS] + [vocab_ko[token] for token in tok_ko(source)] + [EOS]
    target_ids = [BOS] + [vocab_en[token] for token in tok_en(target)] + [EOS]
    return torch.tensor(source_ids), torch.tensor(target_ids)


data = [encode_pair(pair) for pair in pairs]
print(
    f"\nBPE HOLDOUT ko_vocab={len(vocab_ko)} en_vocab={len(vocab_en)} "
    f"mean_src_len={sum(len(source) for source, _ in data) / len(data):.1f} "
    f"mean_tgt_len={sum(len(target) for _, target in data) / len(data):.1f}",
    flush=True,
)
bpe_result = run_step_search(3e-4, 42)


def evaluate_bpe_test(encoder, decoder):
    bleu_values, chrf_values, eos_values, repetition_values = [], [], [], []
    for index in test_indices:
        source, reference = pairs[index]
        generated, reached_eos = generate_with_status(source, encoder, decoder)
        tokenizer_ids = [bpe_en.token_to_id(token) for token in generated if bpe_en.token_to_id(token) is not None]
        predicted = bpe_en.decode(tokenizer_ids)
        predicted_tokens = original_tok_en(predicted)
        reference_tokens = original_tok_en(reference)
        bleu_values.append(sentence_bleu4(predicted_tokens, reference_tokens))
        chrf_values.append(sentence_chrf(predicted, " ".join(reference_tokens)))
        eos_values.append(float(reached_eos))
        repetition_values.append(
            0.0 if not predicted_tokens else 1 - len(set(predicted_tokens)) / len(predicted_tokens)
        )
    return {
        "bleu4": sum(bleu_values) / len(bleu_values),
        "chrf": sum(chrf_values) / len(chrf_values),
        "eos_rate": sum(eos_values) / len(eos_values),
        "repetition": sum(repetition_values) / len(repetition_values),
    }


bpe_test_metrics = evaluate_bpe_test(bpe_result["encoder"], bpe_result["decoder"])

summary = {
    "quality": quality_report,
    "cross_validation": cv_results,
    "word_holdout": {
        "best_step": word_result["best_step"],
        "validation_loss": word_result["best_val_loss"],
        "test": word_test_metrics,
    },
    "bpe_holdout": {
        "best_step": bpe_result["best_step"],
        "validation_loss": bpe_result["best_val_loss"],
        "test": bpe_test_metrics,
        "ko_vocab_size": len(vocab_ko),
        "en_vocab_size": len(vocab_en),
    },
}
print("\nSTEP12C_SUMMARY", json.dumps(summary, ensure_ascii=False, default=str), flush=True)
