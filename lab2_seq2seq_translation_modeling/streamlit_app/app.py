from pathlib import Path
import re

import streamlit as st
import torch
from torch import nn


CHECKPOINT_PATH = Path(__file__).with_name("seq2seq_best_word_model.pt")


class Vocab:
    def __init__(self, tokens, unk_index):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        self.unk_index = unk_index

    def __getitem__(self, token):
        return self.stoi.get(token, self.unk_index)

    def __len__(self):
        return len(self.itos)


class Encoder(nn.Module):
    def __init__(self, vocab_size, pad_index, emb_dim, hid_dim, dropout, layer_norm):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_index)
        self.dropout = nn.Dropout(dropout)
        self.embedding_norm = nn.LayerNorm(emb_dim) if layer_norm else nn.Identity()
        self.gru = nn.GRU(emb_dim, hid_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hid_dim * 2, hid_dim)
        self.hidden_norm = nn.LayerNorm(hid_dim) if layer_norm else nn.Identity()

    def forward(self, src):
        embedded = self.dropout(self.embedding_norm(self.embed(src)))
        outputs, hidden = self.gru(embedded)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        hidden = self.hidden_norm(torch.tanh(self.fc(hidden))).unsqueeze(0)
        return outputs, hidden


class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.W = nn.Linear(hid_dim * 3, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, mask):
        sequence_length = encoder_outputs.size(1)
        repeated = hidden.squeeze(0).unsqueeze(1).repeat(1, sequence_length, 1)
        combined = torch.cat([repeated, encoder_outputs], dim=2)
        scores = self.v(torch.tanh(self.W(combined))).squeeze(2)
        scores = scores.masked_fill(~mask, -1e10)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, pad_index, emb_dim, hid_dim, dropout, layer_norm):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_index)
        self.dropout = nn.Dropout(dropout)
        self.embedding_norm = nn.LayerNorm(emb_dim) if layer_norm else nn.Identity()
        self.gru = nn.GRU(emb_dim + hid_dim * 2, hid_dim, batch_first=True)
        self.attention = Attention(hid_dim)
        self.output_norm = nn.LayerNorm(hid_dim * 3) if layer_norm else nn.Identity()
        self.out = nn.Linear(hid_dim * 3, vocab_size)

    def forward(self, input_token, hidden, encoder_outputs, mask):
        embedded = self.dropout(self.embedding_norm(self.embed(input_token))).unsqueeze(1)
        context, weights = self.attention(hidden, encoder_outputs, mask)
        gru_input = torch.cat([embedded, context.unsqueeze(1)], dim=2)
        gru_output, hidden = self.gru(gru_input, hidden)
        features = torch.cat([gru_output.squeeze(1), context], dim=1)
        logits = self.out(self.output_norm(self.dropout(features)))
        return logits, hidden, weights


@st.cache_resource
def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = checkpoint["model_config"]
    vocab_data = checkpoint["vocab"]
    ko_vocab = Vocab(vocab_data["ko_itos"], vocab_data["unk_index"])
    en_vocab = Vocab(vocab_data["en_itos"], vocab_data["unk_index"])

    common = {
        "pad_index": vocab_data["pad_index"],
        "emb_dim": config["embedding_dim"],
        "hid_dim": config["hidden_dim"],
        "dropout": config["dropout"],
        "layer_norm": config["layer_norm"],
    }
    encoder = Encoder(len(ko_vocab), **common).to(device)
    decoder = Decoder(len(en_vocab), **common).to(device)
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    decoder.load_state_dict(checkpoint["decoder_state_dict"])
    encoder.eval()
    decoder.eval()
    return checkpoint, ko_vocab, en_vocab, encoder, decoder, device


def detokenize_english(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = re.sub(r"\s+'\s+", "'", text)
    return text.strip()


def translate(text, max_length, ko_vocab, en_vocab, encoder, decoder, checkpoint, device):
    vocab_data = checkpoint["vocab"]
    bos, eos, pad = (
        vocab_data["bos_index"],
        vocab_data["eos_index"],
        vocab_data["pad_index"],
    )
    source_tokens = text.strip().split()
    source_ids = [bos] + [ko_vocab[token] for token in source_tokens] + [eos]
    source = torch.tensor(source_ids, dtype=torch.long, device=device).unsqueeze(0)

    generated = []
    attention_rows = []
    reached_eos = False
    with torch.inference_mode():
        encoder_outputs, hidden = encoder(source)
        mask = source != pad
        input_token = torch.tensor([bos], dtype=torch.long, device=device)
        for _ in range(max_length):
            logits, hidden, attention = decoder(input_token, hidden, encoder_outputs, mask)
            token_id = logits.argmax(dim=1).item()
            attention_rows.append(attention.squeeze(0).cpu())
            if token_id == eos:
                reached_eos = True
                break
            token = en_vocab.itos[token_id]
            if token not in {"<unk>", "<pad>", "<bos>"}:
                generated.append(token)
            input_token = torch.tensor([token_id], dtype=torch.long, device=device)

    unknown_tokens = [token for token in source_tokens if ko_vocab[token] == ko_vocab.unk_index]
    return {
        "translation": detokenize_english(generated),
        "source_tokens": source_tokens,
        "generated_tokens": generated,
        "unknown_tokens": unknown_tokens,
        "reached_eos": reached_eos,
        "attention": attention_rows,
    }


st.set_page_config(page_title="한국어 → 영어 번역기", page_icon="🌐", layout="centered")
st.title("🌐 한국어 → 영어 번역기")
st.caption("GRU Encoder–Decoder + Attention · 720개 문장으로 학습한 실습 모델")
st.warning(
    "⚠️ 이 번역기는 720개의 작은 교육용 데이터로 처음부터 학습한 실습 모델입니다. "
    "실제 번역 서비스 수준의 정확도를 제공하지 않으며, 짧고 익숙한 문장에서도 "
    "부정확하거나 반복적인 결과가 나올 수 있습니다."
)

try:
    checkpoint, ko_vocab, en_vocab, encoder, decoder, device = load_model()
except Exception as error:
    st.error(f"모델을 불러오지 못했습니다: {error}")
    st.stop()

with st.sidebar:
    st.subheader("모델 정보")
    st.write(f"실행 장치: `{device}`")
    st.write(f"한국어 vocab: `{len(ko_vocab):,}`")
    st.write(f"영어 vocab: `{len(en_vocab):,}`")
    st.write(f"최적 step: `{checkpoint['training_config']['best_checkpoint_step']}`")
    st.write(f"Validation loss: `{checkpoint['validation']['best_validation_loss']:.4f}`")
    max_length = st.slider("최대 생성 길이", 5, 50, 30)

with st.form("translation_form"):
    korean_text = st.text_area(
        "번역할 한국어 문장",
        value="이곳은 Washington이다.",
        height=110,
    )
    submitted = st.form_submit_button("영어로 번역", type="primary", use_container_width=True)

if submitted:
    if not korean_text.strip():
        st.warning("한국어 문장을 입력해 주세요.")
    else:
        result = translate(
            korean_text, max_length, ko_vocab, en_vocab, encoder, decoder, checkpoint, device
        )
        st.subheader("번역 결과")
        st.success(result["translation"] or "(생성된 단어가 없습니다.)")
        if result["unknown_tokens"]:
            st.warning("학습 vocab에 없는 단어: " + ", ".join(result["unknown_tokens"]))
        if not result["reached_eos"]:
            st.info("최대 생성 길이에 도달해 번역을 종료했습니다.")
        with st.expander("토큰 상세 정보"):
            st.write("입력:", result["source_tokens"])
            st.write("출력:", result["generated_tokens"])
