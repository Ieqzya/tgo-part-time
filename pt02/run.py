"""Работа 2 заочного отделения: свой трансформер, обучение и генерация.

Запуск:  python pt02/run.py            полный прогон (10–20 минут на CPU)
         python pt02/run.py --fast     быстрый режим для CI (около минуты)

Токенизатор — BPE из первой работы (pt01/artifacts/bpe.json).
Внимание написано руками по формуле из лекции: nn.MultiheadAttention,
nn.TransformerEncoderLayer и scaled_dot_product_attention не используются.

Артефакты в pt02/artifacts/:
  tiny_config.json  — размеры модели, число параметров, режим обучения
  train_curve.csv   — шаг, train_loss, val_loss
  samples.json      — образцы на разных шагах обучения
  generation.json   — четыре режима генерации и начало зацикливания
  eval.json         — сравнение биграмм и трансформера в натах на слово
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE.parent / "pt01" / "corpus.txt"
DEFAULT_BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)

# --- гиперпараметры (полный режим)
SEED = 0
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512
CONTEXT = 128
STEPS = 2000
BATCH = 32
LR = 1e-3
LOG_EVERY = 100
SAMPLE_STEPS = (0, 100, 500)

# --- быстрый режим для CI
FAST_STEPS = 200
FAST_BATCH = 16
FAST_LOG_EVERY = 25
FAST_SAMPLE_STEPS = (0, 50, 100)
FAST_FAST_EVAL_WORDS = 300

PROMPT = "князь андрей"
SAMPLE_TOKENS = 60
GEN_TOKENS = 80
FAST_GEN_TOKENS = 40


# ---------------------------------------------------------------- данные

def ensure_corpus(path: Path) -> None:
    """В CI pt01 и pt02 гоняются разными джобами, поэтому корпус может отсутствовать:
    скачиваем его сами, если файла нет (в репозиторий он не кладётся)."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return
    import urllib.request

    print(f"скачиваю корпус → {path.name}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(CORPUS_URL, timeout=120) as r:
        path.write_bytes(r.read())


def read_words(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace").lower().replace("ё", "е")
    return WORD_RE.findall(text)


def load_merges(path: Path) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    merges = [(a, b) for a, b in data["merges"]]
    ranks = {}
    for i, pair in enumerate(merges):
        ranks.setdefault(pair, i)
    return merges, ranks


def tokenize_word(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Слияния по рангам: на каждом шаге сливается пара с наименьшим номером."""
    sym = list(word) + ["</w>"]
    while len(sym) > 1:
        ranked = [
            (ranks[(a, b)], i)
            for i, (a, b) in enumerate(zip(sym, sym[1:]))
            if (a, b) in ranks
        ]
        if not ranked:
            break
        _, i = min(ranked)
        sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
    return sym


def detokenize(tokens: list[str]) -> str:
    """Склеить токены обратно в текст: </w> — конец слова, значит пробел."""
    return "".join(tokens).replace("</w>", " ").strip()


# ---------------------------------------------------------------- модель

class CausalSelfAttention(nn.Module):
    """Многоголовое внимание руками: Q, K, V, маска, softmax, взвешенная сумма.

    Формы: вход (batch, T, d_model) → Q,K,V (batch, heads, T, d_head)
           оценки (batch, heads, T, T) → после softmax и умножения на V
           снова (batch, heads, T, d_head) → склейка в (batch, T, d_model).
    """

    def __init__(self, d_model: int, n_heads: int, context: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        # маска запрещает смотреть вправо: обнуляем верхний треугольник
        self.register_buffer(
            "mask", torch.tril(torch.ones(context, context, dtype=torch.bool)), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) → (B, heads, T, d_head)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)   # (B, h, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = weights @ v                                             # (B, h, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    """Слой декодера: пред-нормировка, внимание, остаточная связь, затем полносвязная сеть."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, context: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    """Декодер: эмбеддинги токенов и позиций, N слоёв, линейный слой в словарь."""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int,
                 d_ff: int, context: int) -> None:
        super().__init__()
        self.context = context
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff, context) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None]
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))       # логиты (B, T, vocab_size)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------- обучение

def sample_batch(stream: torch.Tensor, batch: int, context: int, generator: torch.Generator):
    """Случайные окна из обучающей части: вход и тот же отрезок, сдвинутый на токен."""
    starts = torch.randint(0, len(stream) - context - 1, (batch,), generator=generator)
    x = torch.stack([stream[s:s + context] for s in starts])
    y = torch.stack([stream[s + 1:s + context + 1] for s in starts])
    return x, y


@torch.no_grad()
def batch_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    model.train()
    return float(loss)


def generate(model: TinyGPT, prompt_tokens: list[str], tok2id: dict[str, int], id2tok: list[str],
             max_new_tokens: int, temperature: float = 1.0, top_p: float | None = None,
             generator: torch.Generator | None = None) -> list[int]:
    """Генерация руками: логиты последней позиции → температура → top-p → softmax → выбор.

    temperature=0 означает жадный выбор (argmax).
    """
    ids = [tok2id[t] for t in prompt_tokens]
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            window = torch.tensor([ids[-model.context:]], dtype=torch.long)
            logits = model(window)[0, -1]                       # (vocab,)
            if temperature == 0:
                next_id = int(torch.argmax(logits))
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                if top_p is not None:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    # оставляем наименьший набор токенов с суммой вероятностей ≥ p
                    keep = cumulative - sorted_probs < top_p
                    keep[0] = True
                    probs = torch.zeros_like(probs)
                    probs[sorted_idx[keep]] = sorted_probs[keep]
                    probs = probs / probs.sum()
                next_id = int(torch.multinomial(probs, 1, generator=generator))
            ids.append(next_id)
    return ids[len(prompt_tokens):]


def first_repeat(ids: list[int], n: int = 4) -> int | None:
    """Позиция первой четвёрки подряд идущих токенов, которая уже встречалась раньше."""
    seen = set()
    for i in range(n, len(ids) + 1):
        gram = tuple(ids[i - n:i])
        if gram in seen:
            return i - n
        seen.add(gram)
    return None


# ---------------------------------------------------------------- оценка

def bigram_nats(train_words: list[str], val_words: list[str], alpha: float = 0.01):
    """Наты биграммной модели на отложенных словах (считаем тут же, класс из первой работы)."""
    from collections import Counter

    word_counts = Counter(train_words)
    pair_counts = Counter(zip(train_words, train_words[1:]))
    V = len(word_counts)
    total = 0.0
    for v, w in zip(val_words, val_words[1:]):
        p = (pair_counts.get((v, w), 0) + alpha) / (word_counts.get(v, 0) + alpha * V)
        total -= math.log(p)
    return total, len(val_words) - 1


@torch.no_grad()
def tiny_nats(model: TinyGPT, ids: list[int], context: int) -> tuple[float, int]:
    """Сумма −log p по всем токенам, кроме первого, при полном контексте слева."""
    model.eval()
    total = 0.0
    tokens = 0
    step = 64
    stream = torch.tensor(ids, dtype=torch.long)
    for start in range(1, len(ids), step):
        end = min(start + step, len(ids))
        # окно не длиннее контекста модели: иначе позиционное эмбеддинг-таблице
        # (она на context позиций) не хватит индексов
        lo = max(0, end - context)
        window = stream[lo:end]
        logits = model(window[None])[0]
        for t in range(start, end):
            pos = t - lo - 1          # логиты позиции pos предсказывают токен t
            if pos < 0:
                continue
            logp = F.log_softmax(logits[pos], dim=-1)[stream[t]]
            total -= float(logp)
            tokens += 1
    return total, tokens


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--bpe", type=Path, default=DEFAULT_BPE, help="путь к bpe.json из работы 1")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    steps = FAST_STEPS if args.fast else STEPS
    batch = FAST_BATCH if args.fast else BATCH
    log_every = FAST_LOG_EVERY if args.fast else LOG_EVERY
    sample_steps = FAST_SAMPLE_STEPS if args.fast else SAMPLE_STEPS
    gen_tokens = FAST_GEN_TOKENS if args.fast else GEN_TOKENS

    torch.manual_seed(SEED)
    random.seed(SEED)
    gen = torch.Generator().manual_seed(SEED)

    # --- данные
    print("[1/6] читаю корпус и токенизатор", flush=True)
    ensure_corpus(CORPUS_PATH)
    words = read_words(CORPUS_PATH)
    merges, ranks = load_merges(args.bpe)
    cut = int(len(words) * 0.9)
    train_words, val_words = words[:cut], words[cut:]

    # словарь токенов: собираем по обучающей части, редкие BPE-токены попадают сами
    token_lists_train = [tokenize_word(w, ranks) for w in train_words]
    vocab = sorted({tok for toks in token_lists_train for tok in toks})
    tok2id = {t: i for i, t in enumerate(vocab)}
    id2tok = vocab
    V = len(vocab)

    train_stream = torch.tensor([tok2id[t] for toks in token_lists_train for t in toks],
                                dtype=torch.long)
    val_stream_words = val_words[:2000 if not args.fast else FAST_FAST_EVAL_WORDS]
    val_ids = [tok2id[t] for w in val_stream_words for t in tokenize_word(w, ranks) if t in tok2id]
    val_stream = torch.tensor(val_ids, dtype=torch.long)
    print(f"[2/6] словарь {V} токенов, обучение {len(train_stream)}, отложено {len(val_stream)}",
          flush=True)

    # --- модель
    model = TinyGPT(V, D_MODEL, N_LAYERS, N_HEADS, D_FF, CONTEXT)
    n_params = model.n_params()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    print(f"[3/6] параметров {n_params:,}", flush=True)

    # двадцать фиксированных окон из отложенной части — по ним следим за val_loss
    fixed_val = []
    for _ in range(20):
        s = int(torch.randint(0, max(1, len(val_stream) - CONTEXT - 1), (1,), generator=gen))
        fixed_val.append((val_stream[s:s + CONTEXT], val_stream[s + 1:s + CONTEXT + 1]))

    def val_loss() -> float:
        return sum(batch_loss(model, x[None], y[None]) for x, y in fixed_val) / len(fixed_val)

    # --- обучение
    print("[4/6] учу", flush=True)
    started = time.time()
    curve = []
    x0, y0 = sample_batch(train_stream, batch, CONTEXT, gen)
    curve.append({"step": 0, "train_loss": round(batch_loss(model, x0, y0), 4),
                  "val_loss": round(val_loss(), 4)})

    samples = []

    def record_sample(step: int) -> None:
        prompt_tokens = [t for w in PROMPT.split() for t in tokenize_word(w, ranks)]
        prompt_tokens = [t for t in prompt_tokens if t in tok2id]
        ids = generate(model, prompt_tokens, tok2id, id2tok, SAMPLE_TOKENS, temperature=0.8)
        text = PROMPT + " " + detokenize([id2tok[i] for i in ids])
        samples.append({"step": step, "text": text})

    record_sample(0)
    running = []
    for step in range(1, steps + 1):
        x, y = sample_batch(train_stream, batch, CONTEXT, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(float(loss.detach()))

        if step % log_every == 0 or step == steps:
            curve.append({
                "step": step,
                "train_loss": round(sum(running) / len(running), 4),
                "val_loss": round(val_loss(), 4),
            })
            running.clear()
            if step in sample_steps:
                record_sample(step)
    train_minutes = round((time.time() - started) / 60, 2)
    record_sample(steps)
    print(f"[5/6] обучение {train_minutes} мин, val_loss {curve[-1]['val_loss']}", flush=True)

    # --- генерация четырьмя режимами
    prompt_tokens = [t for w in PROMPT.split() for t in tokenize_word(w, ranks)]
    prompt_tokens = [t for t in prompt_tokens if t in tok2id]
    runs = []
    for name, temp, p in (("greedy", 0.0, None), ("t0.7", 0.7, None),
                          ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9)):
        torch.manual_seed(SEED)
        ids = generate(model, prompt_tokens, tok2id, id2tok, gen_tokens,
                       temperature=temp, top_p=p, generator=gen)
        runs.append({
            "name": name,
            "temperature": temp,
            "top_p": p,
            "text": PROMPT + " " + detokenize([id2tok[i] for i in ids]),
            "ids": ids,
            "n_tokens": len(ids),
            "loop_start": first_repeat(ids) if name == "greedy" else None,
        })

    # --- сравнение с биграммами
    print("[6/6] сравниваю с биграммами", flush=True)
    b_total, b_tokens = bigram_nats(train_words, val_stream_words)
    t_total, t_tokens = tiny_nats(model, val_ids, CONTEXT)
    words_eval = len(val_stream_words)

    # --- запись артефактов
    (ARTIFACTS / "tiny_config.json").write_text(json.dumps({
        "vocab_size": V,
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "d_ff": D_FF,
        "context": CONTEXT,
        "n_params": n_params,
        "steps": steps,
        "batch": batch,
        "lr": LR,
        "seed": SEED,
        "train_tokens": int(len(train_stream)),
        "val_tokens": int(len(val_stream)),
        "bpe_merges": len(merges),
        "train_minutes": train_minutes,
        "device": "cpu",
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(ARTIFACTS / "train_curve.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(curve)

    (ARTIFACTS / "samples.json").write_text(json.dumps({
        "prompt": PROMPT,
        "temperature": 0.8,
        "samples": samples,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    (ARTIFACTS / "generation.json").write_text(json.dumps({
        "model": "tiny",
        "prompt": PROMPT,
        "max_new_tokens": gen_tokens,
        "runs": runs,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    (ARTIFACTS / "eval.json").write_text(json.dumps({
        "words": words_eval,
        "bigram": {
            "tokens": b_tokens,
            "nats_total": round(b_total, 2),
            "nats_per_word": round(b_total / words_eval, 4),
            "ppl_per_word": round(math.exp(b_total / words_eval), 1),
            "alpha": 0.01,
        },
        "tiny": {
            "tokens": t_tokens,
            "nats_total": round(t_total, 2),
            "nats_per_word": round(t_total / words_eval, 4),
            "ppl_per_word": round(math.exp(t_total / words_eval), 1),
        },
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"готово: {n_params:,} параметров, {train_minutes} мин, "
          f"val_loss {curve[-1]['val_loss']}, нат/слово tiny "
          f"{t_total / words_eval:.3f} против bigram {b_total / words_eval:.3f}", flush=True)


if __name__ == "__main__":
    main()
