"""Работа 1 заочного отделения: языковая модель из счётчиков + свой BPE.

Запуск:  python pt01/run.py           полный прогон (около двух минут)
         python pt01/run.py --fast    быстрый режим для CI (меньше минуты)

Пишет два артефакта в pt01/artifacts/:
  bigram.json — статистика корпуса, перплексии, правдоподобие, образцы генерации
  bpe.json    — слияния BPE по порядку обучения и статистика токенизации

Готовые NLP-библиотеки не используются: только стандартная библиотека и numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
SEED = 42
START_WORDS = ("князь", "она")
TEMPERATURES = (0.5, 1.0, 2.0)
GEN_LEN = 30
SENT_LEN = 12
ALPHAS = ("1", "0.1", "0.01")


# ---------------------------------------------------------------- корпус

def download_corpus(path: Path) -> None:
    """Скачать «Войну и мир», если файла ещё нет. В репозиторий корпус не кладём."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return
    print(f"[1/6] скачиваю корпус → {path.name}", flush=True)
    with urllib.request.urlopen(CORPUS_URL, timeout=120) as r:
        path.write_bytes(r.read())


def read_words(path: Path) -> list[str]:
    """Нижний регистр, ё→е, слова регулярным выражением; пунктуация выбрасывается."""
    text = path.read_text(encoding="utf-8", errors="replace").lower().replace("ё", "е")
    return WORD_RE.findall(text)


# ---------------------------------------------------------------- биграммы

class BigramModel:
    """P(w | v) = (c(v, w) + α) / (c(v) + α·V) — счётчики, превращённые в вероятности.

    Храним не плотную матрицу (45k × 45k значений — это гигабайты), а для каждого
    контекста словарь встреченных продолжений и их счётчики. Невиденные слова
    получают одинаковую добавку α, поэтому при генерации они разыгрываются одним
    общим «мешком»: так формула сглаживания соблюдается ровно, а память экономится.
    """

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = float(alpha)
        self.word_counts: Counter[str] = Counter()
        self.pair_counts: Counter[tuple[str, str]] = Counter()
        self.successors: dict[str, dict[str, int]] = {}
        self.vocab: list[str] = []
        self.rng = random.Random(SEED)

    # --- обучение
    def fit(self, words: list[str]) -> "BigramModel":
        self.word_counts = Counter(words)
        self.pair_counts = Counter(zip(words, words[1:]))
        self.vocab = list(self.word_counts)
        succ: defaultdict[str, Counter] = defaultdict(Counter)
        for (v, w), c in self.pair_counts.items():
            succ[v][w] += c
        self.successors = {v: dict(c) for v, c in succ.items()}
        return self

    # --- вероятности
    def prob(self, v: str, w: str) -> float:
        V = len(self.vocab)
        cv = self.word_counts.get(v, 0)
        # при cv = 0 формула сама даёт α/(α·V) = 1/V: невиденный контекст
        # распределяет массу равномерно, нулей в логарифме не возникает
        return (self.pair_counts.get((v, w), 0) + self.alpha) / (cv + self.alpha * V)

    def logprob(self, words: list[str]) -> float:
        return float(
            sum(math.log(max(self.prob(v, w), 1e-300)) for v, w in zip(words, words[1:]))
        )

    # --- генерация
    def next_word(self, context: str, temperature: float) -> str:
        """Сэмплировать следующее слово: p^(1/T) с перенормировкой."""
        V = len(self.vocab)
        seen = self.successors.get(context, {})
        cv = self.word_counts.get(context, 0)
        power = 1.0 / temperature if temperature > 0 else float("inf")

        # веса: встреченные слова (c + α)^(1/T) и общий вес невиденных (V - k)·α^(1/T)
        words = list(seen)
        weights = [((c + self.alpha) ** power) for c in seen.values()]
        unseen = V - len(seen)
        if unseen > 0:
            weights.append(unseen * (self.alpha ** power))
        total = sum(weights)
        if total <= 0:
            return self.rng.choice(self.vocab)

        r = self.rng.random() * total
        acc = 0.0
        for w, wt in zip(words, weights):
            acc += wt
            if r <= acc:
                return w
        if unseen > 0:
            # выбрали «мешок невиденных» — берём случайное слово не из этой строки
            while True:
                w = self.rng.choice(self.vocab)
                if w not in seen:
                    return w
        return words[-1]

    def generate(self, start: str, n: int = GEN_LEN, temperature: float = 1.0) -> list[str]:
        out = [start]
        while len(out) < n:
            out.append(self.next_word(out[-1], temperature))
        return out


def perplexity(model: BigramModel, val: list[str]) -> float:
    """exp(-1/N · Σ log P(w_t | w_{t-1})); первое слово не оценивается."""
    total = 0.0
    n = 0
    for v, w in zip(val, val[1:]):
        total += math.log(max(model.prob(v, w), 1e-300))
        n += 1
    return float(math.exp(-total / n))


# ---------------------------------------------------------------- BPE

def learn_bpe(word_counts: Counter[str], num_merges: int) -> list[tuple[str, str]]:
    """Классический BPE: буквы + </w>, сливаем самую частую пару, повторяем.

    Слова с частотой 1 в обучение не берём (задание прямо советует: так быстрее),
    а счётчики пар обновляем только у слов, где встретилась выбранная пара.
    """
    words = [w for w, c in word_counts.items() if c >= 2]
    freq = {w: word_counts[w] for w in words}
    symbols: dict[str, list[str]] = {w: list(w) + ["</w>"] for w in words}

    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_words: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for w, sym in symbols.items():
        c = freq[w]
        for pair in zip(sym, sym[1:]):
            pair_counts[pair] += c
            pair_words[pair].add(w)

    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        if not pair_counts:
            break
        pair = pair_counts.most_common(1)[0][0]
        merges.append(pair)
        merged = pair[0] + pair[1]

        for w in list(pair_words.pop(pair, ())):
            sym = symbols[w]
            c = freq[w]
            for old in zip(sym, sym[1:]):          # снять старые счётчики
                pair_counts[old] -= c
                if pair_counts[old] <= 0:
                    del pair_counts[old]
                pair_words[old].discard(w)

            new_sym: list[str] = []                # слить пару слева направо
            i = 0
            while i < len(sym):
                if i + 1 < len(sym) and sym[i] == pair[0] and sym[i + 1] == pair[1]:
                    new_sym.append(merged)
                    i += 2
                else:
                    new_sym.append(sym[i])
                    i += 1
            symbols[w] = new_sym

            for new in zip(new_sym, new_sym[1:]):  # начислить новые счётчики
                pair_counts[new] += c
                pair_words[new].add(w)

    return merges


def apply_merges(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Применить слияния по рангам: на каждом шаге сливается пара с наименьшим номером."""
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


# ---------------------------------------------------------------- отчёты

def build_bigram(words: list[str]) -> dict:
    cut = int(len(words) * 0.9)
    train, val = words[:cut], words[cut:]
    print(f"[2/6] слов: {len(words)}, обучение {len(train)}, отложено {len(val)}", flush=True)

    base = BigramModel(alpha=0.01).fit(train)

    # правдоподобие связного предложения и тех же слов вперемешку
    sentence = val[:SENT_LEN]
    shuffled = sentence[:]
    rng = random.Random(SEED)
    while shuffled == sentence:
        rng.shuffle(shuffled)
    unseen = sum(1 for v, w in zip(sentence, sentence[1:]) if (v, w) not in base.pair_counts)

    # перплексия при трёх alpha
    ppl = {}
    for a in ALPHAS:
        model = base if a == "0.01" else BigramModel(alpha=float(a)).fit(train)
        ppl[a] = round(perplexity(model, val), 1)
    print(f"[3/6] перплексия: {ppl}", flush=True)

    # генерация: три температуры × два стартовых слова
    gen = []
    for temp in TEMPERATURES:
        for start in START_WORDS:
            model = BigramModel(alpha=0.01).fit(train)
            model.rng = random.Random(f"{SEED}-{temp}-{start}")
            gen.append(
                {
                    "temperature": temp,
                    "start": start,
                    "text": " ".join(model.generate(start, GEN_LEN, temp)),
                }
            )

    return {
        "corpus": CORPUS_URL,
        "words": len(words),
        "train_words": len(train),
        "val_words": len(val),
        "vocab_size": len(base.vocab),
        "top20": [[w, c] for w, c in base.word_counts.most_common(20)],
        "perplexity": ppl,
        "likelihood": {
            "sentence": " ".join(sentence),
            "shuffled": " ".join(shuffled),
            "alpha": 0.01,
            "logprob_sentence": round(base.logprob(sentence), 2),
            "logprob_shuffled": round(base.logprob(shuffled), 2),
            "unseen_pairs_in_sentence": unseen,
            "note": "без сглаживания невстреченная пара дала бы log 0 и сравнение было бы невозможно",
        },
        "generation": gen,
    }


def build_bpe(words: list[str], fast: bool) -> dict:
    num_merges = 200 if fast else 1500
    counts = Counter(words)
    print(f"[4/6] BPE: {len(counts)} типов слов, слияний {num_merges}", flush=True)
    merges = learn_bpe(counts, num_merges)
    ranks: dict[tuple[str, str], int] = {}
    for i, pair in enumerate(merges):
        ranks.setdefault(pair, i)

    print("[5/6] применяю слияния ко всему корпусу", flush=True)
    chars = sum(len(w) for w in words)
    tokens = sum(len(apply_merges(w, ranks)) for w in words)
    examples = {w: apply_merges(w, ranks) for w in ("наполеон", "сказала", "неудовольствие")}
    vocabulary = {tok for w in set(words) for tok in apply_merges(w, ranks)}
    return {
        "num_merges": len(merges),
        "vocab_size": len(vocabulary),
        "merges": [[a, b] for a, b in merges],
        # примеры кладём и на верхний уровень: тесты курса читают bpe["examples"],
        # схема задания держит их же внутри stats
        "examples": examples,
        "stats": {
            "chars": chars,
            "words": len(words),
            "tokens_bpe": tokens,
            "tokens_per_word": round(tokens / len(words), 4),
            "compression_vs_chars": round(chars / tokens, 4),
            "examples": examples,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    download_corpus(CORPUS_PATH)
    words = read_words(CORPUS_PATH)

    bigram = build_bigram(words)
    (ARTIFACTS / "bigram.json").write_text(
        json.dumps(bigram, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    bpe = build_bpe(words, args.fast)
    (ARTIFACTS / "bpe.json").write_text(json.dumps(bpe, ensure_ascii=False), encoding="utf-8")

    print(
        f"[6/6] готово: перплексия {bigram['perplexity']}, "
        f"токенов на слово {bpe['stats']['tokens_per_word']}, слияний {bpe['num_merges']}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
