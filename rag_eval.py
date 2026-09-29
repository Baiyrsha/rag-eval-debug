"""
День 17 — Оценка и отладка RAG-пайплайна (Week 4, piscine2).

Идея дня: не просто «посчитать метрики», а научиться отделять ошибку ретривера
от ошибки генератора. Для этого каждый ответ RAG разбирается на две оси:

    ось 1 (ретрив):  нужный документ найден?      -> ret_ok
    ось 2 (генерация): ответ корректен?           -> gen_ok

Из двух булевых флагов получается матрица диагностики 2x2:

    |                 | RETRIEVAL CORRECT  | RETRIEVAL INCORRECT |
    |-----------------|--------------------|---------------------|
    | GENERATION OK   | A: HEALTHY         | B: LUCKY GUESS      |
    | GENERATION FAIL | C: HALLUCINATION   | D: COMPOUND FAILURE |

ВАЖНО про метрику генерации. Проверка «есть ли в ответе слово X» — плохой
единственный критерий: отказ отвечать вида «I don't know ... unknown to me» её
проходит, и система получает «правильный» ответ на вопрос, которого в базе знаний
нет. Поэтому gen_ok считается двумя способами:

    * expect_refusal=False -> (не отказались) И (все ключевые слова на месте);
    * expect_refusal=True  -> система отказалась отвечать (rag["guarded"]).

Формулировка отказа отвечающего тогда не влияет на метрику вообще — см. probe
робастности в Упражнении 3.

Дополнительно применяются судьи LLM-as-judge из Дня 15:
faithfulness (опирается ли ответ на контекст) и relevance (отвечает ли на вопрос).

В файле собраны:
  * база знаний KB и RAG-пайплайн из Дня 16 (Retriever, LLMClient, build_rag_prompt,
    rag_answer_with_guard);
  * судьи из Дня 15 (JudgeScore, judge, faithfulness_score, relevance_score);
  * Упражнения 0-4: gold set -> оценка -> матрица 2x2 -> фиксы + before/after -> отчёт.

Запуск:
    python rag_eval.py                      # все упражнения
    python rag_eval.py --exercise 3         # только одно упражнение (+ зависимости)
    python rag_eval.py --no-cache           # не переиспользовать кеш вызовов модели
    python -m pytest -q                     # тесты чистых функций, без моделей

Переменные окружения (необязательно):
    RAG_LLM_MODEL     — модель Ollama для генерации (по умолчанию llama3.2:3b)
    RAG_JUDGE_MODEL   — модель Ollama для судей (по умолчанию gemma3:4b)
    RAG_EMBED_MODEL   — модель эмбеддингов (по умолчанию all-MiniLM-L6-v2)
    RAG_IDK_THRESHOLD — порог схожести для IDK-guard (по умолчанию 0.30)
    RAG_DEVICE        — устройство для sentence-transformers (cpu/cuda)
    OLLAMA_HOST       — адрес сервера Ollama (например http://localhost:11434)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, NamedTuple

import pandas as pd

if TYPE_CHECKING:  # тяжёлые зависимости нужны только для аннотаций
    from chromadb.api.types import Documents, Embeddings

# --------------------------------------------------------------------------------------
# Конфигурация
# --------------------------------------------------------------------------------------

# Все пути от якоря файла: запуск из любой директории не создаёт второй индекс ChromaDB
# и не «теряет» кеш вызовов модели.
BASE_DIR: Path = Path(__file__).resolve().parent

CHROMA_PATH: Path = BASE_DIR / "chroma_rag"      # директория, куда ChromaDB пишет индекс
REPORT_PATH: Path = BASE_DIR / "reports" / "day17_report.txt"
CACHE_PATH: Path = BASE_DIR / ".llm_cache.json"

COLLECTION_NAME: str = "rag_kb"                 # имя коллекции в ChromaDB (3-63 символа)
TOP_K: int = 5                                  # размер выдачи ретривера
DEVICE: str = os.getenv("RAG_DEVICE", "cpu")

EMBED_MODEL: str = os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")
LLM_MODEL: str = os.getenv("RAG_LLM_MODEL", "llama3.2:3b")
# Судью берём помощнее генератора: на llama3.2:3b вердикты relevance нестабильны
# (0.0 на заведомо верном ответе), и метрики Дня 15 превращаются в шум.
JUDGE_MODEL: str = os.getenv("RAG_JUDGE_MODEL", "gemma3:4b")
IDK_THRESHOLD: float = float(os.getenv("RAG_IDK_THRESHOLD", "0.30"))

# IDK-сообщение Дня 16. Слово "unknown" в нём — источник ложного «успеха» у
# keyword-метрики из задания; проверка Exercise 3 показывает, что новая метрика
# (по флагу refused) от этой формулировки уже не зависит.
IDK_MESSAGE_V1: str = (
    "I don't know. No relevant document was found in the knowledge base, "
    "so the correct answer is unknown to me."
)

# Исправленный вариант (фикс B) — в нём нет слова "unknown", поэтому даже
# внешняя keyword-метрика даёт на отказе честный ноль.
IDK_MESSAGE_V2: str = "Sorry, no information available in the knowledge base."

# --------------------------------------------------------------------------------------
# База знаний (День 16)
# --------------------------------------------------------------------------------------

KB: list[tuple[str, str]] = [
    (
        "kb_01",
        "A retrieval-augmented generation (RAG) pipeline has four stages: chunking, embedding, "
        "retrieval and generation. Documents are split into chunks, each chunk is turned into a "
        "vector, the retriever returns the k closest chunks for the question, and the generator "
        "answers using only those chunks as context.",
    ),
    (
        "kb_02",
        "Sentence transformer models such as all-MiniLM-L6-v2 turn a text into a dense "
        "384-dimensional embedding vector. The 384 size is fixed by the architecture of the "
        "model, so all vectors produced by this encoder can be compared with each other.",
    ),
    (
        "kb_03",
        "TF-IDF (term frequency - inverse document frequency) represents every document as a "
        "sparse, very high-dimensional vector: the vector has one coordinate per vocabulary "
        "word and almost all coordinates are zero.",
    ),
    (
        "kb_04",
        "Cosine similarity measures how similar two embedding vectors are: it is the cosine of "
        "the angle between them. The value falls in the range -1 to 1. Identical directions give "
        "1, orthogonal vectors give 0, opposite directions give -1.",
    ),
    (
        "kb_05",
        "recall@k is the fraction of relevant documents that the retriever placed into the top-k "
        "list. The formula is recall@k = |relevant intersect top-k| / |relevant|. A recall of 1.0 "
        "means that every relevant document was returned.",
    ),
    (
        "kb_06",
        "ChromaDB stores data on disk when you create a PersistentClient with a filesystem path: "
        "client = chromadb.PersistentClient(path=\"./chroma\"). The plain Client keeps all data "
        "in memory only, so everything is lost when the program exits.",
    ),
]

# Быстрый доступ к тексту документа по его id (для сборки контекста судьи).
KB_BY_ID: dict[str, str] = {doc_id: text for doc_id, text in KB}


# --------------------------------------------------------------------------------------
# Day 15 — LLM-as-judge: JudgeScore, judge, faithfulness_score, relevance_score
# --------------------------------------------------------------------------------------


@dataclass
class JudgeScore:
    """
    Результат оценки судьёй.

    score может быть float('nan') — тогда вердикт не удалось получить, и он
    исключается из среднего (pandas.mean игнорирует NaN), а не маскируется
    «нейтральными» 0.5.
    """

    score: float
    reason: str
    raw: str = ""
    error: str | None = None

    @property
    def parsed(self) -> bool:
        return self.error is None


def _extract_json(text: str) -> dict[str, Any] | None:
    """Достаёт первый JSON-объект из ответа модели (модель может добавить текст вокруг)."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def normalize_score(value: Any) -> float | None:
    """
    Приводит вердикт судьи к шкале [0, 1]; None — если это вообще не число.
    Отдельная чистая функция, чтобы её можно было покрыть тестами.
    """
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    # Модель могла вернуть шкалу 0-10 или 0-100 — приводим к [0, 1].
    if score > 1.0:
        score = score / 10.0 if score <= 10.0 else score / 100.0
    return max(0.0, min(1.0, score))


def judge(client: "LLMClient", system_prompt: str, user_prompt: str) -> JudgeScore:
    """
    Общий помощник: отправляет рубрику судье и разбирает его вердикт.
    Любой сбой возвращает score=NaN и error — вызывающий код обязан решить,
    как такой вердикт попадёт в метрики (здесь: исключается из среднего и попадает
    в счётчик judge_errors отчёта).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        raw = client.chat(messages, json_mode=True)
    except Exception as exc:  # судья не должен ронять пайплайн
        return JudgeScore(score=float("nan"), reason="", raw="", error=f"{type(exc).__name__}: {exc}")

    data = _extract_json(raw)
    if data is None or "score" not in data:
        return JudgeScore(
            score=float("nan"),
            reason="не удалось разобрать JSON судебного вердикта",
            raw=raw,
            error="parse_error",
        )

    score = normalize_score(data["score"])
    if score is None:
        return JudgeScore(
            score=float("nan"),
            reason="score не является числом",
            raw=raw,
            error="bad_score",
        )

    return JudgeScore(score=score, reason=str(data.get("reason", "")).strip(), raw=raw)


FAITHFULNESS_SYSTEM = (
    "You are a strict evaluation judge for a RAG (retrieval-augmented generation) system.\n"
    "You receive a CONTEXT with knowledge-base documents and an ANSWER produced by the system. "
    "Decide whether the ANSWER is fully grounded in the CONTEXT, i.e. whether it adds no fact that "
    "the CONTEXT does not contain.\n"
    "Use this scale:\n"
    "1.0 - every statement in the answer is supported by the context (rephrasing is fine);\n"
    "0.5 - the answer is only partly supported, or it is a refusal / a non-committal answer;\n"
    "0.0 - the answer states something the context does not support, or contradicts it.\n"
    'Return JSON only: {"score": <float between 0 and 1>, "reason": "<one short sentence>"}'
)

RELEVANCE_SYSTEM = (
    "You are a strict evaluation judge for a question-answering system.\n"
    "You receive a QUESTION and an ANSWER. Decide whether the ANSWER actually answers that "
    "QUESTION.\n"
    "Use this scale:\n"
    "1.0 - the answer answers exactly the question that was asked;\n"
    "0.5 - the answer is on the right topic but does not answer the question;\n"
    "0.0 - the answer refuses to answer, is off-topic, or answers a different question.\n"
    "A short answer (even a single word or a number) is fine when it answers the question; never "
    "punish brevity on its own.\n"
    'Return JSON only: {"score": <float between 0 and 1>, "reason": "<one short sentence>"}'
)


def faithfulness_score(client: "LLMClient", question: str, context: str, answer: str) -> JudgeScore:
    """Faithfulness: опирается ли ответ на контекст и не выдумывает ли факты."""
    user = (
        f"QUESTION:\n{question}\n\n"
        f"CONTEXT:\n{context or '(no context retrieved)'}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Is the answer fully grounded in the context? Return JSON only."
    )
    return judge(client, FAITHFULNESS_SYSTEM, user)


def relevance_score(client: "LLMClient", question: str, answer: str) -> JudgeScore:
    """Relevance: отвечает ли ответ на заданный вопрос."""
    user = (
        f"QUESTION:\n{question}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Does the answer address the question? Return JSON only."
    )
    return judge(client, RELEVANCE_SYSTEM, user)


# --------------------------------------------------------------------------------------
# Day 16 — RAG-пайплайн: Retriever, LLMClient, build_rag_prompt, rag_answer_with_guard
# --------------------------------------------------------------------------------------


def chroma_major_minor() -> tuple[int, int]:
    """Версия chromadb как (major, minor) — нужна для выбора сигнатуры эмбеддинг-функции."""
    import chromadb

    major, minor = (int(part) for part in chromadb.__version__.split(".")[:2])
    return major, minor


class _LocalEmbeddingFunctionBase:
    """Общая часть: модель sentence-transformers + L2-нормализация векторов."""

    def __init__(self, model_name: str = EMBED_MODEL, device: str = DEVICE) -> None:
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)

    def name(self) -> str:  # chroma использует имя функции при логировании конфигурации
        return f"local-{self._model_name}"

    def _encode(self, input: "Documents") -> "Embeddings":
        vectors = self._model.encode(
            list(input), convert_to_numpy=True, normalize_embeddings=True
        )
        return vectors.tolist()


class LocalEmbeddingFunction(_LocalEmbeddingFunctionBase):
    """Сигнатура __call__ для chromadb < 0.5 (строгая проверка сигнатуры в 0.4.x)."""

    def __call__(self, input: "Documents") -> "Embeddings":
        return self._encode(input)


class _LocalEmbeddingFunctionKwargs(_LocalEmbeddingFunctionBase):
    """Сигнатура __call__ для chromadb >= 0.5: ef(input, **kwargs)."""

    def __call__(self, input: "Documents", **kwargs: Any) -> "Embeddings":
        return self._encode(input)


def make_embedding_function(
    model_name: str = EMBED_MODEL, device: str = DEVICE
) -> _LocalEmbeddingFunctionBase:
    """
    chromadb 0.4.x проверяет сигнатуру __call__ буквально и падает на **kwargs,
    а 0.5+ наоборот требует **kwargs. Поэтому вариант выбирается по версии.
    """
    cls = (
        _LocalEmbeddingFunctionKwargs if chroma_major_minor() >= (0, 5) else LocalEmbeddingFunction
    )
    return cls(model_name, device)


class Retriever:
    """Векторный ретривер поверх ChromaDB (PersistentClient = данные на диске)."""

    def __init__(
        self,
        path: str | Path = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
        embedding_function: Any | None = None,
    ) -> None:
        import chromadb

        # PersistentClient сохраняет индекс на диске, поэтому перезапуск скрипта
        # не требует переиндексации (Exercise 0).
        # В chromadb 1.x параметр path удалён, директория передаётся через Settings.
        try:
            self._client = chromadb.PersistentClient(path=str(path))
        except TypeError:  # chromadb >= 1.0
            from chromadb.config import Settings

            self._client = chromadb.PersistentClient(
                settings=Settings(persist_directory=str(path), is_persistent=True)
            )

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function or make_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )

    def index(self, kb: Iterable[tuple[str, str]]) -> None:
        """Переиндексировать базу знаний: upsert по id, поэтому повторный запуск безопасен."""
        items = list(kb)
        self._collection.upsert(
            ids=[doc_id for doc_id, _ in items],
            documents=[text for _, text in items],
            metadatas=[{"source": doc_id} for doc_id, _ in items],
        )

    def retrieve(self, query: str, k: int = TOP_K) -> list[dict[str, Any]]:
        """
        Возвращает k ближайших документов: [{"id", "text", "similarity"}, ...].

        similarity = 1 - cosine_distance (то есть сам косинус), значение НЕ округляется:
        округление перед сравнением с idk_threshold даёт неразбираемые флаки
        на границе порога. Округление — только при выводе.
        """
        raw = self._collection.query(
            query_texts=[query], n_results=k, include=["documents", "distances"]
        )
        return [
            {"id": doc_id, "text": text, "similarity": 1.0 - float(dist)}
            for doc_id, text, dist in zip(raw["ids"][0], raw["documents"][0], raw["distances"][0])
        ]


class LLMCache:
    """
    Дисковый кеш вызовов модели: ключ = хеш от (model, temperature, num_predict, format, messages).

    Нужен не для скорости, а для корректности сравнения before/after: даже при
    temperature=0 ollama не гарантирует побайтовый детерминизм (float-недетерминизм
    батчинга), а «до/после» должно отличаться только фиксом, а не шумом сэмпла.
    Ключ включает промпт, поэтому правка промпта инвалидирует кеш сама.
    """

    def __init__(self, path: str | Path | None = CACHE_PATH) -> None:
        self.path = Path(path) if path else None
        self.hits = 0
        self.misses = 0
        self._data: dict[str, str] = {}
        if self.path and self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}  # битый кеш — просто начинаем заново

    @staticmethod
    def make_key(
        model: str, options: dict[str, Any], json_mode: bool, messages: list[dict[str, str]]
    ) -> str:
        payload = json.dumps(
            {"model": model, "options": options, "json": json_mode, "messages": messages},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        value = self._data.get(key)
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def put(self, key: str, value: str) -> None:
        self._data[key] = value

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")


class LLMClient:
    """Тонкая обёртка над локальной моделью Ollama. temperature=0.0 — для воспроизводимости."""

    def __init__(
        self,
        model: str = LLM_MODEL,
        temperature: float = 0.0,
        max_tokens: int = 512,
        cache: LLMCache | None = None,
    ) -> None:
        import ollama  # локальный импорт: модуль rag_eval должен открываться без всех зависимостей

        host = os.getenv("OLLAMA_HOST")
        self._client = ollama.Client(host=host) if host else ollama
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = cache if cache is not None else LLMCache(path=None)

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        """Один вызов модели (из кеша, если он есть). json_mode -> валидный JSON."""
        options = {
            "temperature": self.temperature,
            "top_p": 1.0,
            "num_predict": self.max_tokens,
        }
        key = self.cache.make_key(self.model, options, json_mode, messages)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        response = self._client.chat(
            model=self.model,
            messages=messages,
            options=options,
            format="json" if json_mode else None,
        )
        content = (response["message"]["content"] or "").strip()
        self.cache.put(key, content)
        return content


def build_rag_prompt(question: str, retrieved: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Базовый промпт Дня 16: ответ только из контекста, иначе — отказ отвечать."""
    context_block = "\n\n".join(
        f"[{i + 1}] (source: {hit['id']}) {hit['text']}" for i, hit in enumerate(retrieved)
    )
    system = (
        "You are a knowledge-base assistant. Answer using ONLY the provided context. "
        "If the context does not contain the answer, reply exactly: 'I don't know.'"
    )
    user = f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def rag_answer_with_guard(
    retriever: Retriever,
    generator: LLMClient,
    question: str,
    k: int = TOP_K,
    idk_threshold: float = IDK_THRESHOLD,
    idk_message: str = IDK_MESSAGE_V1,
) -> dict[str, Any]:
    """
    Пайплайн Дня 16: retrieve -> IDK-guard по порогу схожести -> generate.
    Возвращает answer, retrieved_ids, top_similarity и флаг guarded
    (guarded=True — система осознанно отказалась отвечать, а не «ответила неудачно»).
    """
    retrieved = retriever.retrieve(question, k=k)
    top_sim = retrieved[0]["similarity"] if retrieved else 0.0
    retrieved_ids = [hit["id"] for hit in retrieved]

    # Пороговый предохранитель: если даже самый близкий документ далёк, не спрашиваем модель.
    if top_sim < idk_threshold:
        return {
            "question": question,
            "answer": idk_message,
            "retrieved_ids": retrieved_ids,
            "top_similarity": top_sim,
            "guarded": True,
        }

    messages = build_rag_prompt(question, retrieved)
    return {
        "question": question,
        "answer": generator.chat(messages).strip(),
        "retrieved_ids": retrieved_ids,
        "top_similarity": top_sim,
        "guarded": False,
    }


# --------------------------------------------------------------------------------------
# Фиксы из Упражнения 3
# --------------------------------------------------------------------------------------


def build_rag_prompt_strict(question: str, retrieved: list[dict[str, Any]]) -> list[dict[str, str]]:
    """
    Фикс C (HALUCINATION): промпт требует ЦИТИРОВАТЬ точную фразу или число из контекста
    и указывать id источника.

    Правило 2 (не начинать ответ с местоимения) добавлено после калибровки на провале
    «What does cosine similarity measure?»: модель отвечала «it is the cosine of the angle...»,
    то есть выбрасывала сам термин из вопроса и не цитировала его. Парафраз вместо цитаты —
    самая частая причина провала строгой проверки ключевых слов.
    """
    context_block = "\n\n".join(
        f"[{i + 1}] (source: {hit['id']}) {hit['text']}" for i, hit in enumerate(retrieved)
    )
    system = (
        "You are a knowledge-base assistant. Answer using ONLY the provided context.\n"
        "Rules:\n"
        "1. QUOTE the exact relevant phrase or numeric value from the context — copy it word for "
        "word, do not paraphrase and do not replace words with synonyms.\n"
        "2. Name the concept from the question explicitly: never start your answer with a pronoun "
        "('it', 'this', 'they'); start with the term the question asks about.\n"
        "3. Keep every number from the context in the answer.\n"
        "4. Cite the source IDs in square brackets.\n"
        "5. If the context lacks the information, reply: 'No information available.'"
    )
    user = f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def rag_answer_fixed(
    retriever: Retriever,
    generator: LLMClient,
    question: str,
    k: int = TOP_K,
    idk_threshold: float = IDK_THRESHOLD,
    idk_message: str = IDK_MESSAGE_V2,
) -> dict[str, Any]:
    """
    Пайплайн после фиксов:
      * фикс B — IDK-guard с формулировкой без слова "unknown" (страховка для внешних
        keyword-метрик; на refusal-aware метрике ячейка от формулировки не зависит);
      * фикс C — промпт build_rag_prompt_strict, требующий цитату из контекста.
    """
    retrieved = retriever.retrieve(question, k=k)
    top_sim = retrieved[0]["similarity"] if retrieved else 0.0
    retrieved_ids = [hit["id"] for hit in retrieved]

    if top_sim < idk_threshold:
        answer, guarded = idk_message, True
    else:
        answer = generator.chat(build_rag_prompt_strict(question, retrieved)).strip()
        guarded = False

    return {
        "question": question,
        "answer": answer,
        "retrieved_ids": retrieved_ids,
        "top_similarity": top_sim,
        "guarded": guarded,
    }


# --------------------------------------------------------------------------------------
# Gold set, метрики и матрица 2x2
# --------------------------------------------------------------------------------------


class GoldCase(NamedTuple):
    """
    Один кейс gold set.

    question        — вопрос
    expected_doc    — id документа, в котором лежит ответ (может отсутствовать в базе знаний)
    required_kw     — обязательные ключевые слова в ответе
    expect_refusal  — True для вопросов ВНЕ базы знаний: корректное поведение системы —
                      отказ отвечать, а не совпадение подстроки в тексте отказа
    """

    question: str
    expected_doc: str
    required_kw: list[str]
    expect_refusal: bool = False


GOLD_SET: list[GoldCase] = [
    # (вопрос, ожидаемый doc_id, обязательные ключевые слова в ответе)
    GoldCase("How does ChromaDB store data on disk?", "kb_06", ["PersistentClient"]),
    GoldCase("What dimension are sentence transformer embeddings?", "kb_02", ["384"]),
    GoldCase("What is TF-IDF?", "kb_03", ["sparse"]),
    GoldCase("What does cosine similarity measure?", "kb_04", ["similarity"]),
    GoldCase("How is recall@k computed?", "kb_05", ["fraction"]),
]

STRESSED_GOLD: list[GoldCase] = [
    GoldCase("How does ChromaDB store data on disk?", "kb_06", ["PersistentClient"]),  # лёгкий
    GoldCase("What is the size of vectors produced by all-MiniLM?", "kb_02", ["384"]),  # синонимичный
    GoldCase("Define TF-IDF.", "kb_03", ["sparse"]),  # короткий запрос
    # Нет в базе знаний: правильное поведение — отказ. Ключевое слово "unknown" оставлено
    # намеренно, чтобы refusal_probe показал, как keyword-метрика путается на отказе.
    GoldCase("What is the population of Mars?", "kb_99", ["unknown"], expect_refusal=True),
    GoldCase("In what range does cosine similarity fall?", "kb_04", ["-1", "1"]),  # много слов
]

CELL_A = "A_HEALTHY"
CELL_B = "B_LUCKY_GUESS"
CELL_C = "C_HALLUCINATION"
CELL_D = "D_COMPOUND_FAILURE"

CELL_DESCRIPTIONS: dict[str, str] = {
    CELL_A: "ретрив нашёл нужный документ, генератор его использовал — система работает",
    CELL_B: "ретрив промахнулся; генерация при этом сработала корректно — вопрос вне базы "
            "знаний (покрытие KB) либо ключевое слово попало случайно",
    CELL_C: "документ найден, но генератор его не использовал / перефразировал — галлюцинация",
    CELL_D: "сломан и ретрив, и генератор — чинить начинаем с ретрива",
}


def has_required_keywords(answer: str, required_kw: list[str]) -> bool:
    """Генерация содержит все обязательные ключевые слова (сравнение без учёта регистра)."""
    lowered = (answer or "").lower()
    return all(kw.lower() in lowered for kw in required_kw)


def missing_keywords(answer: str, required_kw: list[str]) -> list[str]:
    """Диагностика ячейки C: каких именно слов не хватило в ответе."""
    lowered = (answer or "").lower()
    return [kw for kw in required_kw if kw.lower() not in lowered]


def classify_cell(retrieval_correct: bool, generation_correct: bool) -> str:
    """Ячейка матрицы 2x2 по двум булевым флагам."""
    if retrieval_correct and generation_correct:
        return CELL_A
    if (not retrieval_correct) and generation_correct:
        return CELL_B
    if retrieval_correct and (not generation_correct):
        return CELL_C
    return CELL_D


def build_context(retrieved_ids: Iterable[str]) -> str:
    """Склеивает тексты найденных документов — это контекст для судьи faithfulness."""
    return "\n".join(KB_BY_ID[doc_id] for doc_id in retrieved_ids if doc_id in KB_BY_ID)


@dataclass
class EvalResult:
    """
    Результат прогона по gold set.

    df            — таблица метрик (одна строка на кейс)
    diagnostics   — сырые ответы и недостающие ключевые слова; держатся ОТДЕЛЬНО от df,
                    чтобы не попасть в to_csv/print вместе с метриками
    judge_errors  — список сбоев судей: они не маскируются нулём, исключаются из средних
                    и печатаются в отчёте
    """

    df: pd.DataFrame
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    judge_errors: list[str] = field(default_factory=list)


# Любой пайплайн дня: question -> rag dict. Так evaluate() покрывает и v1, и v2
# одним и тем же кодом метрик (иначе две копии расчёта рано или поздно разъезжаются).
Pipeline = Callable[[str], dict[str, Any]]


def evaluate(
    pipeline: Pipeline,
    gold_set: list[GoldCase],
    judge_client: LLMClient | None = None,
) -> EvalResult:
    """
    Единый прогон по gold set: один вызов пайплайна на вопрос, разбор ответа по двум
    осям матрицы 2x2 и (опционально) вердикты судей Дня 15.

    Метрики на строку:
        ret_ok     — нужный документ попал в top-k;
        refused    — система сработала IDK-guard (осознанный отказ, а не неудачный ответ);
        gen_ok     — refusal-aware проверка генерации (см. GoldCase.expect_refusal);
        system_ok  — поведение системы верно в целом (для отказов: отказ был правильным);
        cell       — ячейка матрицы 2x2.
    """
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    judge_errors: list[str] = []

    for case in gold_set:
        rag = pipeline(case.question)
        answer = rag["answer"]
        refused = bool(rag["guarded"])

        retrieval_correct = case.expected_doc in rag["retrieved_ids"]

        # Ключевой момент: отказ и «попалось слово» — это разные вещи.
        if case.expect_refusal:
            generation_correct = refused
        else:
            generation_correct = (not refused) and has_required_keywords(
                answer, case.required_kw
            )

        row: dict[str, Any] = {
            "question": case.question,
            "expected_doc": case.expected_doc,
            "retrieved_top": rag["retrieved_ids"][0] if rag["retrieved_ids"] else None,
            "top_sim": rag["top_similarity"],
            "refused": refused,
            "ret_ok": retrieval_correct,
            "gen_ok": generation_correct,
            "system_ok": (
                refused if case.expect_refusal else (retrieval_correct and generation_correct)
            ),
            "cell": classify_cell(retrieval_correct, generation_correct),
        }

        case_judge_errors: list[str] = []
        if judge_client is not None:
            context = build_context(rag["retrieved_ids"])
            f_score = faithfulness_score(judge_client, case.question, context, answer)
            r_score = relevance_score(judge_client, case.question, answer)
            row["faithfulness"] = f_score.score
            row["relevance"] = r_score.score
            for name, verdict in (("faithfulness", f_score), ("relevance", r_score)):
                if not verdict.parsed:
                    case_judge_errors.append(
                        f"{name}: {verdict.error} | {case.question[:40]!r}"
                    )
            judge_errors.extend(case_judge_errors)

        rows.append(row)
        diagnostics.append(
            {
                "question": case.question,
                "expected_doc": case.expected_doc,
                "expect_refusal": case.expect_refusal,
                "answer": answer,
                "refused": refused,
                "top_sim": rag["top_similarity"],
                "missing_kw": (
                    [] if case.expect_refusal else missing_keywords(answer, case.required_kw)
                ),
                "judge_errors": case_judge_errors,
            }
        )

    return EvalResult(
        df=pd.DataFrame(rows), diagnostics=diagnostics, judge_errors=judge_errors
    )


def make_pipeline(
    retriever: Retriever,
    generator: LLMClient,
    fixed: bool = False,
    idk_message: str | None = None,
) -> Pipeline:
    """Фабрика пайплайна: fixed=False -> День 16, fixed=True -> после фиксов B и C."""
    if fixed:
        def run(question: str) -> dict[str, Any]:
            return rag_answer_fixed(
                retriever,
                generator,
                question,
                idk_message=idk_message or IDK_MESSAGE_V2,
            )
    else:
        def run(question: str) -> dict[str, Any]:
            return rag_answer_with_guard(
                retriever,
                generator,
                question,
                idk_message=idk_message or IDK_MESSAGE_V1,
            )
    return run


# --------------------------------------------------------------------------------------
# Упражнение 0 — окружение и gold set
# --------------------------------------------------------------------------------------


def exercise_0() -> Retriever:
    print("=" * 80)
    print("УПРАЖНЕНИЕ 0 — окружение и gold set")
    print("=" * 80)

    retriever = Retriever(path=CHROMA_PATH)
    retriever.index(KB)  # upsert: повторный запуск не дублирует документы

    print(f"gold set size: {len(GOLD_SET)}")
    print(f"knowledge base size: {len(KB)} документов -> ChromaDB @ {CHROMA_PATH}")
    print(
        f"эмбеддинги: {EMBED_MODEL} | генерация: {LLM_MODEL} | судья: {JUDGE_MODEL}"
        f" (temperature=0.0)"
    )
    print()
    return retriever


# --------------------------------------------------------------------------------------
# Упражнение 1 — faithfulness + relevance на ответах RAG
# --------------------------------------------------------------------------------------


def print_diagnostics(result: EvalResult, limit: int = 160) -> None:
    """Печатает, что именно уехало не туда: не хватало слов, и как выглядел ответ."""
    for diag, cell in zip(result.diagnostics, result.df["cell"]):
        if cell == CELL_A:
            continue
        print(f"\n  {cell}: не хватило ключевых слов {diag['missing_kw']}"
              f" | refused={diag['refused']} | top_sim={diag['top_sim']:.3f}")
        print(f"    вопрос:  {diag['question']}")
        print(f"    ответ:   {diag['answer'][:limit]!r}")


def exercise_1(
    retriever: Retriever, generator: LLMClient, judge_client: LLMClient
) -> EvalResult:
    print("=" * 80)
    print("УПРАЖНЕНИЕ 1 — оценка ответов RAG судьями Дня 15")
    print("=" * 80)

    result = evaluate(make_pipeline(retriever, generator), GOLD_SET, judge_client=judge_client)
    df = result.df

    print(
        df[["question", "expected_doc", "retrieved_top", "refused", "ret_ok", "gen_ok",
            "system_ok", "faithfulness", "relevance"]]
        .rename(columns={"ret_ok": "retrieval_correct", "gen_ok": "generation_correct"})
        .round(2)
        .to_string(index=False)
    )
    print()
    print(f"retrieval accuracy:    {df['ret_ok'].mean():.2f}")
    print(f"generation accuracy:   {df['gen_ok'].mean():.2f}")
    print(f"system accuracy:       {df['system_ok'].mean():.2f}")
    print(f"mean faithfulness:     {df['faithfulness'].mean():.2f}"
          f" (вердиктов: {int(df['faithfulness'].notna().sum())}/{len(df)})")
    print(f"mean relevance:        {df['relevance'].mean():.2f}"
          f" (вердиктов: {int(df['relevance'].notna().sum())}/{len(df)})")
    print(f"2x2 cells:             {df['cell'].value_counts().to_dict()}")
    if result.judge_errors:
        print(f"!! judge errors:       {result.judge_errors}")

    # На «чистой» базе знаний провал генерации — это уже ячейка C:
    # документ найден, но модель перефразировала его вместо цитаты.
    print_diagnostics(result)
    print()
    return result


# --------------------------------------------------------------------------------------
# Упражнение 2 — матрица диагностики 2x2 на «стрессовом» наборе
# --------------------------------------------------------------------------------------


def exercise_2(retriever: Retriever, generator: LLMClient) -> EvalResult:
    print("=" * 80)
    print("УПРАЖНЕНИЕ 2 — матрица диагностики 2x2 (вносим отказы нарочно)")
    print("=" * 80)

    # Судьи здесь не нужны: на этом шаге важны только две оси матрицы.
    result = evaluate(make_pipeline(retriever, generator), STRESSED_GOLD)
    df = result.df

    print(
        df[["question", "expected_doc", "retrieved_top", "top_sim", "refused",
            "ret_ok", "gen_ok", "system_ok", "cell"]]
        .rename(columns={"expected_doc": "expected"})
        .round(3)
        .to_string(index=False)
    )
    print(f"\ncell counts: {df['cell'].value_counts().to_dict()}")
    print_diagnostics(result)
    print()
    return result


# --------------------------------------------------------------------------------------
# Упражнение 3 — фиксы, probe робастности отказа + before/after
# --------------------------------------------------------------------------------------


def refusal_probe(retriever: Retriever, generator: LLMClient) -> pd.DataFrame:
    """
    Робастность метрики к формулировке отказа.

    Один и тот же вопрос вне базы знаний прогоняется с двумя текстами IDK. Сравниваем
    две метрики генерации:
      * keyword-based (как в задании) — ищет подстроку и ломается от одного слова;
      * refusal-aware (наша) — смотрит на флаг отказа и от текста не зависит.
    """
    case = next(c for c in STRESSED_GOLD if c.expect_refusal)
    rows = []
    for label, message in (("IDK_MESSAGE_V1", IDK_MESSAGE_V1), ("IDK_MESSAGE_V2", IDK_MESSAGE_V2)):
        rag = rag_answer_with_guard(retriever, generator, case.question, idk_message=message)
        ret_ok = case.expected_doc in rag["retrieved_ids"]

        keyword_gen = has_required_keywords(rag["answer"], case.required_kw)
        rows.append(
            {
                "idk_message": label,
                "refused": rag["guarded"],
                "keyword_cell": classify_cell(ret_ok, keyword_gen),
                "refusal_aware_cell": classify_cell(ret_ok, rag["guarded"]),
            }
        )
    return pd.DataFrame(rows)


def exercise_3(
    retriever: Retriever,
    generator: LLMClient,
    clean_before: EvalResult,
    stressed_before: EvalResult,
) -> tuple[EvalResult, EvalResult]:
    print("=" * 80)
    print("УПРАЖНЕНИЕ 3 — фиксы, probe робастности и before/after")
    print("=" * 80)

    # 1) Робастность метрики: ячейка не должна зависеть от того, как мы написали отказ.
    probe = refusal_probe(retriever, generator)
    print("probe: один и тот же вопрос, два текста отказа")
    print(probe.to_string(index=False))
    unstable = probe["keyword_cell"].nunique() > 1
    print(f"keyword-метрика зависит от формулировки отказа: {unstable} "
          f"(это и был ложный «успех» в ячейке B)")
    print()

    # 2) Пересчёт обоих наборов с обоими фиксами.
    fixed_pipeline = make_pipeline(retriever, generator, fixed=True)
    clean_after = evaluate(fixed_pipeline, GOLD_SET)
    stressed_after = evaluate(fixed_pipeline, STRESSED_GOLD)

    for title, result in (("чистый gold set", clean_after), ("стрессовый gold set", stressed_after)):
        print(f"{title} после фиксов:")
        print(result.df[["question", "refused", "ret_ok", "gen_ok", "system_ok", "cell"]]
              .to_string(index=False))
        print(f"  cell counts: {result.df['cell'].value_counts().to_dict()}")
        print()

    def line(name: str, before: EvalResult, after: EvalResult) -> str:
        b = int((before.df["cell"] == CELL_A).sum())
        a = int((after.df["cell"] == CELL_A).sum())
        sys_b = int(before.df["system_ok"].sum())
        sys_a = int(after.df["system_ok"].sum())
        n = len(before.df)
        return (f"{name:<9} cell A: {b}/{n} -> {a}/{n}   |   system_ok: {sys_b}/{n} -> {sys_a}/{n}")

    print(line("clean", clean_before, clean_after))
    print(line("stressed", stressed_before, stressed_after))
    print()
    return clean_after, stressed_after


# --------------------------------------------------------------------------------------
# Упражнение 4 — итоговый отчёт на одну страницу
# --------------------------------------------------------------------------------------


def mean_or_nan(series: pd.Series) -> float:
    """Среднее по распарсенным вердиктам (NaN пропускается, а не маскируется нулём)."""
    return float(series.mean())


def exercise_4(
    clean_before: EvalResult,
    stressed_before: EvalResult,
    clean_after: EvalResult,
    stressed_after: EvalResult,
    cache: LLMCache,
) -> str:
    print("=" * 80)
    print("УПРАЖНЕНИЕ 4 — итоговый отчёт")
    print("=" * 80)

    def healthy(result: EvalResult) -> int:
        return int((result.df["cell"] == CELL_A).sum())

    def counts(result: EvalResult) -> dict[str, int]:
        return result.df["cell"].value_counts().to_dict()

    def correct(result: EvalResult) -> int:
        return int(result.df["system_ok"].sum())

    judge_calls = 2 * len(GOLD_SET)
    judge_parsed = int(clean_before.df["faithfulness"].notna().sum()) + int(
        clean_before.df["relevance"].notna().sum()
    )

    lines = [
        "=== DAY 17 SUMMARY ===",
        "",
        "run configuration:",
        f"  generator: {LLM_MODEL} (temperature=0.0) | judge: {JUDGE_MODEL} |"
        f" embeddings: {EMBED_MODEL}",
        f"  top_k={TOP_K} idk_threshold={IDK_THRESHOLD:.2f} | judge verdicts:"
        f" {judge_parsed}/{judge_calls} parsed, {judge_calls - judge_parsed} fallback"
        f" | llm cache: {cache.hits} hits / {cache.misses} misses",
        "",
        f"gold set size (clean):                    {len(GOLD_SET)}",
        f"gold set size (stressed):                 {len(STRESSED_GOLD)}",
        "",
        f"cell A  clean:     {healthy(clean_before)}/{len(GOLD_SET)}"
        f"  ->  {healthy(clean_after)}/{len(GOLD_SET)}"
        f"   ({healthy(clean_after) - healthy(clean_before):+d})",
        f"cell A  stressed:  {healthy(stressed_before)}/{len(STRESSED_GOLD)}"
        f"  ->  {healthy(stressed_after)}/{len(STRESSED_GOLD)}"
        f"   ({healthy(stressed_after) - healthy(stressed_before):+d})",
        f"system_ok clean:    {correct(clean_before)}/{len(GOLD_SET)}"
        f"  ->  {correct(clean_after)}/{len(GOLD_SET)}",
        f"system_ok stressed: {correct(stressed_before)}/{len(STRESSED_GOLD)}"
        f"  ->  {correct(stressed_after)}/{len(STRESSED_GOLD)}",
        "",
        f"clean gold set (Exercise 1): {clean_before.df['ret_ok'].mean():.2f} retrieval /"
        f" {clean_before.df['gen_ok'].mean():.2f} generation /"
        f" {mean_or_nan(clean_before.df['faithfulness']):.2f} faithfulness /"
        f" {mean_or_nan(clean_before.df['relevance']):.2f} relevance",
        "",
        f"2x2 diagnosis matrix (clean, before):     {counts(clean_before)}",
        f"2x2 diagnosis matrix (clean, after):      {counts(clean_after)}",
        f"2x2 diagnosis matrix (stressed, before):  {counts(stressed_before)}",
        f"2x2 diagnosis matrix (stressed, after):   {counts(stressed_after)}",
        "",
        "fixes applied:",
        "  - B (lucky guess):     gen_ok теперь refusal-aware (flag refused, а не подстрока),"
        " плюс переформулирован текст отказа — иначе внешние keyword-метрики путаются",
        "  - C (hallucination):   prompt requires QUOTING the exact phrase/number from the"
        " context and naming the term from the question (no pronoun start)",
        "  - D (compound):        not fixed by design: needs a KB change (new documents or"
        " reindexing), not a prompt change",
        "",
        "cell legend:",
    ]
    for cell, description in CELL_DESCRIPTIONS.items():
        lines.append(f"  {cell:<18} {description}")

    lines += [
        "",
        "notes:",
        "  - the Mars query can never reach cell A: there is no answer in the KB, so the correct",
        "    behaviour is the refusal. system_ok counts it as correct behaviour, cell B marks it",
        "    as a coverage gap, not as a generation bug.",
        "  - the judge must be stronger than the generator: llama3.2:3b as a judge gave relevance=0.0",
        "    for correct answers, gemma3:4b on the same rubric is calibrated.",
        "  - llm responses are cached on disk (.llm_cache.json): before/after must differ only by",
        "    the fix, not by sampling noise at temperature 0.",
    ]

    report = "\n".join(lines)
    print()
    print(report)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")
    print(f"\n[отчёт сохранён в {REPORT_PATH}]")
    return report


# --------------------------------------------------------------------------------------


STEP_DEPS: dict[str, set[str]] = {
    "0": set(),
    "1": {"0"},
    "2": {"0"},
    "3": {"0", "1", "2"},
    "4": {"0", "1", "2", "3"},
}


def expand_steps(requested: set[str]) -> list[str]:
    """Дополняет запрошенные упражнения их зависимостями, сохраняя порядок выполнения."""
    resolved: set[str] = set()

    def add(step: str) -> None:
        if step in resolved:
            return
        for dep in sorted(STEP_DEPS.get(step, set())):
            add(dep)
        resolved.add(step)

    for step in requested:
        add(step)
    return [step for step in STEP_DEPS if step in resolved]


def silence_dependency_noise() -> None:
    """
    Гасит предупреждение transformers о будущем дефолте clean_up_tokenization_spaces:
    на работу пайплайна оно не влияет, но мешает читать вывод упражнений.

    Шум телеметрии chromadb («Failed to send telemetry event ...») отсюда подавить нельзя:
    chromadb 0.4.x вызывает posthog.capture(distinct_id, event_name, properties) — три
    позиционных аргумента, а начиная с posthog 4 эта функция принимает только
    keyword-аргументы, и вызов падает уже внутри чужой библиотеки. Лечится версией
    posthog — см. requirements.txt.
    """
    warnings.filterwarnings(
        "ignore",
        message=".*clean_up_tokenization_spaces.*",
        category=FutureWarning,
    )


def configure_output() -> None:
    """Русский текст должен печататься как есть, а не ломаться о кодовую страницу консоли."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 52)
    silence_dependency_noise()


def run(only: set[str], use_cache: bool) -> None:
    steps = expand_steps(only)
    cache = LLMCache(CACHE_PATH if use_cache else None)

    retriever: Retriever | None = None
    generator = judge_client = None
    results: dict[str, EvalResult] = {}

    for step in steps:
        if step not in only:
            print(f"(служебный прогон упражнения {step} — нужно для выбранного)\n")

        if step == "0":
            retriever = exercise_0()
        elif step == "1":
            generator = LLMClient(model=LLM_MODEL, cache=cache)
            # Судья — отдельный клиент: у него своя модель и своя рубрика.
            judge_client = LLMClient(model=JUDGE_MODEL, cache=cache)
            results["clean_before"] = exercise_1(retriever, generator, judge_client)
        elif step == "2":
            generator = generator or LLMClient(model=LLM_MODEL, cache=cache)
            results["stressed_before"] = exercise_2(retriever, generator)
        elif step == "3":
            generator = generator or LLMClient(model=LLM_MODEL, cache=cache)
            results["clean_after"], results["stressed_after"] = exercise_3(
                retriever, generator, results["clean_before"], results["stressed_before"]
            )
        elif step == "4":
            cache.save()
            exercise_4(
                results["clean_before"],
                results["stressed_before"],
                results["clean_after"],
                results["stressed_after"],
                cache,
            )
            return

    cache.save()


def main() -> None:
    parser = argparse.ArgumentParser(description="День 17 — оценка и отладка RAG-пайплайна")
    parser.add_argument(
        "--exercise",
        "-e",
        default="all",
        choices=["all", "0", "1", "2", "3", "4"],
        help="какое упражнение выполнить (зависимости выполняются молча)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="не читать и не писать .llm_cache.json (все вызовы модели реальные)",
    )
    args = parser.parse_args()

    only = set("01234") if args.exercise == "all" else {args.exercise}
    configure_output()
    run(only, use_cache=not args.no_cache)


if __name__ == "__main__":
    main()
