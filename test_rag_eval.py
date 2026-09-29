"""
Тесты Дня 17.

Проверяются только чистые функции и метрики — ни моделей, ни ChromaDB, ни сети.
Импорт rag_eval лёгкий: chromadb / sentence-transformers / ollama грузятся лениво,
внутри классов, поэтому тесты поднимаются за секунды.

    python -m pytest -q
"""

from __future__ import annotations

import math
import shutil

import pytest

import rag_eval as R


@pytest.fixture
def tmp_dir():
    """Временный каталог рядом с проектом: системный temp на некоторых машинах недоступен."""
    path = R.BASE_DIR / ".pytest_tmp"
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Матрица 2x2
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ret_ok", "gen_ok", "expected"),
    [
        (True, True, R.CELL_A),
        (False, True, R.CELL_B),
        (True, False, R.CELL_C),
        (False, False, R.CELL_D),
    ],
)
def test_classify_cell_covers_all_four_cells(ret_ok: bool, gen_ok: bool, expected: str) -> None:
    assert R.classify_cell(ret_ok, gen_ok) == expected


def test_classify_cell_is_exhaustively_consistent() -> None:
    """Для любой пары флагов ячейка ровно одна, и A ↔ «обе оси верны». падают ровно A и D."""
    cells = {
        R.classify_cell(r, g)
        for r in (True, False)
        for g in (True, False)
    }
    assert cells == {R.CELL_A, R.CELL_B, R.CELL_C, R.CELL_D}


# --------------------------------------------------------------------------------------
# Проверка ключевых слов
# --------------------------------------------------------------------------------------


def test_keywords_are_case_insensitive() -> None:
    assert R.has_required_keywords("Uses PersistentClient for disk", ["persistentclient"])


def test_all_keywords_are_required_not_any() -> None:
    assert not R.has_required_keywords("range -1 to 1", ["-1", "cosine"])
    assert R.has_required_keywords("range -1 to 1", ["-1", "1"])


def test_empty_answer_and_empty_keywords() -> None:
    assert R.has_required_keywords("", ["384"]) is False
    assert R.has_required_keywords("anything", []) is True  # пустой список = нечего проверять


def test_missing_keywords_reports_only_absent_ones() -> None:
    assert R.missing_keywords("It measures similarity", ["similarity", "384"]) == ["384"]
    assert R.missing_keywords("It measures similarity", ["similarity"]) == []


# --------------------------------------------------------------------------------------
# Шкала судей
# --------------------------------------------------------------------------------------


class StubClient:
    """Подмена LLMClient: отдаёт заранее заданный текст и считает вызовы."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0

    def chat(self, messages, json_mode: bool = False) -> str:  # noqa: ARG002 — сигнатура как у LLMClient
        self.calls += 1
        return self.response


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"score": 1, "reason": "ok"}', 1.0),
        ('{"score": 0, "reason": "bad"}', 0.0),
        ('{"score": 0.75, "reason": "half"}', 0.75),
        ('{"score": 8, "reason": "шкала 0-10"}', 0.8),
        ('{"score": 80, "reason": "шкала 0-100"}', 0.8),
        ('{"score": -3, "reason": "минус"}', 0.0),
        ('chatter {"score": 1, "reason": "json внутри текста"} trailing', 1.0),
    ],
)
def test_judge_normalizes_scale(raw: str, expected: float) -> None:
    verdict = R.judge(StubClient(raw), "system", "user")
    assert verdict.parsed, verdict.error
    assert verdict.score == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw",
    ['не json вовсе', '{"reason": "без score"}', '{"score": "не число"}'],
)
def test_judge_returns_nan_instead_of_silent_half(raw: str) -> None:
    """Ключевая гарантия: сбой судьи — это NaN + error, а не «нейтральные» 0.5."""
    verdict = R.judge(StubClient(raw), "system", "user")
    assert not verdict.parsed
    assert math.isnan(verdict.score)
    assert verdict.error


def test_judge_swallows_client_exception() -> None:
    class Boom:
        def chat(self, messages, json_mode: bool = False) -> str:  # noqa: ARG002
            raise RuntimeError("ollama is down")

    verdict = R.judge(Boom(), "system", "user")
    assert not verdict.parsed
    assert "RuntimeError" in (verdict.error or "")


def test_normalize_score_rejects_garbage() -> None:
    assert R.normalize_score(None) is None
    assert R.normalize_score("abc") is None
    assert R.normalize_score(0.5) == 0.5


# --------------------------------------------------------------------------------------
# Контекст для судьи
# --------------------------------------------------------------------------------------


def test_build_context_skips_unknown_ids() -> None:
    ctx = R.build_context(["kb_02", "kb_99", "kb_03"])
    assert ctx == R.KB_BY_ID["kb_02"] + "\n" + R.KB_BY_ID["kb_03"]


# --------------------------------------------------------------------------------------
# Метрики: refusal-aware проверка генерации
# --------------------------------------------------------------------------------------


def make_stub_pipeline(answer: str, *, guarded: bool, retrieved_ids: list[str], top_sim: float = 0.7):
    def pipeline(question: str) -> dict:
        return {
            "question": question,
            "answer": answer,
            "retrieved_ids": retrieved_ids,
            "top_similarity": top_sim,
            "guarded": guarded,
        }

    return pipeline


def test_refusal_counts_as_correct_generation_for_out_of_scope_question() -> None:
    """Главный баг Дня 17: отказ «I don't know ... unknown» проходил keyword-проверку.

    С refusal-aware метрикой такой ответ честно попадает в ячейку B, а не «в A».
    """
    case = next(c for c in R.STRESSED_GOLD if c.expect_refusal)
    pipeline = make_stub_pipeline(
        R.IDK_MESSAGE_V1, guarded=True, retrieved_ids=["kb_05"], top_sim=0.06
    )

    result = R.evaluate(pipeline, [case])

    assert bool(result.df.loc[0, "refused"]) is True
    # keyword-метрика из задания на этом отказе даёт ложный успех:
    assert R.has_required_keywords(R.IDK_MESSAGE_V1, case.required_kw) is True
    # а наша метрика — честный B (ретрив промахнулся) и system_ok=True (отказ правильный):
    assert bool(result.df.loc[0, "gen_ok"]) is True
    assert bool(result.df.loc[0, "ret_ok"]) is False
    assert result.df.loc[0, "cell"] == R.CELL_B
    assert bool(result.df.loc[0, "system_ok"]) is True


def test_refusal_is_a_generation_failure_for_in_scope_question() -> None:
    """Тот же отказ на вопрос, ответ на который есть в базе, — это уже провал генерации."""
    case = R.GOLD_SET[0]  # "How does ChromaDB store data on disk?" -> kb_06
    pipeline = make_stub_pipeline(
        R.IDK_MESSAGE_V1, guarded=True, retrieved_ids=["kb_06"], top_sim=0.8
    )

    row = R.evaluate(pipeline, [case]).df.loc[0]

    assert bool(row["ret_ok"]) is True
    assert bool(row["gen_ok"]) is False
    assert row["cell"] == R.CELL_C
    assert bool(row["system_ok"]) is False


def test_paraphrase_without_required_word_is_cell_c() -> None:
    case = next(c for c in R.GOLD_SET if c.required_kw == ["similarity"])
    pipeline = make_stub_pipeline(
        "It measures how similar two vectors are.", guarded=False, retrieved_ids=["kb_04"]
    )

    row = R.evaluate(pipeline, [case]).df.loc[0]

    assert row["cell"] == R.CELL_C
    assert R.evaluate(pipeline, [case]).diagnostics[0]["missing_kw"] == ["similarity"]


def test_diagnostics_do_not_leak_into_metric_columns() -> None:
    case = R.GOLD_SET[0]
    pipeline = make_stub_pipeline(
        "PersistentClient stores data on disk", guarded=False, retrieved_ids=["kb_06"]
    )

    result = R.evaluate(pipeline, [case])

    assert "answer" not in result.df.columns
    assert "missing_kw" not in result.df.columns
    assert result.diagnostics[0]["answer"].startswith("PersistentClient")


def test_judge_failures_are_excluded_from_means_and_reported() -> None:
    broken = StubClient("ollama вернула мусор")

    result = R.evaluate(
        make_stub_pipeline("PersistentClient", guarded=False, retrieved_ids=["kb_06"]),
        [R.GOLD_SET[0]],
        judge_client=broken,
    )

    assert result.judge_errors, "сбой судьи обязан попасть в отчёт"
    assert math.isnan(result.df.loc[0, "faithfulness"])
    assert math.isnan(result.df.loc[0, "relevance"])
    # pandas.mean игнорирует NaN, поэтому «среднее по распарсенным» остаётся NaN, а не 0.5:
    assert math.isnan(result.df["faithfulness"].mean())


# --------------------------------------------------------------------------------------
# Кеш вызовов LLM
# --------------------------------------------------------------------------------------


def test_llm_cache_key_depends_on_model_and_prompt() -> None:
    options = {"temperature": 0.0}
    msgs = [{"role": "user", "content": "A"}]

    base = R.LLMCache.make_key("m1", options, False, msgs)

    assert base == R.LLMCache.make_key("m1", options, False, msgs)
    assert base != R.LLMCache.make_key("m2", options, False, msgs)
    assert base != R.LLMCache.make_key("m1", options, False, [{"role": "user", "content": "B"}])
    assert base != R.LLMCache.make_key("m1", options, True, msgs)


def test_llm_cache_persists(tmp_dir) -> None:
    path = tmp_dir / "cache.json"

    cache = R.LLMCache(path)
    cache.put("k", "value")
    cache.save()

    reloaded = R.LLMCache(path)
    assert reloaded.get("k") == "value"
    assert reloaded.hits == 1
    assert reloaded.misses == 0


def test_llm_cache_survives_corrupt_file(tmp_dir) -> None:
    path = tmp_dir / "cache.json"
    path.write_text("{not json", encoding="utf-8")

    cache = R.LLMCache(path)

    assert cache.get("k") is None
    assert cache.misses == 1


# --------------------------------------------------------------------------------------
# Gold set и зависимости упражнений
# --------------------------------------------------------------------------------------


def test_expected_doc_for_unknown_question_is_not_in_kb() -> None:
    unknown = [c.expected_doc for c in R.STRESSED_GOLD if c.expect_refusal]
    assert unknown and all(doc not in R.KB_BY_ID for doc in unknown)


def test_idk_message_v2_does_not_contain_refusal_keyword() -> None:
    for case in R.STRESSED_GOLD:
        assert not R.has_required_keywords(R.IDK_MESSAGE_V2, case.required_kw)


def test_expand_steps_pulls_dependencies_in_order() -> None:
    assert R.expand_steps({"4"}) == ["0", "1", "2", "3", "4"]
    assert R.expand_steps({"2"}) == ["0", "2"]
    assert R.expand_steps({"0"}) == ["0"]


def test_report_artifact_is_inside_project_dir() -> None:
    """Пути не должны зависеть от текущей директории запуска."""
    assert R.CHROMA_PATH.is_absolute()
    assert R.REPORT_PATH.is_absolute()
    assert R.CACHE_PATH.is_absolute()
    assert R.REPORT_PATH.parent.name == "reports"
