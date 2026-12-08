"""The strict number check on plain-language answers, and the readout fallback (no database needed)."""
from pmsai.llm import LlmReply
from pmsai.portfolio.executor import QueryResult
from pmsai.portfolio.sql_guard import GuardResult
from pmsai.portfolio.text2sql import Answer, phrase_answer, readout, unsupported_numbers


def result(columns, rows, truncated=False):
    return QueryResult("SELECT ...", columns, rows, truncated, 0.01, GuardResult("SELECT ..."))


class Says:
    def __init__(self, text=None):
        self.text = text

    def chat(self, system, user, **kwargs):
        if self.text is None:
            raise ConnectionError("offline")
        return LlmReply(self.text, 0.01, None, None)


def test_row_count_mistaken_for_the_value_is_caught():
    # The real failure: the result was 120 and the model said "1 tenant" (the row count).
    assert unsupported_numbers("There is currently 1 tenant who is overdue on rent.", [(120,)]) == ["1"]
    assert unsupported_numbers("120 tenants are overdue on rent.", [(120,)]) == []


def test_row_count_is_allowed_for_lists_and_question_numbers_are_allowed():
    rows = [(f"2026-{m:02d}-01", 1000 * m) for m in range(1, 13)]
    assert unsupported_numbers("12 months; January had 1,000 ETB and December 12,000 ETB.", rows) == []
    assert unsupported_numbers("In 2026 there were 0 cases.", [(0,)], "How many cases in 2026?") == []


def test_dates_money_and_shares():
    assert unsupported_numbers("Oldest due on 7 December 2025, 347,400 ETB.", [("2025-12-07", 347400.0)]) == []
    assert unsupported_numbers("Occupancy is 84.5%.", [(0.845,)]) == []
    assert unsupported_numbers("Total 347,500 ETB.", [(347400.0,)]) == ["347,500"]


def test_readout_shapes():
    assert readout(result(["tenant_count"], [(120,)])) == "tenant_count: 120."
    assert readout(result(["n"], [])) == "No rows matched."
    assert readout(result(["a"], [(1,), (2,)], truncated=True)) == "2 rows (first 2 shown); see the table."


def test_wrong_number_or_offline_model_falls_back_to_the_readout():
    for llm, source in [(Says("There is 1 tenant."), "readout"), (Says(None), "readout"),
                        (Says("120 tenants are overdue."), "llm")]:
        out = Answer("How many tenants are overdue?", result=result(["tenant_count"], [(120,)]))
        phrase_answer(llm, out.question, out)
        assert out.answer_source == source
        assert out.answer == ("120 tenants are overdue." if source == "llm" else "tenant_count: 120.")
