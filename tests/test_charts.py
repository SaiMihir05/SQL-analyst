from app.charts import suggest_chart


def test_time_series_is_line():
    chart = suggest_chart(["month", "revenue"], [["2025-01", 10.0], ["2025-02", 12.5]])
    assert chart == {"type": "line", "x": "month", "y": "revenue"}


def test_categories_are_bar():
    chart = suggest_chart(["category", "n"], [["Books", 3], ["Beauty", 5]])
    assert chart == {"type": "bar", "x": "category", "y": "n"}


def test_ids_are_not_measures():
    chart = suggest_chart(["name", "customer_id", "spend"], [["A", 1, 9.0], ["B", 2, 7.0]])
    assert chart["y"] == "spend"


def test_no_chart_for_single_value_or_text_only():
    assert suggest_chart(["n"], [[600]]) is None
    assert suggest_chart(["name", "email"], [["a", "b"], ["c", "d"]]) is None
