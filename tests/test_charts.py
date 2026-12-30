from app.charts import suggest_chart


def test_time_series_is_line():
    chart = suggest_chart(["month", "revenue"], [["2025-01", 10.0], ["2025-02", 12.5]])
    assert chart == {"type": "line", "x": "month", "y": "revenue"}


def test_categories_are_bar():
    chart = suggest_chart(["category", "n"], [["Books", 3], ["Beauty", 5]])
    assert chart == {"type": "bar", "x": "category", "y": "n"}


def test_percentage_column_is_pie():
    chart = suggest_chart(["payment_method", "share_pct"], [["UPI", 45.0], ["Card", 55.0]])
    assert chart == {"type": "pie", "x": "payment_method", "y": "share_pct"}


def test_sum_to_100_is_pie():
    chart = suggest_chart(["segment", "value"], [["A", 60.0], ["B", 40.0]])
    assert chart == {"type": "pie", "x": "segment", "y": "value"}


def test_numeric_pair_is_scatter():
    chart = suggest_chart(["price", "units_sold"], [[100, 12], [200, 7]])
    assert chart == {"type": "scatter", "x": "price", "y": "units_sold"}


def test_numeric_year_is_line():
    chart = suggest_chart(["year", "revenue"], [[2024, 100.0], [2025, 150.0]])
    assert chart == {"type": "line", "x": "year", "y": "revenue"}


def test_ids_are_not_measures():
    chart = suggest_chart(["name", "customer_id", "spend"], [["A", 1, 9.0], ["B", 2, 7.0]])
    assert chart["y"] == "spend"


def test_booleans_are_not_measures():
    assert suggest_chart(["city", "is_prime"], [["Mumbai", True], ["Pune", False]]) is None


def test_too_many_categories_returns_none():
    rows = [[f"cat_{i}", i] for i in range(35)]
    assert suggest_chart(["category", "total"], rows) is None


def test_no_chart_for_single_value_or_text_only():
    assert suggest_chart(["n"], [[600]]) is None
    assert suggest_chart(["name", "email"], [["a", "b"], ["c", "d"]]) is None
