import pytest

from app.guardrails import UnsafeSQLError, validate_sql


@pytest.mark.parametrize("sql", [
    "SELECT * FROM customers",
    "WITH t AS (SELECT city, COUNT(*) n FROM customers GROUP BY city) SELECT * FROM t",
    "SELECT name FROM products UNION SELECT name FROM customers",
    "SELECT c.name FROM customers c WHERE c.customer_id IN (SELECT customer_id FROM orders)",
])
def test_allows_read_only_queries(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "DROP TABLE customers",
    "DELETE FROM orders",
    "UPDATE products SET price = 0",
    "INSERT INTO customers (name) VALUES ('x')",
    "SELECT 1; DROP TABLE customers",
    "PRAGMA table_info(customers)",
    "SELECT * INTO backup FROM customers",
    "ALTER TABLE customers ADD COLUMN x INT",
    "CREATE TABLE x AS SELECT * FROM customers",
    "ATTACH DATABASE 'evil.db' AS evil",
    "DETACH DATABASE evil",
    "SELECT load_extension('evil.so')",
    "SELECT readfile('/etc/passwd')",
    "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
    "",
    "this is not sql at all (",
])
def test_blocks_unsafe_or_invalid(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_adds_limit_when_missing():
    assert "LIMIT 50" in validate_sql("SELECT * FROM customers", max_rows=50)


def test_adds_limit_to_union_when_missing():
    out = validate_sql("SELECT name FROM products UNION SELECT name FROM customers", max_rows=25)
    assert "LIMIT 25" in out


def test_keeps_existing_limit():
    out = validate_sql("SELECT * FROM customers LIMIT 5", max_rows=50)
    assert "LIMIT 5" in out and "LIMIT 50" not in out


def test_postgresql_dialect_translation():
    out = validate_sql("SELECT * FROM customers", dialect="postgresql", max_rows=10)
    assert "LIMIT 10" in out
