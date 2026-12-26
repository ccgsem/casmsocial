"""Check population tables against casmsocial's published input format."""

from __future__ import annotations

from pathlib import Path

import duckdb
import yaml

FORMAT_PATH = Path(__file__).parents[1] / "casmsocial" / "input_formats" / "synthetic_population_v1.yaml"


def load_input_format() -> dict:
    return yaml.safe_load(FORMAT_PATH.read_text(encoding="utf-8"))


def input_format_problems(table_dir: Path) -> list[str]:
    """Return how the Parquet tables in *table_dir* break the format; empty means they match."""
    problems = []
    tables = load_input_format()["tables"]
    connection = duckdb.connect()
    try:
        for name in tables:
            connection.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{table_dir / name}.parquet')")
        for name, table in tables.items():
            actual = {row[0]: row[1] for row in connection.execute(f"DESCRIBE {name}").fetchall()}
            for column, rule in table["columns"].items():
                label = f"{name}.{column}"
                if column not in actual:
                    if not rule.get("optional"):
                        problems.append(f"{label} is missing")
                    continue
                if actual[column] != rule["type"]:
                    problems.append(f"{label} is {actual[column]}, expected {rule['type']}")
                if not rule.get("nullable") and _count(connection, f"{name} WHERE {column} IS NULL"):
                    problems.append(f"{label} has nulls")
                if target := rule.get("references"):
                    target_table, target_column = target.split(".")
                    if _count(
                        connection,
                        f"{name} ANTI JOIN {target_table} other ON {label} = other.{target_column} "
                        f"WHERE {column} IS NOT NULL",
                    ):
                        problems.append(f"{label} has values that are not in {target}")
            key = ", ".join(table["key"])
            if set(table["key"]) <= set(actual) and _count(
                connection, f"(SELECT 1 FROM {name} GROUP BY {key} HAVING count(*) > 1)"
            ):
                problems.append(f"{name} repeats a key ({key})")
    finally:
        connection.close()
    return problems


def _count(connection: duckdb.DuckDBPyConnection, source: str) -> int:
    return connection.execute(f"SELECT count(*) FROM {source}").fetchall()[0][0]
