"""Query the data tables with SQL: pass one query, or run with no arguments for a prompt."""

import pathlib
import readline  # noqa: F401 -- gives the prompt line editing and history.
import sys

import duckdb

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


def connect() -> duckdb.DuckDBPyConnection:
    """One view per Parquet file, named after it: stocks, fundamentals, ..., panel."""
    con = duckdb.connect()
    paths = sorted((DATA / "parquet").glob("*.parquet"))
    paths += sorted((DATA / "processed").glob("*.parquet"))
    for path in paths:
        con.execute(f"CREATE VIEW {path.stem} AS SELECT * FROM read_parquet('{path}')")
    return con


def run(con: duckdb.DuckDBPyConnection, sql: str) -> None:
    try:
        rel = con.sql(sql)
        if rel is not None:
            rel.show(max_rows=60, max_width=250)
    except duckdb.Error as e:
        print(e)


def main() -> None:
    con = connect()
    if len(sys.argv) > 1:
        run(con, " ".join(sys.argv[1:]))
        return
    tables = [r[0] for r in con.sql("SHOW TABLES").fetchall()]
    print("Tables:", ", ".join(tables))
    print("End each query with ';'. Ctrl-D quits.")
    buf = ""
    while True:
        try:
            line = input("...> " if buf else "sql> ")
        except EOFError:
            print()
            break
        buf += line + "\n"
        if buf.strip().endswith(";"):
            run(con, buf)
            buf = ""


if __name__ == "__main__":
    main()
