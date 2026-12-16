"""Reshape M5 to a long table for one state + category using DuckDB."""
import duckdb

from src.config import CAT, DATA_DIR, DB_PATH, LONG_PATH, ROOT, STATE


def main() -> None:
    sql = (ROOT / "sql" / "long_sales.sql").read_text().format(
        state=STATE, cat=CAT,
        sales_csv=(DATA_DIR / "sales_train_evaluation.csv").as_posix(),
        cal_csv=(DATA_DIR / "calendar.csv").as_posix(),
        price_csv=(DATA_DIR / "sell_prices.csv").as_posix(),
    )
    con = duckdb.connect(str(DB_PATH))
    con.execute(sql)
    con.execute(f"COPY (SELECT * FROM sales_long ORDER BY id, d_num) TO '{LONG_PATH.as_posix()}' (FORMAT PARQUET)")
    n, s, a = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT id), SUM(sales) FROM sales_long").fetchone()
    print(f"{STATE} {CAT}: {s:,} series, {n:,} rows, {a:,} units sold")
    con.close()


if __name__ == "__main__":
    main()
