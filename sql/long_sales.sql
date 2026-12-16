-- Wide M5 sales (one column per day) -> long table for one state + category,
-- joined to the calendar and the weekly sell price.
-- Parameters substituted by Python: {state}, {cat}, {sales_csv}, {cal_csv}, {price_csv}

CREATE OR REPLACE TABLE calendar AS
SELECT *, CAST(SUBSTR(d, 3) AS INTEGER) AS d_num
FROM read_csv_auto('{cal_csv}', header = true);

CREATE OR REPLACE TABLE prices AS
SELECT * FROM read_csv_auto('{price_csv}', header = true)
WHERE store_id LIKE '{state}_%';

CREATE OR REPLACE TABLE sales_wide AS
SELECT * FROM read_csv_auto('{sales_csv}', header = true)
WHERE state_id = '{state}' AND cat_id = '{cat}';

CREATE OR REPLACE TABLE sales_long AS
WITH u AS (
    UNPIVOT sales_wide ON COLUMNS('^d_[0-9]+$') INTO NAME d VALUE sales
)
SELECT
    u.id, u.item_id, u.dept_id, u.store_id,
    c.d_num, CAST(c.date AS DATE) AS date, c.wm_yr_wk, c.wday, c.month, c.year,
    c.event_name_1, c.event_type_1, c.event_name_2,
    c.snap_{state} AS snap,
    p.sell_price,
    CAST(u.sales AS INTEGER) AS sales
FROM u
JOIN calendar c USING (d)
LEFT JOIN prices p
       ON p.store_id = u.store_id AND p.item_id = u.item_id AND p.wm_yr_wk = c.wm_yr_wk;
