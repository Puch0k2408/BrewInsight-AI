WITH monthly AS (
 SELECT SUBSTR(r.date,1,7) AS month, p.style, COUNT(*) AS reviews,
 AVG(CASE WHEN r.label='negative' THEN 1.0 ELSE 0.0 END) AS negative_share
 FROM reviews r JOIN products p ON r.product_id=p.product_id
 GROUP BY SUBSTR(r.date,1,7),p.style
), changes AS (
 SELECT *, LAG(negative_share) OVER (PARTITION BY style ORDER BY month) AS previous_observed_share
 FROM monthly
)
SELECT *, negative_share-previous_observed_share AS change_vs_previous_observed_month
FROM changes ORDER BY month,style;
