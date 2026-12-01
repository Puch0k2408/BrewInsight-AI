WITH product_stats AS (
    SELECT p.product_id, p.name AS product, p.style, b.name AS brewery,
           COUNT(*) AS reviews, AVG(r.overall) AS avg_rating,
           AVG(CASE WHEN r.label='negative' THEN 1.0 ELSE 0.0 END) AS negative_share
    FROM reviews r JOIN products p ON r.product_id=p.product_id
    JOIN breweries b ON p.brewery_id=b.brewery_id
    GROUP BY p.product_id,p.name,p.style,b.name
    HAVING COUNT(*) >= 5
)
SELECT *, DENSE_RANK() OVER (PARTITION BY style ORDER BY negative_share DESC) AS risk_rank
FROM product_stats ORDER BY negative_share DESC, product_id;
