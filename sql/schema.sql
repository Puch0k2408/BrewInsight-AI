CREATE TABLE IF NOT EXISTS breweries (brewery_id TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS products (product_id TEXT PRIMARY KEY, brewery_id TEXT NOT NULL REFERENCES breweries(brewery_id), name TEXT NOT NULL, style TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reviews (review_id TEXT PRIMARY KEY, product_id TEXT NOT NULL REFERENCES products(product_id), date TEXT NOT NULL, text TEXT NOT NULL, overall REAL NOT NULL, taste REAL, aroma REAL, appearance REAL, palate REAL, label TEXT NOT NULL);
