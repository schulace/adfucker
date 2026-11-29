Router segmenter sweep (ml/train_router.py; routing per reports/moe_format.md, held-out real ads, logos of grouped brands whose region is among the top-8 at threshold 0.3; solo@K at the best threshold). Chance assumes balanced groups.

| N | groups | epoch | solo@4 (shipped) | solo@8 (shipped) | solo@4 <80 px (shipped) | route top-1 | top-2 | top-1 <80 px | top-2 <80 px | oracle top-1 / top-2 | chance top-1 / top-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | groups_2.json | 19/20 | 58.0 (60.3) | 66.6 (68.4) | 40.2 (45.5) | 72.0 | 100.0 | 72.3 | 100.0 | 71.7 / 100.0 | 50.0 / 100.0 |
| 4 | groups_4.json | 16/20 | 58.3 (60.2) | 67.3 (68.4) | 38.1 (45.5) | 54.0 | 78.5 | 47.7 | 58.5 | 52.8 / 76.2 | 25.0 / 50.0 |
| 8 | groups_8.json | 8/20 | 58.7 (60.3) | 66.3 (68.4) | 38.6 (45.5) | 29.5 | 45.4 | 22.4 | 25.4 | 29.0 / 45.4 | 12.5 / 25.0 |
| 16 | groups_16.json | 18/20 | 58.6 (60.3) | 65.9 (68.4) | 40.7 (45.5) | 22.3 | 33.7 | 19.7 | 28.8 | 24.3 / 35.4 | 6.2 / 12.5 |
| 32 | groups_32.json | 18/20 | 57.9 (60.3) | 66.5 (68.4) | 40.2 (45.5) | 18.5 | 25.8 | 19.4 | 23.9 | 19.9 / 28.3 | 3.1 / 6.2 |
