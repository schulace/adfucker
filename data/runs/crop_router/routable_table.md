Crop router on routable groups (ml/moe_partition_routable.py) vs the stand-in groups (teacher confusion). Evaluation as data/runs/crop_router/table.md: held-out real ads (val + test), regions = the shipped segmenter's top-8 at 0.3 cropped as at run time, clean = hand-masked crops; 2nd expert = share with top route < 0.6. oracle = the stand-in classifier's group-summed brand posterior (its ceiling on that partition). teacher errors within group = share of the stand-in classifier's between-brand errors (partition crops: real train split + rendered views) whose two brands share a group: the confusable brands an expert must separate.

| N | groups | router | regions top-1 | top-2 | top-1 <80 | top-2 <80 | clean top-1 | top-2 | top-1 <80 | top-2 <80 | 2nd expert logos / all regions | teacher errors within group | brands / expert (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | stand-in | oracle (stand-in classifier) | 84.7 | 100.0 | 76.1 | 100.0 | 89.5 | 100.0 | 76.9 | 100.0 | 14.0 / 25.8 | 83.6 | 66.5 (89) |
| 2 | stand-in | r12 kd | 75.6 | 100.0 | 70.4 | 100.0 | 76.4 | 100.0 | 65.4 | 100.0 | 12.4 / 17.3 | 83.6 | 66.5 (89) |
| 2 | stand-in | r16 kd | 76.7 | 100.0 | 78.9 | 100.0 | 80.1 | 100.0 | 69.2 | 100.0 | 9.0 / 16.2 | 83.6 | 66.5 (89) |
| 2 | routable | oracle (stand-in classifier) | 87.4 | 100.0 | 78.9 | 100.0 | 91.8 | 100.0 | 88.5 | 100.0 | 8.9 / 18.6 | 84.1 | 66.5 (87) |
| 2 | routable | r12 kd | 76.7 | 100.0 | 59.2 | 100.0 | 79.3 | 100.0 | 88.5 | 100.0 | 10.7 / 13.7 | 84.1 | 66.5 (87) |
| 2 | routable | r16 kd | 77.5 | 100.0 | 66.2 | 100.0 | 79.9 | 100.0 | 88.5 | 100.0 | 8.0 / 13.2 | 84.1 | 66.5 (87) |
| 4 | stand-in | oracle (stand-in classifier) | 76.3 | 87.2 | 60.6 | 67.6 | 83.2 | 92.5 | 84.6 | 92.3 | 30.7 / 79.0 | 66.0 | 33.2 (47) |
| 4 | stand-in | r12 kd | 60.3 | 81.3 | 39.4 | 56.3 | 67.0 | 83.7 | 61.5 | 65.4 | 49.1 / 68.0 | 66.0 | 33.2 (47) |
| 4 | stand-in | r16 kd | 62.5 | 80.2 | 45.1 | 54.9 | 70.2 | 86.3 | 69.2 | 73.1 | 43.8 / 65.2 | 66.0 | 33.2 (47) |
| 4 | routable | oracle (stand-in classifier) | 76.7 | 88.6 | 57.7 | 71.8 | 83.7 | 93.4 | 84.6 | 100.0 | 27.8 / 78.2 | 73.4 | 33.2 (48) |
| 4 | routable | r12 kd | 63.5 | 81.3 | 42.3 | 56.3 | 67.3 | 86.8 | 69.2 | 76.9 | 43.1 / 66.2 | 73.4 | 33.2 (48) |
| 4 | routable | r16 kd | 65.6 | 81.9 | 49.3 | 64.8 | 69.0 | 87.6 | 73.1 | 96.2 | 38.7 / 63.8 | 73.4 | 33.2 (48) |
| 8 | stand-in | oracle (stand-in classifier) | 71.2 | 79.4 | 52.1 | 60.6 | 75.4 | 83.9 | 80.8 | 92.3 | 35.8 / 86.4 | 58.1 | 16.6 (28) |
| 8 | stand-in | r12 kd | 47.0 | 63.2 | 35.2 | 47.9 | 51.3 | 66.5 | 61.5 | 69.2 | 60.8 / 84.0 | 58.1 | 16.6 (28) |
| 8 | stand-in | r16 kd | 49.7 | 64.2 | 35.2 | 45.1 | 58.1 | 70.0 | 65.4 | 80.8 | 56.9 / 81.4 | 58.1 | 16.6 (28) |
| 8 | routable | oracle (stand-in classifier) | 72.4 | 80.2 | 52.1 | 67.6 | 79.8 | 86.4 | 80.8 | 88.5 | 34.8 / 85.5 | 66.9 | 16.6 (27) |
| 8 | routable | r12 kd | 57.2 | 71.4 | 50.7 | 64.8 | 62.1 | 75.8 | 69.2 | 73.1 | 58.8 / 83.0 | 66.9 | 16.6 (27) |
| 8 | routable | r16 kd | 60.6 | 72.9 | 50.7 | 63.4 | 64.9 | 77.4 | 76.9 | 80.8 | 46.7 / 78.5 | 66.9 | 16.6 (27) |
| 16 | stand-in | oracle (stand-in classifier) | 67.8 | 74.8 | 50.7 | 60.6 | 73.7 | 80.2 | 80.8 | 92.3 | 37.3 / 88.3 | 54.7 | 8.3 (14) |
| 16 | stand-in | r12 kd | 45.1 | 58.3 | 25.4 | 49.3 | 51.1 | 64.8 | 57.7 | 69.2 | 62.2 / 87.0 | 54.7 | 8.3 (14) |
| 16 | stand-in | r16 kd | 50.9 | 59.3 | 36.6 | 49.3 | 55.7 | 69.2 | 69.2 | 80.8 | 56.7 / 86.3 | 54.7 | 8.3 (14) |
| 16 | routable | oracle (stand-in classifier) | 69.0 | 74.6 | 49.3 | 64.8 | 75.4 | 82.0 | 80.8 | 88.5 | 38.3 / 87.6 | 54.1 | 8.3 (17) |
| 16 | routable | r12 kd | 49.6 | 61.8 | 32.4 | 42.3 | 54.0 | 65.1 | 69.2 | 73.1 | 62.5 / 86.9 | 54.1 | 8.3 (17) |
| 16 | routable | r16 kd | 56.9 | 65.1 | 38.0 | 50.7 | 59.7 | 70.6 | 73.1 | 73.1 | 53.8 / 84.6 | 54.1 | 8.3 (17) |
| 32 | stand-in | oracle (stand-in classifier) | 65.4 | 73.1 | 49.3 | 63.4 | 72.7 | 79.2 | 80.8 | 92.3 | 39.7 / 89.3 | 51.8 | 4.2 (9) |
| 32 | stand-in | r12 kd | 42.6 | 53.5 | 31.0 | 40.8 | 48.4 | 59.8 | 61.5 | 73.1 | 68.0 / 90.3 | 51.8 | 4.2 (9) |
| 32 | stand-in | r16 kd | 46.7 | 56.0 | 36.6 | 52.1 | 54.6 | 64.5 | 76.9 | 84.6 | 60.3 / 88.4 | 51.8 | 4.2 (9) |
| 32 | routable | oracle (stand-in classifier) | 68.1 | 73.4 | 53.5 | 60.6 | 74.0 | 80.9 | 80.8 | 84.6 | 40.0 / 89.2 | 41.9 | 4.2 (10) |
| 32 | routable | r12 kd | 46.7 | 56.4 | 29.6 | 40.8 | 51.9 | 62.1 | 69.2 | 73.1 | 67.1 / 90.1 | 41.9 | 4.2 (10) |
| 32 | routable | r16 kd | 49.1 | 60.8 | 39.4 | 50.7 | 56.2 | 67.5 | 69.2 | 73.1 | 58.6 / 87.7 | 41.9 | 4.2 (10) |
