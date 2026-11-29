# SEEDS: measured results

Identical outer folds for every method; hyperparameters selected on
inner validation only. Accuracy in percent, mean +- std.

| method | MUTAG | ENZYMES | MSRC_21C | PROTEINS_full | AIDS | IMDB-BINARY | IMDB-MULTI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority class | 66.5 | 16.7 | 13.9 | 59.6 | 80.0 | 50.0 | 33.3 |
| Graph-size vector | 87.3 | 29.6 | 22.8 | 72.9 | 99.8 | 71.1 | 47.6 |
| Degree histogram | 81.6 | 28.9 | 12.5 | 66.6 | 94.5 | 71.5 | 48.3 |
| Mean node feature | 75.2 | 64.8 | 85.3 | 76.5 | 96.4 | 71.5 | 48.3 |
| Vertex histogram | 72.0 | 19.8 | 82.6 | 71.0 | 80.9 | 50.0 | 33.3 |
| WL (h=1) | 88.0 | 41.8 | 81.0 | 73.3 | 94.7 | 73.6 | 50.1 |
| WL (h=3) | 87.6 | 54.6 | 82.9 | 75.1 | 97.8 | 72.1 | 51.2 |
| WL (h=5) | 84.3 | 53.7 | 82.8 | 75.9 | 98.3 | 72.0 | 51.9 |
| WL-OA (h=3) | 85.2 | 59.8 | 82.1 | 74.7 | 99.4 | 73.2 | 52.1 |
| Shortest path | 82.6 | 42.7 | 84.4 | 76.5 | 99.5 | 58.1 | 38.2 |
| Graphlet sampling | 80.9 | 24.2 | 14.8 | 71.5 | 98.8 | 65.6 | 39.9 |
| Neighbourhood hash | 85.5 | 42.1 | 78.8 | 75.5 | 99.2 | 63.0 | 46.5 |
| NSPD | 85.0 | 40.5 | 78.8 | 74.8 | 97.5 | 73.3 | 50.5 |
| WWL | 81.8 | 70.5 | 84.4 | 73.9 | 99.3 | 74.3 | 50.9 |
| GCN | 69.8 | 49.3 | 80.6 | 73.8 | 98.5 | 73.6 | 50.6 |
| GIN | 81.8 | 44.2 | 83.1 | 73.5 | 99.1 | 72.4 | 49.8 |
| GraphSAGE | 71.5 | 61.7 | 80.7 | 74.1 | 98.3 | 72.6 | 50.9 |
| GAT | 69.3 | 51.7 | 84.4 | 75.1 | 98.3 | 72.0 | 49.6 |
| Weighted aggregate (published setting) | 66.5 | 18.0 | 13.9 | 59.6 | 80.0 | 56.0 | 41.2 |
| Weighted aggregate (tuned grid) | 83.7 | 45.2 | 81.5 | 75.2 | 99.6 | 71.4 | 50.3 |
| SEEDS | 88.3 | 64.9 | 86.1 | 77.5 | 99.7 | 73.2 | 51.3 |

## Block ablation

| variant | MUTAG | ENZYMES | MSRC_21C | PROTEINS_full | AIDS | IMDB-BINARY | IMDB-MULTI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SEEDS (block subset selected) | 88.3 | 64.9 | 86.1 | 77.5 | 99.7 | 73.2 | 51.3 |
|   full library, no selection | 88.5 | 66.3 | 86.5 | 77.3 | 99.7 | 72.5 | 51.1 |
|   entropy profile only | 86.9 | 34.3 | 13.9 | 73.1 | 97.7 | 71.3 | 49.1 |
|   entropy strata only | 86.2 | 53.1 | 85.5 | 74.9 | 96.6 | 70.6 | 47.3 |
|   attribute composition only | 76.3 | 68.3 | 85.8 | 77.2 | 98.5 | 72.1 | 49.8 |
|   weighted aggregate only | 84.9 | 64.3 | 84.0 | 77.5 | 97.5 | 72.1 | 50.3 |
|   without entropy profile | 87.4 | 64.9 | 87.3 | 78.1 | 99.7 | 72.1 | 51.6 |
|   without strata | 87.1 | 65.1 | 84.9 | 78.1 | 99.7 | 73.5 | 50.9 |
|   without composition | 88.1 | 60.9 | 85.2 | 76.5 | 99.7 | 72.3 | 51.5 |
|   without weighted aggregate | 89.6 | 64.1 | 86.6 | 78.1 | 99.6 | 72.5 | 51.4 |
