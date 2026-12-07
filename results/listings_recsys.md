Test reviewers: 11,268 (7,899 whose held-out stay is with a new host)

| Model | recall@10 | NDCG@10 | recall@10, new host | NDCG@10, new host | recall@10, same host | catalog coverage@10 | recall@10, 1 training listing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity baseline | 0.029 | 0.015 | 0.040 | 0.021 | 0.004 | 0.001 | 0.037 |
| Content-only (MiniLM embeddings) | 0.275 | 0.217 | 0.007 | 0.003 | 0.902 | 0.657 | 0.142 |
| Collaborative-only (item-kNN) | 0.240 | 0.186 | 0.006 | 0.003 | 0.789 | 0.222 | 0.128 |
| Hybrid: content + collaborative | 0.300 | 0.237 | 0.008 | 0.004 | 0.984 | 0.676 | 0.146 |
| Hybrid: content + collaborative + popularity | 0.302 | 0.236 | 0.014 | 0.007 | 0.976 | 0.502 | 0.152 |
| Hybrid tuned for new hosts (content + collaborative + popularity) | 0.039 | 0.019 | 0.040 | 0.021 | 0.038 | 0.008 | 0.050 |
| (alt) Collaborative ALS | 0.131 | 0.111 | 0.011 | 0.006 | 0.413 | 0.152 | 0.105 |
| Random (expected) | 0.001 | - | - | - | - | - | - |
