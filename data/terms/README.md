# Per-aspect GO vocabularies

These files are the **exact output vocabularies of the final checkpoints**.
The line order is the column order of the model's last layer.  Do not sort,
deduplicate or regenerate BPO/CCO from `data/train/219.tsv`: the final
transfer-learning runs used different (cleaned) corpora, so their vocabularies
differ from the direct-training vocabulary.

| Aspect | Terms | Final checkpoint | Checkpoint output shape | Source of the list |
|---|---:|---|---|---|
| BPO | 3,197 | `work/models/BPO/model_0.pt` | `layers.8.weight` = (3197, 512) | `transfer_rinalmo/Data/mixed/BPO/BPO_terms.txt` |
| CCO | 164 | `work/models/CCO/model_0.pt` | `layers.8.weight` = (164, 512) | `transfer_ernierna_fm_chunk/Data/mixed/CCO/CCO_terms.txt` (identical to the head run) |
| MFO | 118 | `work/models/MFO/model_0.pt` | `layers.8.weight` = (118, 512) | `ablation_drop03_lr001/database/network_training_data/MFO/MFO_terms.txt` |

The paths in the table are inside models.zip. The benchmark verifies each vocabulary by SHA-256 and loads all five state dictionaries strictly.
