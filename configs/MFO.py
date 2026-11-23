# Ablation: RiNALMo backbone (Giga 650M, head truncation, BCE loss)
import os as _os, sys as _sys
_root = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_root, 'paths.py')) and _os.path.dirname(_root) != _root:
    _root = _os.path.dirname(_root)
_sys.path.insert(0, _root)
import paths  # noqa: E402  (all paths live in paths.py; override with $DINOSAUR_ROOT)
import os
from os.path import join, dirname, abspath

root_dir = str(paths.WORK)      # experiment outputs live under work/
os.makedirs(root_dir, exist_ok=True)

ASPECTS = ['MFO']
SPP_LEVELS = [1,2,4]
DATA_DIR = str(paths.DATA_TRAIN)

settings_dict = {
    'root_dir': root_dir,
    'DATA_DIR': DATA_DIR,
    'ia_file': str(paths.SRC / 'IA.txt'),
    'ia_dir': join(root_dir, 'database', 'ia_results'),
    'ia_script': str(paths.SRC / 'utils' / 'ia.py'),
    'obo_file': str(paths.THIRD_PARTY / 'go.obo'),
    'obo_pkl_file': str(paths.THIRD_PARTY / 'obo.pkl'),
    'train_terms_tsv': join(DATA_DIR, '219.tsv'),
    'train_seqs_fasta': join(DATA_DIR, '219.fasta'),
    'test_terms_tsv': str(paths.DATA_TEST / '233.tsv'),
    'test_seqs_fasta': str(paths.DATA_TEST / '233.fasta'),
    'blast_path': paths.BLAST_BIN or '',
    'makeblastdb_path': os.path.join(paths.BLAST_BIN, 'makeblastdb') if paths.BLAST_BIN else 'makeblastdb',
    'rna_plm_batch_size': 8,  # RiNALMo 650M inference needs more VRAM
    'TRAIN_DATA_CLEAN_DIR': join(root_dir, 'database', 'network_training_data'),
    'alignment_db': join(root_dir, 'database', 'alignment_database'),
    'alignment_labels': join(root_dir, 'database', 'alignment_labels'),
    'MODEL_CHECKPOINT_DIR': join(root_dir, 'models'),
    'LOGS_DIR': join(root_dir, 'logs'),
    'SUBMISSION_DIR': join(root_dir, 'submissions'),
    'RNAFM_OUTPUT_DIR': join(root_dir, 'database', 'rinalmo_embeddings'),
    'ALIGNMENT_DB_DIR': join(root_dir, 'database', 'alignment_database'),
    'GO_ANNOTATION_DIR': join(root_dir, 'database', 'alignment_labels'),
}

training_config = {
    'activation': 'gelu',
    'spp_levels': SPP_LEVELS,
    'layer_list': [1024, 512],
    'embed_dim': 3840,          # RiNALMo layers 31+32+33 concatenated (3 × 1280)
    'dropout': 0.3,
    'epochs': 150,
    'batch_size': 32,           # 3840-dim → SPP[1,2,4]=26880 → much smaller than Evo2 v2
    'pred_batch_size': 16,
    'learning_rate': 0.001,
    'num_models': 5,
    'patience': 15,
    'min_epochs': 15,
    'seed': 42,
    'log_interval': 1,
    'eval_interval': 1,
    'monitor': 'loss',
    'loss_type': 'bce',  # 'zlpr' or 'bce'
}
add_res_dict = {
    'BPO': True,
    'CCO': False,
    'MFO': False,
}
