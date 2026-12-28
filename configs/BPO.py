# RiNALMo transfer learning: mRNA → ncRNA (reuses the ERNIE transfer skeleton, backbone swapped to RiNALMo)
import os as _os, sys as _sys
_root = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_root, 'paths.py')) and _os.path.dirname(_root) != _root:
    _root = _os.path.dirname(_root)
_sys.path.insert(0, _root)
import paths  # noqa: E402  (all paths live in paths.py; override with $DINOSAUR_ROOT)
import os
from os.path import join

root_dir = str(paths.WORK)      # experiment outputs live under work/
os.makedirs(root_dir, exist_ok=True)

ASPECTS = ['BPO']
SPP_LEVELS = [1, 2, 4]

# reuse the ERNIE transfer data directories (identical fold layout)
MRNA_DATA_DIR = str(paths.MRNA_CORPUS)
NCRNA_DATA_DIR = str(paths.NCRNA_CORPUS)

# fasta files for feature extraction (reuses the ERNIE transfer Data)
TE = str(paths.WORK / r'transfer_ernierna')
MRNA_FASTA = join(TE, 'Data', 'train', 'mrna.fasta')       # 43713
NCRNA_FASTA = join(TE, 'Data', 'train', 'ncrna.fasta')     # 2154
TEST_FASTA = join(TE, 'Data', 'test', 'test.fasta')        # 422

settings_dict = {
    'root_dir': root_dir,
    'DATA_DIR': str(paths.DATA_TRAIN),
    'ia_file': join(root_dir, 'training_inputs', 'weights', 'mrna_IA.txt'),
    'obo_file': str(paths.THIRD_PARTY / 'go.obo'),
    'obo_pkl_file': str(paths.THIRD_PARTY / 'obo.pkl'),
    'mrna_seqs_fasta': MRNA_FASTA,
    'mrna_terms_tsv': join(TE, 'Data', 'train', 'mrna.tsv'),
    'ncrna_seqs_fasta': NCRNA_FASTA,
    'ncrna_terms_tsv': join(TE, 'Data', 'train', 'ncrna.tsv'),
    'test_seqs_fasta': TEST_FASTA,
    'test_terms_tsv': join(TE, 'Data', 'test', 'test.tsv'),
    # RiNALMo offline SPP features
    'RNAFM_OUTPUT_DIR': join(root_dir, 'database', 'rinalmo_spp'),
    'MODEL_CHECKPOINT_DIR': join(root_dir, 'models'),
    'TRAIN_DATA_CLEAN_DIR': str(paths.WORK / 'database' / 'network_training_data'),
    'mrna_data_dir': MRNA_DATA_DIR,
    'ncrna_data_dir': NCRNA_DATA_DIR,
    'ALIGNMENT_DB_DIR': str(paths.ALIGNMENT_DB),
    'GO_ANNOTATION_DIR': str(paths.ALIGNMENT_LABELS),
    'blast_path': paths.BLAST_BIN or '',
    'train_terms_tsv': str(paths.DATA_TRAIN / '219.tsv'),
    'train_seqs_fasta': str(paths.DATA_TRAIN / '219.fasta'),
    'alignment_db': str(paths.ALIGNMENT_DB),
    'alignment_labels': str(paths.ALIGNMENT_LABELS),
    'makeblastdb_path': os.path.join(paths.BLAST_BIN, 'makeblastdb') if paths.BLAST_BIN else 'makeblastdb',
    'ia_script': str(paths.SRC / 'utils' / 'ia.py'),
}

training_config = {
    'activation': 'gelu',
    'spp_levels': SPP_LEVELS,
    'layer_list': [1024, 512],
    'embed_dim': 3840,   # RiNALMo layers 31+32+33 concatenated (3×1280); 7×3840=26880 after offline SPP
    'dropout': 0.5,
    'epochs': 150,
    'batch_size': 512,
    'pred_batch_size': 32,
    'learning_rate': 0.0005,
    'num_models': 5,
    'patience': 15,
    'min_epochs': 15,
    'seed': 42,
    'log_interval': 1,
    'eval_interval': 1,
    'monitor': 'both',
}

mixed_config = {
    'use_balanced_sampler': False,
    'loss_strategy': 'zlpr',
    'ncrna_loss_weight': {'BPO': 2.0, 'CCO': 4.0, 'MFO': 5.0},
    'mrna_loss_weight': 1.0,
    'mixed_data_dir': join(root_dir, 'Data', 'mixed'),
    'pretrain_output_dir': join(root_dir, 'models', 'pretrain_mixed'),
    'finetune_output_dir': join(root_dir, 'models', 'finetune_mixed'),
    'mixed_direct_output_dir': join(root_dir, 'models', 'mixed_direct'),
    'mrna_pretrain_output_dir': join(root_dir, 'models', 'pretrain_mrna'),
}

# fine-tuning config: select {mrna, mixed} via the --finetune-from argument; both path sets are stored here
finetune_config = {
    'finetune_data_dir': NCRNA_DATA_DIR,
    'learning_rate': 1e-4,
    'epochs': 50,
    'src': {
        'mrna': {
            'pretrained_model_dir': mixed_config['mrna_pretrain_output_dir'],
            'model_output_dir': join(root_dir, 'models', 'finetune_ncrna'),
        },
        'mixed': {
            'pretrained_model_dir': mixed_config['pretrain_output_dir'],
            'model_output_dir': mixed_config['finetune_output_dir'],
        },
    },
}
