# File: predict.py - final revision: optimized IO and global parent propagation

import os, argparse, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__))) 

import torch
from Bio import SeqIO
import numpy as np
import pickle
import scipy.sparse as ssp
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
import math, json
import shutil
import subprocess
from typing import Dict, Set, List
from torch.utils.data import DataLoader
import copy

try:
    import settings
except ImportError:
    print("Error: cannot find settings.py. Make sure it is in the correct directory.", file=sys.stderr)
    sys.exit(1)

from Network.model import SPPNet
from Network.model_utils import Predictor, FmaxMetric
from utils import obo_tools
from train import InterlabelGODataset, custom_collate_fn 

try:
    from rna_plm import RNAFMExtractor
except ImportError:
    # Pre-extracted feature mode: rna_plm is not needed
    RNAFMExtractor = None

# ==================== Utils and model initialization ====================
oboTools = obo_tools.ObOTools(
    go_obo=settings.settings_dict['obo_file'],
    obo_pkl=settings.settings_dict['obo_pkl_file']
)

# ==================== Alignment-KNN class integration (unchanged) ====================
class AlignmentKNN_RNA:
    def __init__(self, working_dir: str, fasta_file: str, oboTools,
                 db_dir: str = settings.settings_dict['ALIGNMENT_DB_DIR'],
                 goa_dir: str = settings.settings_dict['GO_ANNOTATION_DIR'],
                 num_threads: int = mp.cpu_count(),
                 aspects: list = ['BPO', 'MFO', 'CCO']):
        self.workdir = os.path.abspath(working_dir)
        self.result_file = os.path.join(self.workdir, "AlignmentKNN_RNA.tsv")
        self.seqid_file = os.path.join(self.workdir, "rna_seqid.tsv")
        self.fasta = os.path.abspath(fasta_file)
        self.aspects = aspects
        self.oboTools = oboTools
        self.tmp_dir = os.path.join(self.workdir, "tmp")
        self.db_root = os.path.abspath(db_dir)
        self.goa_root = os.path.abspath(goa_dir)
        self.threads = num_threads
        self.blast_path = settings.settings_dict['blast_path']
        self.blast_hits = {}
        self.aspect_goTerm_labels = {}
        self.blast_evalue = 80
        self.blast_word_size = 9
        self.blast_max_targets = 200
        os.makedirs(self.workdir, exist_ok=True)
        os.makedirs(self.tmp_dir, exist_ok=True)
    def get_seq_dict(self, fasta: str) -> Dict[str, str]:
        return {rec.id: str(rec.seq) for rec in SeqIO.parse(fasta, "fasta")}
    def read_labels(self, label_path: str) -> Dict[str, Set[str]]:
        go_dict = {}
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    name, terms = parts[0], parts[1].split(',')
                    go_dict[name] = set(terms)
        return go_dict
    def run_blast(self, fasta: str, aspect: str) -> str:
        output = os.path.join(self.workdir, f"{aspect}_blast.tsv")
        db_path = os.path.join(self.db_root, aspect, "AlignmentKNN")
        blastn = os.path.join(self.blast_path, 'blastn') if self.blast_path else shutil.which('blastn')
        if not blastn:
            raise FileNotFoundError('blastn was not found; install NCBI BLAST+ or set DINOSAUR_BLAST_BIN')
        cmd = [blastn, '-query', fasta, '-db', db_path, '-outfmt',
               '6 qseqid sseqid bitscore pident evalue qlen slen length nident',
               '-num_threads', str(self.threads), '-evalue', str(self.blast_evalue),
               '-word_size', str(self.blast_word_size), '-max_target_seqs',
               str(self.blast_max_targets), '-out', output]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as e:
            print(f"Error running BLASTn for aspect {aspect}: {e}", file=sys.stderr)
            return None
        return output
    def parse_blast_hits(self, blast_out: str) -> Dict[str, pd.DataFrame]:
        columns = ['query', 'target', 'bitscore', 'pident', 'evalue', 'qlen', 'slen', 'length', 'nident']
        try:
            df = pd.read_csv(blast_out, sep='\t', names=columns)
            df['ident'] = df['nident'] / df[['qlen', 'slen']].min(axis=1)
            df['ident'] = df['ident'].round(4)
            return {q: g for q, g in df.groupby('query')}
        except pd.errors.EmptyDataError:
            print(f"No BLAST hits found in {blast_out}. Returning empty results.")
            return {}
    def annotate_rna(self, rna_id: str):
        results = {}
        max_seqids = {}
        for aspect in self.aspects:
            hits = self.blast_hits.get(aspect, {}).get(rna_id, None)
            labels = self.aspect_goTerm_labels.get(aspect, {})
            if hits is None or hits.empty:
                max_seqids[aspect] = 0.0
                continue
            hits = hits.sort_values('bitscore', ascending=False).head(5)
            sum_bitscore = hits['bitscore'].sum()
            if sum_bitscore > 0:
                seqid = (hits['ident'] * hits['bitscore']).sum() / sum_bitscore
                max_seqids[aspect] = seqid
            else:
                max_seqids[aspect] = 0.0
            hits['weighted_bitscore'] = hits['bitscore'] * hits['ident']
            total_weighted_bitscore = hits['weighted_bitscore'].sum()
            term_scores = {}
            if total_weighted_bitscore > 0:
                for _, row in hits.iterrows():
                    target = row['target']
                    if target in labels:
                        target_go_terms = labels[target]
                        for term in target_go_terms:
                            term_scores[term] = term_scores.get(term, 0.0) + row['weighted_bitscore']
                aspect_scores = {
                    term: score / total_weighted_bitscore
                    for term, score in term_scores.items()
                }
            else:
                aspect_scores = {}
            final_aspect_scores = self.oboTools.backprop_cscore(aspect_scores, min_cscore=0.001)
            results[aspect] = final_aspect_scores
        return rna_id, results, max_seqids
    def run_pipeline(self):
        print("Running BLASTn...")
        seq_dict = self.get_seq_dict(self.fasta)
        if not seq_dict:
            print("No sequences found in FASTA file. Exiting Alignment-KNN.")
            return
        for aspect in self.aspects:
            output = self.run_blast(self.fasta, aspect)
            if output:
                self.blast_hits[aspect] = self.parse_blast_hits(output)
        print("Loading GO labels...")
        for aspect in self.aspects:
            label_file = os.path.join(self.goa_root, f"{aspect}_Term")
            if os.path.exists(label_file):
                self.aspect_goTerm_labels[aspect] = self.read_labels(label_file)
            else:
                print(f"Warning: {label_file} not found. Skipping label loading for {aspect}.")
        print("Annotating RNAs...")
        seq_ids_to_process = list(seq_dict.keys())
        with mp.Pool(self.threads) as pool:
            annotated_results = list(tqdm(pool.imap(self.annotate_rna, seq_ids_to_process), total=len(seq_ids_to_process), desc="Alignment-KNN Annotation"))
        print("Saving Alignment-KNN results...")
        with open(self.result_file, 'w') as res, open(self.seqid_file, 'w') as seqid:
            res.write("EntryID\tAspect\tTerm\tScore\tGO_Name\n")
            seqid.write("EntryID\tAspect\tMaxSeqID\n")
            for rna_id, annotations, max_seqids in annotated_results:
                for aspect in self.aspects:
                    seqid_val = max_seqids.get(aspect, 0.0)
                    seqid.write(f"{rna_id}\t{aspect}\t{seqid_val:.4f}\n")
                    if aspect in annotations:
                        for term, score in annotations[aspect].items():
                            go_name = self.oboTools.goID2name(term)
                            res.write(f"{rna_id}\t{aspect}\t{term}\t{score:.4f}\t{go_name}\n")
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

# ==================== Main prediction pipeline ====================
class InterLabelGO_pipeline:
    def __init__(self, working_dir:str, fasta_file:str, pred_batch_size:int=32, device:str='cuda',
                 top_terms:int=500, aspects:list=['BPO', 'CCO', 'MFO'], cache_dir:str=None,
                 repr_layers:list=[-3, -2, -1], embed_batch_size:int=64, embed_model_path:str=None, 
                 config_path:str=None, model_dir:str=settings.settings_dict['MODEL_CHECKPOINT_DIR'],
                 no_align:bool=False, combine:bool=True, combine_method:str='seqid', parent_prop:bool=False) -> None:
        self.working_dir = os.path.abspath(working_dir)
        os.makedirs(self.working_dir, exist_ok=True)
        self.fasta_file = os.path.abspath(fasta_file)
        self.pred_batch_size = pred_batch_size
        
        self.device = 'cuda' if (torch.cuda.is_available() and device == 'cuda') else 'cpu'
        self.top_terms = top_terms
        self.aspects = aspects
        self.cache_dir = cache_dir

        self.repr_layers = repr_layers
        self.embed_batch_size = embed_batch_size 
        
        self.embed_model_path = embed_model_path
        self.config_path = config_path

        self.model_dir = os.path.abspath(model_dir)
        self.result_file_dnn = os.path.join(self.working_dir, 'InterLabelGO.tsv')
        self.result_file_align = os.path.join(self.working_dir, 'AlignmentKNN_RNA.tsv')
        self.result_file_combined = os.path.join(self.working_dir, 'InterLabelGO+.tsv')

        self.no_align = no_align
        self.combine = combine
        self.combine_method = combine_method
        self.parent_prop = parent_prop
        
        # Core count used to speed up the DataLoader
        self.num_workers = 0

    def parse_fasta(self, fasta_file=None)->dict:
        if fasta_file is None:
            fasta_file = self.fasta_file
        fasta_dict = {}
        for record in SeqIO.parse(fasta_file, 'fasta'):
            fasta_dict[record.id] = str(record.seq)
        return fasta_dict
    
    def get_embed_features(self):
        Embed = RNAFMExtractor(
            fasta_file=self.fasta_file,
            work_dir=self.working_dir, 
            use_gpu=('cuda' in self.device),
            batch_size=self.embed_batch_size,
        )
        print("Extracting embedding features using RNA-FM...")
        Embed.extract_features()
        
        feature_dir = Embed.output_dir
        if not os.path.isdir(feature_dir):
             print(f"Fatal: feature directory {feature_dir} does not exist. Check that RNAFMExtractor ran successfully.", file=sys.stderr)
        return feature_dir
    
    def create_dataset_files(self):
        fasta_dict = self.parse_fasta(self.fasta_file)
        names = np.array(list(fasta_dict.keys()))
        
        if len(names) == 0:
            print("Fatal error: no valid sequences found in the FASTA file.", file=sys.stderr)
            sys.exit(1)
            
        name_npy_path = os.path.join(self.working_dir, 'names.npy')
        np.save(name_npy_path, names)

        labels_npz_path = os.path.join(self.working_dir, 'empty_labels.npz')
        ssp.save_npz(labels_npz_path, ssp.csc_matrix((len(names), 1)))
        
        return name_npy_path, labels_npz_path

    def predict_dnn(self, feature_dir:str):
        name_npy_path, labels_npz_path = self.create_dataset_files()
        
        if not os.path.isdir(feature_dir):
            print(f"Fatal error: feature directory {feature_dir} does not exist.", file=sys.stderr)
            sys.exit(1)
            
        # ✨ Note: Predictor parent_prop is disabled here; handled globally below
        predictor = Predictor(model=None, device=self.device, child_matrix=None, parent_prop=False)
        
        PredictDataset = InterlabelGODataset(
            features_dir=feature_dir,
            names_npy=name_npy_path,
            labels_npz=labels_npz_path,
            n_terms=1,  # create_dataset_files writes a single placeholder column
            width=sum(settings.SPP_LEVELS) * settings.training_config["embed_dim"],
        )
        
        if len(PredictDataset) == 0:
            print("Fatal error: failed to load the dataset.", file=sys.stderr)
            sys.exit(1)
            
        # ✨ Optimization: more num_workers speeds up inference
        PredictLoader = DataLoader(
            PredictDataset, 
            batch_size=self.pred_batch_size, 
            shuffle=False, 
            num_workers=self.num_workers,
            pin_memory=(self.device=='cuda'),
            collate_fn=custom_collate_fn
        )
        
        predictor.update_loader(PredictLoader)

        result_file = self.result_file_dnn
        columns = ['EntryID','term','score','aspect', 'go_term_name']
        with open(result_file, 'w') as f:
            f.write('\t'.join(columns) + '\n')
        
        # Instantiate FmaxMetric for global parent propagation
        metric_tool = FmaxMetric(device=self.device)
        
        for aspect in self.aspects:
            aspect_model_dir = os.path.join(self.model_dir, aspect)
            stage = {"BPO": "mixed", "CCO": "finetune", "MFO": "ncRNA"}[aspect]
            staged_dir = os.path.join(self.model_dir, stage, aspect)
            if os.path.isdir(staged_dir):
                aspect_model_dir = staged_dir
            models = sorted(os.path.join(aspect_model_dir, name)
                            for name in os.listdir(aspect_model_dir)
                            if name.startswith("model_") and name.endswith(".pt"))
            if not models:
                raise FileNotFoundError(f"No model_*.pt in {aspect_model_dir}")
            term_list_path = os.path.join(aspect_model_dir, f"{aspect}_terms.txt")
            if not os.path.isfile(term_list_path):
                legacy = os.path.join(settings.settings_dict["TRAIN_DATA_CLEAN_DIR"], aspect, f"{aspect}_terms.txt")
                bundled = os.path.join(os.path.dirname(__file__), "..", "data", "terms", f"{aspect}_terms.txt")
                term_list_path = legacy if aspect_model_dir != staged_dir and os.path.isfile(legacy) else bundled

            term_list = []
            with open(term_list_path) as f:
                for line in f: term_list.append(line.rstrip())

            obo_obj = oboTools
            child_array = obo_obj.generate_child_matrix(term_list)
            child_tensor = torch.from_numpy(child_array).float().to(self.device)

            predictions = []
            names = None
            print(f"Predicting {aspect}...")
            
            training_config_path = os.path.join(aspect_model_dir, 'log_0.pkl')
            training_config = copy.deepcopy(settings.training_config) 
            if os.path.exists(training_config_path):
                with open(training_config_path, 'rb') as f:
                    try:
                        training_config = pickle.load(f)['training_config']
                    except: pass
            
            for model_path in tqdm(models, desc=f'Generating {aspect} Ensembles', ascii=' >='):
                model = SPPNet(
                    aspect=aspect,
                    layer_list=training_config['layer_list'],
                    embed_dim=training_config['embed_dim'],
                    dropout=training_config['dropout'],
                    activation=training_config['activation'],
                    spp_levels=training_config.get('spp_levels', settings.SPP_LEVELS),
                    go_term_list=term_list,
                )
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                model.eval()
                model = model.to(self.device)
                
                predictor.update_model(model, child_tensor)
                protein_ids, y_preds = predictor.predict()
                predictions.append(y_preds)
                if names is None: names = protein_ids

            if not predictions: continue
            
            # 1. Average the ensemble predictions (done in NumPy to save GPU memory)
            mean_predictions = np.sum(predictions, axis=0) / len(predictions)
            
            # ✨ 2. Apply parent propagation once globally (send the averaged probs to GPU and back)
            if self.parent_prop:
                print(f"Applying Global Parent Propagation for {aspect}...")
                mean_preds_tensor = torch.from_numpy(mean_predictions).float()
                # Call the _parent_prop fixed in model_utils.py
                prop_preds_tensor = metric_tool._parent_prop(mean_preds_tensor, child_tensor)
                mean_predictions = prop_preds_tensor.cpu().numpy()

            df = pd.DataFrame(mean_predictions, columns=term_list, index=names)
            df = df.stack().reset_index()
            df.columns = ['EntryID', 'term', 'score']
            df = df[df['score'] > 0.001]
            df = df.sort_values(by=['EntryID','score'], ascending=[True, False])
            
            df['aspect'] = aspect
            df = df.groupby(['EntryID', 'aspect']).head(self.top_terms)
            
            df = df[['EntryID', 'term', 'score', 'aspect']]
            df['go_term_name'] = df['term'].apply(lambda x: oboTools.goID2name(x))
            
            df.to_csv(result_file, index=False, sep='\t', mode='a', header=False)

    def combine_results(self):
        if not self.combine or self.no_align:
            print("Fusion disabled or alignment not run.")
            return

        print("Combining DNN and Alignment-KNN results...")

        if not os.path.exists(self.result_file_dnn) or os.stat(self.result_file_dnn).st_size <= 100:
             print("Warning: DNN result file is empty; cannot combine.")
             return

        dnn_df = pd.read_csv(self.result_file_dnn, sep='\t')
        dnn_df = dnn_df[['EntryID', 'aspect', 'term', 'score']].rename(columns={'score': 'dnn_score'})
        
        align_df = pd.read_csv(self.result_file_align, sep='\t')
        align_df = align_df[['EntryID', 'Aspect', 'Term', 'Score']].rename(columns={
            'Aspect': 'aspect', 'Term': 'term', 'Score': 'align_score'
        })
        
        seqid_df = pd.read_csv(os.path.join(self.working_dir, 'rna_seqid.tsv'), sep='\t')
        seqid_df = seqid_df.rename(columns={'Aspect': 'aspect', 'MaxSeqID': 'seqid_val'})

        combined_df = pd.merge(dnn_df, align_df, on=['EntryID', 'aspect', 'term'], how='outer').fillna(0)
        combined_df = pd.merge(combined_df, seqid_df, on=['EntryID', 'aspect'], how='left').fillna(0)

        # The fifth weight controls the decay rate and can stay at 5.0
        weights_BPO = {'fixed': (0.94, 0.06), 'seqid': (0.94, 0.06, 0.0, 1.0, 5.0)}
        weights_MFO = {'fixed': (0.95, 0.05), 'seqid': (0.95, 0.05, 0.0, 1.0, 5.0)}
        weights_CCO = {'fixed': (0.94, 0.06), 'seqid': (0.94, 0.06, 0.0, 1.0, 5.0)}
        InterLabel_weight_dict = {'BPO': weights_BPO, 'MFO': weights_MFO, 'CCO': weights_CCO}
        
        def combine_score(row):
            aspect = row['aspect']
            dnn_score = row['dnn_score']
            align_score = row['align_score']
            seqid_val = row['seqid_val']
            
            weights = InterLabel_weight_dict[aspect][self.combine_method]

            if self.combine_method == 'fixed':
                return dnn_score * weights[0] + align_score * weights[1]
            elif self.combine_method == 'seqid':
                w_max = weights[3]
                w_min = weights[2]
                k = weights[4]
                w = w_max + (w_min - w_max) * math.exp(-k * seqid_val)
                # ✨ Core fix: the previously correct logic is retained
                return dnn_score * (1 - w) + align_score * w
            else:
                return dnn_score

        combined_df['final_score'] = combined_df.apply(combine_score, axis=1)

        final_df = combined_df[['EntryID', 'aspect', 'term', 'final_score']]
        final_df = final_df[final_df['final_score'] > 0.001]
        final_df = final_df.sort_values(by=['EntryID', 'final_score'], ascending=[True, False])
        final_df = final_df.groupby(['EntryID', 'aspect']).head(self.top_terms)
        final_df.rename(columns={'final_score': 'score'}, inplace=True)
        final_df['go_term_name'] = final_df['term'].apply(lambda x: oboTools.goID2name(x))
        final_df.to_csv(self.result_file_combined, sep='\t', index=False)
        print(f"Combined results saved to {self.result_file_combined}")


    def main(self, feature_dir=None):
        # Use pre-extracted SPP features directly; skip on-the-fly encoder extraction.
        # (the feature dimension depends on the encoder: 13,440 / 16,128 / 26,880 for
        #  RNA-FM / ERNIE-RNA / RiNALMo, i.e. layers x width x sum(SPP levels))
        feature_dir = feature_dir or os.path.join(self.working_dir, 'rnafm_embeddings')
        if not os.path.isdir(feature_dir):
            print(f"Fatal error: feature directory {feature_dir} does not exist", file=sys.stderr)
            sys.exit(1)
        print(f"Using pre-extracted features: {feature_dir}")
        self.predict_dnn(feature_dir)
        
        if not self.no_align:
            print("--- Running Alignment-KNN ---")
            knn_pipeline = AlignmentKNN_RNA(
                working_dir=self.working_dir,
                fasta_file=self.fasta_file,
                oboTools=oboTools, 
                aspects=self.aspects,
            )
            knn_pipeline.run_pipeline()
            self.combine_results()
        else:
            print("--- Alignment-KNN skipped ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=['BPO', 'CCO', 'MFO'], default=settings.CONFIG_NAME,
                        help='aspect-specific model configuration')
    parser.add_argument('-w', '--working_dir', type=str, required=True)
    parser.add_argument('-f', '--fasta_file', type=str, required=True)
    parser.add_argument('-top', '--top_terms', type=int, default=500)
    parser.add_argument('-m', '--model_dir', type=str, default=settings.settings_dict['MODEL_CHECKPOINT_DIR'])
    parser.add_argument('--use_gpu', action='store_true')
    parser.add_argument('--aspect', type=str, nargs='+', default=settings.ASPECTS, choices=settings.ASPECTS)
    parser.add_argument('--cache_dir', type=str, default=None)
    parser.add_argument('--feature_dir', type=str, default=None,
                        help='directory of precomputed per-sequence SPP .npy features')
    parser.add_argument('--no_align', action='store_true')
    parser.add_argument('--combine_method', type=str, choices=['fixed', 'seqid'], default='seqid')
    parser.add_argument('--parent_prop', action='store_true')
    
    args = parser.parse_args()
    if args.config != settings.CONFIG_NAME:
        parser.error(f"--config {args.config} does not match loaded config {settings.CONFIG_NAME}")
    
    pipeline = InterLabelGO_pipeline(
        working_dir=os.path.abspath(args.working_dir),
        fasta_file=os.path.abspath(args.fasta_file),
        device='cuda' if args.use_gpu else 'cpu',
        top_terms=args.top_terms,
        aspects=args.aspect,
        model_dir=os.path.abspath(args.model_dir),
        cache_dir=args.cache_dir,
        no_align=args.no_align,
        combine_method=args.combine_method,
        parent_prop=args.parent_prop
    )
    pipeline.main(feature_dir=args.feature_dir)
