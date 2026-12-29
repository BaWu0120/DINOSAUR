import argparse
import os
import sys
import subprocess
import pandas as pd
import numpy as np
import scipy.sparse as ssp
import pickle
import shutil
from typing import List, Tuple
import re

# ==================== directory and module imports ====================
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# import custom modules
try:
    from utils.obo_tools import ObOTools
except ImportError:
    print("Error: Could not find utils/obo_tools.py file. Please check your project structure.", file=sys.stderr)
    sys.exit(1)

try:
    # import our modified rna_plm.py (now used for RNA-FM)
    from rna_plm import run_feature_extraction
except ImportError as e:
    run_feature_extraction = None
    print(f"Warning: rna_plm module not found. RNA-FM feature extraction will be skipped. Original error: {e}", file=sys.stderr)

try:
    import settings
except ImportError:
    print("Error: Could not find settings.py file. Please ensure it's in the same directory as this script.", file=sys.stderr)
    sys.exit(1)

# ==================== global constants and helper functions (unchanged) ====================
ASPECTS = settings.ASPECTS
REQUIRED_BLAST_FILES = ['.nhr', '.nin', '.nsq']

# ... (get_sequences, process_ontology_data, prop_parents are unchanged) ...

def get_sequences(fasta_file: str) -> dict:
    """Parse sequences from a FASTA file."""
    seq_dict = {}
    current_id = None
    seq_lines = []
    
    try:
        with open(fasta_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('>'):
                    if current_id is not None and seq_lines:
                        full_seq = ''.join(seq_lines)
                        seq_dict[current_id] = full_seq.upper().replace('T', 'U')
                    current_id = line[1:].split()[0].strip()
                    seq_lines = []
                else:
                    seq_lines.append(line)
            if current_id is not None and seq_lines:
                full_seq = ''.join(seq_lines)
                seq_dict[current_id] = full_seq.upper().replace('T', 'U')
    except IOError as e:
        print(f"Error reading {fasta_file}: {str(e)}", file=sys.stderr)
        sys.exit(1)
        
    if not seq_dict:
        print(f"Error: No valid sequences found in {fasta_file}", file=sys.stderr)
        # in generate_test mode, seq_dict may be empty (e.g. after filtering)
        # sys.exit(1) # no longer a hard exit
        
    print(f"Parsed {len(seq_dict)} sequences from {fasta_file}")
    return seq_dict

def process_ontology_data(df: pd.DataFrame, oboTools: ObOTools, aspect: str) -> pd.DataFrame:
    """Process the data of a single aspect: select the aspect and propagate parent terms"""
    aspect_df = df[df['aspect'] == aspect].copy()
    if aspect_df.empty:
        print(f"Warning: No terms found for {aspect}", file=sys.stderr)
        return pd.DataFrame()
    
    aspect_df = aspect_df.groupby('EntryID')['term'].agg(set).reset_index()
    
    # propagate parent terms
    aspect_df['term'] = aspect_df['term'].apply(oboTools.backprop_terms)
    
    # explode the list
    aspect_df = aspect_df.explode('term')
    aspect_df['aspect'] = aspect
    
    return aspect_df

def prop_parents(df: pd.DataFrame, oboTools: ObOTools) -> pd.DataFrame:
    """Propagate parent terms into the dataframe - RNA-specific version"""
    aspect_dfs = []
    for aspect in ASPECTS:
        cur_df = process_ontology_data(df, oboTools, aspect)
        if not cur_df.empty:
            aspect_dfs.append(cur_df)
    
    return pd.concat(aspect_dfs, ignore_index=True) if aspect_dfs else pd.DataFrame()


def create_features_and_labels(terms_df: pd.DataFrame, aspect: str, rnafm_features: dict, ia_data: dict, output_dir: str, term_list: List[str] = None):
    """
    Build the feature and label matrices; accepts a predefined GO term list (for the test set).
    """
    print(f"Creating features and labels for {aspect}...")
    
    unique_ids = sorted(terms_df['EntryID'].unique())
    num_seqs = len(unique_ids)
    
    if term_list:
        unique_terms = term_list
    else:
        unique_terms = sorted(terms_df['term'].unique())
        
    num_terms = len(unique_terms)
    term_to_idx = {term: i for i, term in enumerate(unique_terms)}
    id_to_idx = {entry_id: i for i, entry_id in enumerate(unique_ids)}
    
    labels_matrix = ssp.lil_matrix((num_seqs, num_terms), dtype=np.int8)
    
    # convert terms_df to a dict for faster lookups
    terms_dict = terms_df.groupby('EntryID')['term'].apply(set).to_dict()

    for entry_id, terms in terms_dict.items():
        if entry_id in id_to_idx:
            row_idx = id_to_idx[entry_id]
            for term in terms:
                if term in term_to_idx:
                    col_idx = term_to_idx[term]
                    labels_matrix[row_idx, col_idx] = 1
    
    # build the IA feature as a sparse matrix aligned with the labels
    ia_vector_sparse = ssp.lil_matrix((1, num_terms), dtype=np.float32)
    # IA data is only needed in training mode; in test mode it is ignored or taken from the training set
    # we assume ia_data is None in generate_test mode
    
    # store everything under one main directory
    aspect_output_dir = os.path.join(output_dir, aspect)
    os.makedirs(aspect_output_dir, exist_ok=True)
    
    # save feature files
    rnafm_features_dir = settings.settings_dict['RNAFM_OUTPUT_DIR']
    
    for entry_id in unique_ids:
        # only save features for sequences that have labels
        feature_path = os.path.join(rnafm_features_dir, f"{entry_id}.npy")
        if os.path.exists(feature_path):
            # copy the feature file into the new aspect directory
            shutil.copy(feature_path, os.path.join(aspect_output_dir, f"{entry_id}.npy"))
        # if the feature file is missing, skip the copy but still save the names and labels
            
    # save the full name list and the sparse label matrix
    np.save(os.path.join(aspect_output_dir, f"{aspect}_names.npy"), np.array(unique_ids))
    ssp.save_npz(os.path.join(aspect_output_dir, f"{aspect}_labels.npz"), labels_matrix.tocsr())

    # save the IA and terms lists only when processing the training set
    if not term_list:
        if ia_data is not None:
            for term, ia_value in ia_data.items():
                if term in term_to_idx:
                    ia_vector_sparse[0, term_to_idx[term]] = ia_value
            ssp.save_npz(os.path.join(aspect_output_dir, f"{aspect}_ia_vector.npz"), ia_vector_sparse.tocsr())

        # save the overall terms list
        with open(os.path.join(aspect_output_dir, f'{aspect}_terms.txt'), 'w') as f:
            for term in unique_terms:
                f.write(f"{term}\n")
    
    print(f"Data for {aspect} successfully saved to {aspect_output_dir}.")

# ... (run_make_db, run_rna_plm, run_ia_calculation are unchanged) ...

def run_make_db(train_terms_df: pd.DataFrame, train_seq_dict: dict):
    """Full pipeline for creating the BLAST database"""
    print("--- Creating BLAST Database ---")
    DatabaseDir = settings.settings_dict['alignment_db']
    goa_dir = settings.settings_dict['alignment_labels']
    
    os.makedirs(DatabaseDir, exist_ok=True)
    os.makedirs(goa_dir, exist_ok=True)

    # train_terms_df has already been parent-propagated here
    for aspect in ASPECTS:
        print(f"Processing database for {aspect}...")
        aspect_db_dir = os.path.join(DatabaseDir, aspect)
        os.makedirs(aspect_db_dir, exist_ok=True)
        
        cur_df = train_terms_df[train_terms_df['aspect'] == aspect].copy()
        if cur_df.empty:
            print(f"Skipping {aspect} - no terms found")
            continue
        
        cur_df_unique = cur_df.groupby('EntryID')['term'].agg(lambda x: ','.join(set(x))).reset_index()
        
        unique_entryids = set(cur_df_unique['EntryID'].unique())
        if not unique_entryids:
            print(f"Warning: No entries found for {aspect}")
            continue
        
        label_path = os.path.join(goa_dir, f'{aspect}_Term')
        cur_df_unique.to_csv(label_path, sep='\t', index=False, header=False)
        
        aspect_fasta_path = os.path.join(aspect_db_dir, 'AlignmentKNN.fasta')
        with open(aspect_fasta_path, 'w') as f:
            for entryid in unique_entryids:
                if entryid in train_seq_dict:
                    f.write(f">{entryid}\n{train_seq_dict[entryid]}\n")
        
        blast_db_path = os.path.join(aspect_db_dir, "AlignmentKNN")
        command = [
            os.path.join(settings.settings_dict['makeblastdb_path'], ),
            '-in', aspect_fasta_path,
            '-dbtype', 'nucl',
            '-out', blast_db_path
        ]
        
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            print(f"BLAST database for {aspect} created successfully.")
        except subprocess.CalledProcessError as e:
            print(f"Error creating BLAST database for {aspect}: {e.stderr}", file=sys.stderr)
            sys.exit(1)

def run_rna_plm(fasta_file: str, rna_plm_cpu: bool):
    """Run RNA-FM feature extraction"""
    if run_feature_extraction is None:
        print("RNA-FM feature extraction is skipped. Reason: 'rna_plm.py' module not found.")
        return None
    
    print("\n--- Starting RNA-FM feature extraction ---")
    
    rnafm_output_dir = settings.settings_dict.get('RNAFM_OUTPUT_DIR')
    rna_plm_batch_size = settings.settings_dict.get('rna_plm_batch_size', 1)

    if not rnafm_output_dir:
          print("Error: 'RNAFM_OUTPUT_DIR' not defined in settings.py.", file=sys.stderr)
          return None
    
    # key fix: set work_dir to the parent directory of rnafm_output_dir
    rnafm_work_dir = os.path.dirname(rnafm_output_dir)
    
    # make sure work_dir exists
    os.makedirs(rnafm_work_dir, exist_ok=True) 

    # call run_feature_extraction to start the extraction
    run_feature_extraction(
        fasta_file=fasta_file,
        work_dir=rnafm_work_dir, 
        batch_size=rna_plm_batch_size, 
        use_cpu=rna_plm_cpu
    )
    
    # feature files live under rnafm_output_dir
    rnafm_features_dir = rnafm_output_dir 
    
    rnafm_features = {}
    if os.path.isdir(rnafm_features_dir):
        files = os.listdir(rnafm_features_dir)
        print(f"Found {len(files)} files in RNA-FM output directory: {rnafm_features_dir}")
        for file_name in files:
            if file_name.endswith('.npy'):
                seq_id = os.path.splitext(file_name)[0]
                file_path = os.path.join(rnafm_features_dir, file_name)
                try:
                    # ⚠️ note: this loads every feature file in rnafm_features_dir
                    # if you run generate_test mode, this loads the features of the 233 test set (422 sequences)
                    data = np.load(file_path, allow_pickle=True)
                    if data.size > 0:
                        rnafm_features[seq_id] = {'features': data}
                except Exception as e:
                    print(f"Warning: Failed to load file {file_path}. Skipping. Error: {e}", file=sys.stderr)
    
    print(f"RNA-FM feature dictionary created with {len(rnafm_features)} entries.")
    if len(rnafm_features) == 0:
        print("Error: RNA-FM feature dictionary is empty. Please check the feature file names.", file=sys.stderr)
    return rnafm_features


def run_ia_calculation(train_terms_tsv: str, output_file: str):
    """Run the IA script and load its results"""
    print("\n--- Running IA script ---")
    
    ia_script = os.path.abspath(settings.settings_dict['ia_script'])
    obo_file = os.path.abspath(settings.settings_dict['obo_file'])
    
    # verify that the files required by the IA script exist
    if not os.path.exists(ia_script):
        print(f"Error: IA script not found at {ia_script}", file=sys.stderr)
        return None
    if not os.path.exists(obo_file):
        print(f"Error: OBO file not found at {obo_file}", file=sys.stderr)
        return None

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    cmd = [
        'python', ia_script,
        '--annot', train_terms_tsv,
        '--graph', obo_file,
        '--prop',
        '-o', output_file
    ]
    
    print(f"Executing IA command: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"IA calculation completed. File saved to: {output_file}")
    except subprocess.CalledProcessError as e:
        print(f"IA calculation failed: {e.stderr}", file=sys.stderr)
        return None
        
    return output_file

# ==================== added: independent test-set processing ====================

def process_test_data(oboTools: ObOTools, rnafm_features: dict):
    """Process the independent test set: features and labels"""
    print("\n" + "=" * 80)
    print("--- Starting Independent Test Data Processing (233 (422-sequence test set)) ---")
    print("=" * 80)
    
    # 1. load the test-set data (233 test set, 422 sequences)
    test_terms_df = pd.read_csv(settings.settings_dict['test_terms_tsv'], sep='\t')
    # test_seq_dict = get_sequences(settings.settings_dict['test_seqs_fasta']) # for a sanity check only, no longer needed here
    test_output_parent_dir = settings.settings_dict['TRAIN_DATA_CLEAN_DIR']
    
    # 2. propagate parent terms
    processed_test_terms_df = prop_parents(test_terms_df, oboTools)
    
    for aspect in ASPECTS:
        print(f"\nProcessing test aspect: {aspect}")
        
        # select the propagated data of the current aspect
        aspect_df = processed_test_terms_df[processed_test_terms_df['aspect'] == aspect].copy()
        if aspect_df.empty:
            print(f"Warning: No terms found for test {aspect}. Skipping.", file=sys.stderr)
            continue
            
        # key point: use the training-set terms to fix the label dimensionality of the test set
        train_aspect_dir = os.path.join(settings.settings_dict['TRAIN_DATA_CLEAN_DIR'], aspect)
        train_terms_file = os.path.join(train_aspect_dir, f'{aspect}_terms.txt')
        
        if not os.path.exists(train_terms_file):
             print(f"Error: Training terms list not found at {train_terms_file}. Cannot unify test labels. Run without --generate_test first.", file=sys.stderr)
             continue
             
        # load the GO terms list of the training set (219)
        with open(train_terms_file, 'r') as f:
             train_terms = [line.strip() for line in f]
             
        # set the output directory
        test_aspect_dir = os.path.join(test_output_parent_dir, 'IndependentTest', aspect)
        os.makedirs(test_aspect_dir, exist_ok=True)

        # call create_features_and_labels with the training-set terms list as the dimensionality
        # note: rnafm_features is passed in here, but it should already have been generated and loaded by run_rna_plm
        # create_features_and_labels handles the copying of feature files internally
        create_features_and_labels(
            aspect_df, 
            aspect, 
            rnafm_features, 
            ia_data=None, # the test set does not need IA
            output_dir=os.path.join(test_output_parent_dir, 'IndependentTest'), # pass the parent directory; the function creates the aspect directory itself
            term_list=train_terms # force the training-set GO term list
        )
        
    print("\nIndependent Test Data Processing Complete!")


# ==================== main pipeline ====================
def main():
    parser = argparse.ArgumentParser(description='RNA GO Annotation Data Preparation')
    parser.add_argument('--config', choices=['BPO', 'CCO', 'MFO'], default=settings.CONFIG_NAME)
    parser.add_argument('--db-only', action='store_true',
                        help='Build BLAST database and labels without packaging training features or folds.')
    parser.add_argument('--make_db', action='store_true', help='Create BLAST database from training sequences.')
    parser.add_argument('--ia', action='store_true', help='Calculate Information Content for each GO term.')
    parser.add_argument('--rna_fm', action='store_true', help='Deprecated: RNA-FM vectors do not match final model dimensions; use the aspect-specific extractor directly.')
    parser.add_argument('--rna_fm_cpu', action='store_true', help='Force RNA-FM feature extraction to use CPU.')
    
    # ✨ key fix: add the --generate_test argument
    parser.add_argument('--generate_test', action='store_true', help='Generate independent test data (233.fasta/233.tsv).')
    
    args = parser.parse_args()
    if args.config != settings.CONFIG_NAME:
        parser.error(f"--config {args.config} does not match loaded config {settings.CONFIG_NAME}")
    if args.db_only and (args.generate_test or args.ia or args.rna_fm):
        parser.error("--db-only cannot be combined with test, IA or feature preparation")
    if args.rna_fm:
        parser.error("--rna_fm creates legacy RNA-FM features that are incompatible with the final models; run the RiNALMo/ERNIE-RNA extractor for the selected aspect first")
    
    print("=" * 80)
    print("RNA GO Annotation Data Preparation Tool")
    print("=" * 80)
    
    # step 1: load sequences and ontology data (different data per mode)
    print("--- Step 1: Loading data ---")
    
    if args.generate_test:
        terms_tsv = settings.settings_dict['test_terms_tsv']
        fasta_file = settings.settings_dict['test_seqs_fasta']
    else:
        terms_tsv = settings.settings_dict['train_terms_tsv']
        fasta_file = settings.settings_dict['train_seqs_fasta']
        
    terms_df = pd.read_csv(terms_tsv, sep='\t')
    seq_dict = get_sequences(fasta_file)
    oboTools = ObOTools(settings.settings_dict['obo_file'])
    
    # step 2: propagate parent terms
    print("\n--- Step 2: Propagating parent terms ---")
    processed_terms_df = prop_parents(terms_df, oboTools)
    
    # steps 3-5: feature and IA computation (training mode only)
    rnafm_features = None
    ia_data = None
    
    # Final-model SPP features are generated by the aspect-specific extractors.
    # This preparation step only packages those vectors with the labels.
    if args.generate_test:
        feature_dir = settings.settings_dict['RNAFM_OUTPUT_DIR']
        missing = [entry_id for entry_id in pd.read_csv(terms_tsv, sep='\t')['EntryID'].unique()
                   if not os.path.isfile(os.path.join(feature_dir, f'{entry_id}.npy'))]
        if missing:
            parser.error(f"Missing {len(missing)} precomputed feature files in {feature_dir}; run the selected aspect's SPP extractor first")
    
    if not args.generate_test:
        # step 3: create the BLAST database if requested (training set only)
        if args.make_db or args.db_only:
            run_make_db(processed_terms_df, seq_dict)
            if args.db_only:
                return
            
        # step 5: run the IA computation if requested (training set only)
        if args.ia:
            ia_file = os.path.abspath(os.path.join(settings.settings_dict['TRAIN_DATA_CLEAN_DIR'], 'IA.txt'))
            ia_file_path = run_ia_calculation(terms_tsv, ia_file)
            if ia_file_path and os.path.exists(ia_file_path):
                try:
                    ia_df = pd.read_csv(ia_file_path, sep='\t', header=None, names=['term', 'IA'])
                    ia_data = ia_df.set_index('term')['IA'].to_dict()
                    print("IA data loaded successfully.")
                except Exception as e:
                    print(f"Error loading IA data: {e}", file=sys.stderr)
                    ia_data = None


    # step 6A: independent test-set processing
    if args.generate_test:
        # call the test-set processing function directly
        process_test_data(oboTools, None)
        
    # steps 6B & 7: training-set processing, saving and K-fold splitting
    else: # training mode
        
        # step 6: process each aspect and save the data (full training set)
        print("\n--- Step 6: Processing each aspect and saving data (Full Training Set) ---")
        for aspect in ASPECTS:
            print(f"\nProcessing aspect: {aspect}")
            aspect_df = processed_terms_df[processed_terms_df['aspect'] == aspect].copy()
            if aspect_df.empty:
                continue
            
            # create the full-training-set files, including the GO terms list
            create_features_and_labels(
                aspect_df,
                aspect,
                rnafm_features, 
                ia_data,
                settings.settings_dict['TRAIN_DATA_CLEAN_DIR']
            )

        # step 7: split and save the data (K-fold)
        print("\n--- Step 7: Splitting and saving data for cross-validation ---")
        
        for aspect in ASPECTS:
            print(f"\nSplitting data for {aspect}...")
            # ... (K-fold splitting logic unchanged)
            aspect_dir = os.path.join(settings.settings_dict['TRAIN_DATA_CLEAN_DIR'], aspect)
            if not os.path.exists(aspect_dir):
                print(f"Warning: Directory not found for {aspect}. Skipping split.", file=sys.stderr)
                continue
                
            names_path = os.path.join(aspect_dir, f"{aspect}_names.npy")
            labels_path = os.path.join(aspect_dir, f"{aspect}_labels.npz")

            if not os.path.exists(names_path) or not os.path.exists(labels_path):
                 print(f"Warning: Required names/labels file not found for {aspect}. Skipping split.", file=sys.stderr)
                 continue
                 
            names = np.load(names_path, allow_pickle=True)
            labels = ssp.load_npz(labels_path)
            
            labels_dense = labels.toarray()
            # make sure there are enough samples and positive labels for stratified sampling
            if labels_dense.sum() == 0 or labels_dense.shape[0] < 5:
                print(f"Warning: Insufficient samples or positive labels found for {aspect}. Skipping cross-validation split.", file=sys.stderr)
                continue
                
            from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
            mskf = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            
            for fold, (train_valid_index, test_index) in enumerate(mskf.split(names, labels_dense)):
                # 80% train/valid, 20% test
                # then split the 80% into 80% train and 20% valid (i.e. 64% train, 16% valid)
                train_valid_size = len(train_valid_index)
                train_size = int(0.8 * train_valid_size)
                np.random.shuffle(train_valid_index)
                
                train_index_part = train_valid_index[:train_size]
                valid_index_part = train_valid_index[train_size:]
                
                # create the folder holding this fold's data
                fold_dir = os.path.join(settings.settings_dict['TRAIN_DATA_CLEAN_DIR'], f'fold_{fold}', aspect)
                os.makedirs(fold_dir, exist_ok=True)
                
                # save names and labels
                train_names = names[train_index_part]
                valid_names = names[valid_index_part]
                test_names = names[test_index] # the K-Fold hold-out set (validation split)
                
                train_labels = labels[train_index_part]
                valid_labels = labels[valid_index_part]
                test_labels = labels[test_index]
                
                # save the training split
                np.save(os.path.join(fold_dir, f'{aspect}_train_names.npy'), train_names)
                ssp.save_npz(os.path.join(fold_dir, f'{aspect}_train_labels.npz'), train_labels.tocsr())
                
                # save the validation split
                np.save(os.path.join(fold_dir, f'{aspect}_valid_names.npy'), valid_names)
                ssp.save_npz(os.path.join(fold_dir, f'{aspect}_valid_labels.npz'), valid_labels.tocsr())
                
                # save the test split
                np.save(os.path.join(fold_dir, f'{aspect}_test_names.npy'), test_names)
                ssp.save_npz(os.path.join(fold_dir, f'{aspect}_test_labels.npz'), test_labels.tocsr())
                
                print(f"Fold {fold} saved: Train={len(train_names)}, Valid={len(valid_names)}, Test={len(test_names)}")

    print("\n" + "=" * 80)
    print("RNA GO Annotation Data Processing Complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
