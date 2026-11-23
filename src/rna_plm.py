import sys
import os
import argparse
import math
from os.path import join
from typing import List, Tuple
import torch
import numpy as np
from tqdm import tqdm
from Bio import SeqIO
import fm 

class RNAFMExtractor:
    """Extract RNA features with RNA-FM (uniform chunking + direct seamless concatenation)."""
    
    EMBED_DIM_PER_LAYER = 640
    TARGET_LAYERS = [10, 11, 12] 
    FINAL_EMBEDDING_DIM = EMBED_DIM_PER_LAYER * len(TARGET_LAYERS)
    FORCED_MAX_SEQ_LENGTH = 1020  # physical limit of RNA-FM

    def __init__(self, fasta_file: str, work_dir: str, batch_size: int, use_gpu: bool):
        self.fasta_file = fasta_file
        self.output_dir = join(work_dir, 'rnafm_embeddings') 
        self.batch_size = batch_size
        
        if use_gpu and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        print(f"Device: {self.device}")

        self.max_len = self.FORCED_MAX_SEQ_LENGTH
        
        self.model, self.alphabet = self._load_model()
        self.layer_indices = self.TARGET_LAYERS
        
        os.makedirs(self.output_dir, exist_ok=True)

    def _load_model(self):
        print("Auto-downloading and loading the RNA-FM t12 model...")
        try:
            model, alphabet = fm.pretrained.rna_fm_t12() 
        except AttributeError:
            try:
                import esm 
                model, alphabet = esm.pretrained.load_model_and_alphabet('esm_rna_t12') 
            except Exception as e:
                print("❌ Fatal error: failed to auto-load the ESM Hub model.")
                sys.exit(1)
            
        model.to(self.device)
        model.eval()
        print(f"RNA-FM model loaded successfully on {self.device}.")
        return model, alphabet

    def parse_fasta(self, fasta_file: str) -> List[Tuple[str, str]]:
        rna_data = []
        skipped_count = 0
        VALID_BASES = {'A', 'C', 'G', 'U'}
        
        for record in SeqIO.parse(fasta_file, 'fasta'):
            seq = str(record.seq).upper().replace('T', 'U')
            seq = ''.join(base for base in seq if base in VALID_BASES)
            
            if not seq:
                skipped_count += 1
                continue
                
            rna_data.append((record.id, seq))
        
        print("-" * 40)
        print(f"Parsed and cleaned {len(rna_data)} valid sequences (ready for uniform chunking).")
        print("-" * 40)
        return rna_data

    def _process_chunk_batch(self, batch_chunks, batch_converter):
        # batch_chunks: [(seq_id, chunk_idx, total_chunks, chunk_str), ...]
        batch_data = [(f"{item[0]}_{item[1]}", item[3]) for item in batch_chunks]
        
        batch_labels, batch_strs, batch_tokens = batch_converter(batch_data)
        batch_tokens = batch_tokens.to(self.device)

        with torch.no_grad():
            results = self.model(batch_tokens, repr_layers=self.layer_indices)
            
        chunk_results = []
        for j, item in enumerate(batch_chunks):
            chunk_len = len(item[3])
            parts = []
            for layer in self.layer_indices:
                parts.append(results["representations"][layer][j, 1:1+chunk_len])
                
            chunk_emb = torch.cat(parts, dim=1).cpu().numpy()
            chunk_results.append((item[0], item[1], item[2], chunk_emb))
            
        return chunk_results

    def extract_features(self):
        rna_data = self.parse_fasta(self.fasta_file)
        if not rna_data:
            return

        # 1. Run uniform chunking
        all_chunks = []
        
        for seq_id, seq_str in rna_data:
            L = len(seq_str)
            
            if L <= self.max_len:
                # Not too long: keep it whole
                all_chunks.append((seq_id, 0, 1, seq_str))
            else:
                # Too long: split evenly
                num_chunks = math.ceil(L / self.max_len)
                base_chunk_len = L // num_chunks
                remainder = L % num_chunks
                
                start_idx = 0
                for chunk_idx in range(num_chunks):
                    # Spread the remainder over the leading chunks so lengths differ by at most 1
                    current_len = base_chunk_len + 1 if chunk_idx < remainder else base_chunk_len
                    end_idx = start_idx + current_len
                    chunk_str = seq_str[start_idx:end_idx]
                    
                    all_chunks.append((seq_id, chunk_idx, num_chunks, chunk_str))
                    start_idx = end_idx
                
        print(f"{len(rna_data)} sequences split into {len(all_chunks)} uniform chunks, ready to process.")

        batch_converter = self.alphabet.get_batch_converter()
        seq_accumulators = {}  
        failed_sequences = set()

        # 2. Batch processing
        for i in tqdm(range(0, len(all_chunks), self.batch_size), desc="Extract & Concat"):
            batch = all_chunks[i:i + self.batch_size]
            
            try:
                processed_chunks = self._process_chunk_batch(batch, batch_converter)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    tqdm.write(f"\n[!] Batch OOM! Falling back to per-chunk processing...")
                    if 'cuda' in self.device:
                        torch.cuda.empty_cache() 
                    processed_chunks = []
                    for single_chunk in batch:
                        try:
                            res = self._process_chunk_batch([single_chunk], batch_converter)
                            processed_chunks.extend(res)
                        except Exception as inner_e:
                            tqdm.write(f"  [-] Chunk failed: {inner_e}")
                            failed_sequences.add(single_chunk[0])
                else:
                    tqdm.write(f"\n[!] CUDA error: {e}")
                    failed_sequences.update([item[0] for item in batch])
                    continue

            # 3. Assemble in order (uniform, non-overlapping chunks are simply concatenated in order)
            for seq_id, chunk_idx, total_chunks, chunk_emb in processed_chunks:
                if seq_id in failed_sequences:
                    continue 
                    
                if seq_id not in seq_accumulators:
                    seq_accumulators[seq_id] = [None] * total_chunks
                
                seq_accumulators[seq_id][chunk_idx] = chunk_emb
                
                # Check whether all chunks are present
                if all(c is not None for c in seq_accumulators[seq_id]):
                    # Concatenate in order to restore the original length L
                    final_emb = np.concatenate(seq_accumulators[seq_id], axis=0)
                    output_path = join(self.output_dir, f"{seq_id}.npy")
                    np.save(output_path, final_emb)
                    
                    del seq_accumulators[seq_id]

        print(f"\n{'='*40}")
        print(f"✅ Uniform extraction and concatenation completed!")
        print(f"Feature files saved to: {self.output_dir}")
        print(f"{'='*40}")

def run_feature_extraction(fasta_file: str, work_dir: str, batch_size: int, use_cpu: bool, pretraining_path: str = 'dummy'):
    embedder = RNAFMExtractor(fasta_file=fasta_file, work_dir=work_dir, batch_size=batch_size, use_gpu=not use_cpu)
    embedder.extract_features()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract lossless uniformly chunked RNA features with RNA-FM.")
    parser.add_argument("fasta_file", type=str, help="Path to the input FASTA file.")
    parser.add_argument("work_dir", type=str, help="Working directory; features are saved to work_dir/rnafm_embeddings/.")
    parser.add_argument("--pretraining", type=str, default='dummy')
    parser.add_argument("--batch", type=int, default=32, dest='batch_size', help="Batch size for feature extraction.")
    parser.add_argument("--cpu", action='store_true', help="Force CPU execution.")
    
    args = parser.parse_args()
    run_feature_extraction(args.fasta_file, args.work_dir, args.batch_size, args.cpu, args.pretraining)