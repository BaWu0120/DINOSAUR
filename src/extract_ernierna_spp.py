#!/usr/bin/env python3
"""
ERNIE-RNA feature extraction + offline SPP pooling -- uniform-chunking variant (for B1/C5 ablations)
Only difference from extract_spp.py (head truncation 1022): over-length sequences are chunked uniformly (each ≤1022, length difference ≤1),
extracted chunk by chunk and concatenated back to full length in order, then SPP[1,2,4] is applied.
Chunking formula is identical to ablation_ernierna_chunk/rna_plm.py::_uniform_chunks.

2026-09-10 optimization: cross-sequence chunk batching (previously one forward per chunk, ~0.83 seq/s).
All chunks of the sequences in one group are flattened and sent to forward as chunk_batch, then concatenated back per sequence.
OOM halves the batch automatically. Resumable: existing {id}.npy files are skipped.
Output: database/spp_features_chunk/{seq_id}.npy, (16128,) float32
"""
import sys, os, math, argparse
from os.path import join
import torch
import numpy as np
from tqdm import tqdm
from Bio import SeqIO
import torch.nn.functional as F


class ERNIERNA_SPP_Chunk_Extractor:
    EMBED_DIM_PER_LAYER = 768
    TARGET_LAYERS = [10, 11, 12]
    LAYER_INDICES = [9, 10, 11]  # 0-indexed
    SPP_LEVELS = [1, 2, 4]
    FINAL_DIM = 768 * 3 * sum(SPP_LEVELS)  # 16128
    MAX_LEN = 1022

    def __init__(self, fasta_file: str, output_dir: str, chunk_batch: int = 32,
                 group_size: int = 64, use_gpu: bool = True):
        self.fasta_file = fasta_file
        self.output_dir = output_dir
        self.chunk_batch = chunk_batch
        self.cur_batch = chunk_batch
        self.group_size = group_size
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        os.makedirs(output_dir, exist_ok=True)
        self.model, self.tokenizer = self._load_model()
        self.hidden_states = {}
        self._register_hooks()
        self.seq_first = self._probe_layout()

    def _probe_layout(self):
        """Probe the tensor layout of the hook output: (L,B,C) sequence-first or (B,L,C) batch-first"""
        toks = self.tokenizer(["ACGU" * 5, "ACGU" * 8], return_tensors="pt", padding=True)
        with torch.no_grad():
            self.model(toks['input_ids'].to(self.device),
                       attention_mask=toks['attention_mask'].to(self.device))
        h = self.hidden_states[self.LAYER_INDICES[0]]
        seq_first = (h.shape[0] == toks['input_ids'].shape[1])
        self.hidden_states.clear()
        print(f"  hidden layout: {'(L,B,C) seq-first' if seq_first else '(B,L,C) batch-first'}")
        return seq_first

    def _load_model(self):
        from backbones import load_ernie
        model, tok = load_ernie()
        model.to(self.device).eval()
        print(f"ERNIE-RNA loaded ({sum(p.numel() for p in model.parameters())/1e6:.1f}M) "
              f"[chunk mode, chunk_batch={self.chunk_batch}]")
        return model, tok

    def _register_hooks(self):
        def get_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    self.hidden_states[name] = output[0].detach()
                else:
                    self.hidden_states[name] = output.detach()
            return hook
        for layer_idx in self.LAYER_INDICES:
            self.model.layers[layer_idx].register_forward_hook(get_hook(layer_idx))

    @staticmethod
    def apply_spp_1d(features, levels):
        """(L,C) → (sum(levels)*C,) offline SPP"""
        x = features.unsqueeze(0).transpose(1, 2)
        pooled = []
        for level in levels:
            out = F.adaptive_avg_pool1d(x, output_size=level)
            pooled.append(out.reshape(1, -1))
        return torch.cat(pooled, dim=1).squeeze(0)

    def _uniform_chunks(self, seq_str: str):
        """Uniform chunking: chunk lengths differ by ≤1 and each chunk is ≤ max_len (matches the direct-training chunk implementation)"""
        L = len(seq_str)
        if L <= self.MAX_LEN:
            return [(0, 1, seq_str)]
        num_chunks = math.ceil(L / self.MAX_LEN)
        while True:
            base = L // num_chunks
            rem = L % num_chunks
            if base + (1 if rem > 0 else 0) <= self.MAX_LEN:
                break
            num_chunks += 1
        chunks, start = [], 0
        for ci in range(num_chunks):
            clen = base + (1 if ci < rem else 0)
            chunks.append((ci, num_chunks, seq_str[start:start + clen]))
            start += clen
        return chunks

    def _chunk_embs(self, chunk_strs):
        """One forward for one chunk batch → per-chunk (L_chunk, 2304) CPU tensor"""
        tokens = self.tokenizer(list(chunk_strs), return_tensors="pt", padding=True)
        input_ids = tokens['input_ids'].to(self.device)
        attn = tokens['attention_mask'].to(self.device)
        with torch.no_grad():
            self.model(input_ids, attention_mask=attn)
        outs = []
        for j, cs in enumerate(chunk_strs):
            L = len(cs)
            parts = []
            for li in self.LAYER_INDICES:
                h = self.hidden_states[li]
                v = h[1:1 + L, j, :] if self.seq_first else h[j, 1:1 + L, :]
                parts.append(v.float().cpu())
            outs.append(torch.cat(parts, dim=1))  # (L_chunk, 2304)
        self.hidden_states.clear()
        return outs

    def _extract_group(self, group):
        """group: [(seq_id, seq_str)] → {seq_id: np.ndarray(16128,)}"""
        flat = []           # (gidx, cidx, ctotal, chunk_str)
        parts = []
        for gi, (sid, seq) in enumerate(group):
            cks = self._uniform_chunks(seq)
            parts.append([None] * len(cks))
            for ci, total, cs in cks:
                flat.append((gi, ci, total, cs))

        i = 0
        while i < len(flat):
            b = min(self.cur_batch, len(flat) - i)
            batch = flat[i:i + b]
            embs = self._chunk_embs([c[3] for c in batch])
            for (gi, ci, _total, _cs), e in zip(batch, embs):
                parts[gi][ci] = e
            i += b

        out = {}
        for gi, (sid, _seq) in enumerate(group):
            full = torch.cat(parts[gi], dim=0)  # (L, 2304)
            out[sid] = self.apply_spp_1d(full, self.SPP_LEVELS).numpy()
        return out

    def extract_all(self):
        records = list(SeqIO.parse(self.fasta_file, 'fasta'))
        done = set(f.replace('.npy', '') for f in os.listdir(self.output_dir))
        todo, skipped_empty = [], 0
        for r in records:
            if r.id in done:
                continue
            seq = str(r.seq).upper().replace('T', 'U')
            seq = ''.join(b for b in seq if b in 'ACGU')
            if not seq:
                skipped_empty += 1
                continue
            todo.append((r.id, seq))
        print(f"total {len(records)} seqs, to extract {len(todo)}, empty seq {skipped_empty} → {self.output_dir}")

        failed = 0
        i = 0
        bar = tqdm(total=len(todo), unit='seq')
        while i < len(todo):
            g = todo[i:i + self.group_size]
            try:
                res = self._extract_group(g)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower() and self.cur_batch > 1:
                    self.cur_batch = max(1, self.cur_batch // 2)
                    torch.cuda.empty_cache()
                    tqdm.write(f"  ⚠ OOM, chunk_batch lowered to {self.cur_batch}")
                    continue
                raise
            for sid, emb in res.items():
                np.save(join(self.output_dir, f"{sid}.npy"), emb)
            i += len(g)
            bar.update(len(g))
        bar.close()
        print(f"✅ done: {len(todo) - failed}/{len(todo)}, failed {failed}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('fasta')
    parser.add_argument('outdir')
    parser.add_argument('--batch', type=int, default=32, help='chunk batch')
    parser.add_argument('--group', type=int, default=64, help='number of sequences processed per group')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    ext = ERNIERNA_SPP_Chunk_Extractor(args.fasta, args.outdir, chunk_batch=args.batch,
                                       group_size=args.group, use_gpu=not args.cpu)
    ext.extract_all()
    missing = [r.id for r in SeqIO.parse(args.fasta, "fasta")
               if not os.path.isfile(join(args.outdir, r.id + ".npy"))]
    if missing:
        raise SystemExit(f"Missing {len(missing)} output vectors, first IDs: {missing[:5]}")
