#!/usr/bin/env python3
"""
RiNALMo-Giga feature extraction + offline SPP pooling -- head-truncation variant (for B5/C1 ablations)
Only difference from extract_rinalmo_spp.py (uniform chunking): over-length sequences keep only the first 1020 nt (head), no chunking.

2026-09-10 optimization: cross-sequence batching (previously one forward per sequence, ~1.7 seq/s).
batch_tokenize pads to the longest sequence in the batch, hooks capture (B, L+1, C), then per-sequence slicing + SPP.
OOM halves the batch and retries automatically. Resumable: existing {id}.npy files are skipped.
Output: <outdir>/{seq_id}.npy (MFO default: database/rinalmo_embeddings), (26880,) float32
"""
import sys, os, math, argparse
from os.path import join
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from Bio import SeqIO


class RiNALMo_SPP_Head_Extractor:
    EMBED_DIM_PER_LAYER = 1280
    TARGET_LAYERS = [31, 32, 33]        # 1-indexed
    LAYER_INDICES = [l - 1 for l in TARGET_LAYERS]  # 0-indexed
    SPP_LEVELS = [1, 2, 4]
    FINAL_DIM = EMBED_DIM_PER_LAYER * len(TARGET_LAYERS) * sum(SPP_LEVELS)  # 26880
    MAX_LEN = 1020

    def __init__(self, fasta_file: str, output_dir: str, batch_size: int = 16, use_gpu: bool = True):
        self.fasta_file = fasta_file
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.cur_batch = batch_size
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        os.makedirs(output_dir, exist_ok=True)
        print(f"device: {self.device}")

        if self.device != "cuda":
            raise RuntimeError("RiNALMo-Giga extraction requires CUDA and flash-attn. "
                               "For the offline CPU benchmark use scripts/benchmark.py.")
        from backbones import rinalmo_checkpoint
        rinalmo_checkpoint()
        from rinalmo.pretrained import get_pretrained_model
        self.model, self.alphabet = get_pretrained_model(model_name='giga-v1')
        self.model.to(self.device).eval()
        self.hidden_states = {}
        self._register_hooks()
        print(f"RiNALMo-Giga loaded ({sum(p.numel() for p in self.model.parameters())/1e6:.1f}M) "
              f"[head mode, batch={batch_size}]")

    def _register_hooks(self):
        def get_hook(name):
            def hook(module, input, output):
                self.hidden_states[name] = output[0].detach()
            return hook
        for li in self.LAYER_INDICES:
            self.model.transformer.blocks[li].register_forward_hook(get_hook(li))

    @staticmethod
    def apply_spp_1d(features, levels):
        """(L,C) → (sum(levels)*C,) offline SPP"""
        x = features.unsqueeze(0).transpose(1, 2)  # (1, C, L)
        pooled = []
        for level in levels:
            out = F.adaptive_avg_pool1d(x, output_size=level)
            pooled.append(out.reshape(1, -1))
        return torch.cat(pooled, dim=1).squeeze(0)

    def _seq_emb(self, j, seq_len):
        """Take entry j from the current batch hidden_states, concatenate 3 layers → (seq_len, 3840)"""
        parts = [self.hidden_states[li][j, 1:1 + seq_len] for li in self.LAYER_INDICES]
        return torch.cat(parts, dim=1)

    def _forward_batch(self, seqs):
        """One forward for one batch of (truncated) sequences, returns a list of per-sequence SPP features"""
        tokens = torch.tensor(self.alphabet.batch_tokenize(seqs), dtype=torch.int64, device=self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            self.model(tokens)
        outs = []
        for j, s in enumerate(seqs):
            full = self._seq_emb(j, len(s)).float()
            outs.append(self.apply_spp_1d(full, self.SPP_LEVELS).cpu().numpy())
        self.hidden_states.clear()
        return outs

    def extract_all(self):
        records = list(SeqIO.parse(self.fasta_file, 'fasta'))
        done = set(f[:-4] for f in os.listdir(self.output_dir))
        todo = []
        skipped_empty = 0
        for r in records:
            if r.id in done:
                continue
            seq = str(r.seq).upper().replace('T', 'U')
            seq = ''.join(b for b in seq if b in 'ACGU')
            if not seq:
                skipped_empty += 1
                continue
            todo.append((r.id, seq[:self.MAX_LEN]))
        print(f"total {len(records)} seqs, already extracted {len(records)-len(todo)-skipped_empty}, "
              f"to extract {len(todo)}, empty seq {skipped_empty} → {self.output_dir}")

        failed = 0
        i = 0
        bar = tqdm(total=len(todo), unit='seq')
        while i < len(todo):
            b = min(self.cur_batch, len(todo) - i)
            chunk = todo[i:i + b]
            try:
                embs = self._forward_batch([s for _, s in chunk])
            except RuntimeError as e:
                if 'out of memory' in str(e).lower() and self.cur_batch > 1:
                    self.cur_batch = max(1, self.cur_batch // 2)
                    torch.cuda.empty_cache()
                    tqdm.write(f"  ⚠ OOM, batch lowered to {self.cur_batch}")
                    continue
                failed += b
                tqdm.write(f"  batch@{i} failed: {str(e)[:80]}")
                torch.cuda.empty_cache()
                i += b
                bar.update(b)
                continue
            for (sid, _), emb in zip(chunk, embs):
                np.save(join(self.output_dir, f"{sid}.npy"), emb)
            i += b
            bar.update(b)
        bar.close()
        print(f"✅ done: {len(todo) - failed}/{len(todo)} seqs, failed {failed}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('fasta')
    parser.add_argument('outdir')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--cpu', action='store_true', help='unsupported by RiNALMo-Giga')
    args = parser.parse_args()
    ext = RiNALMo_SPP_Head_Extractor(args.fasta, args.outdir, batch_size=args.batch, use_gpu=not args.cpu)
    ext.extract_all()
    missing = [r.id for r in SeqIO.parse(args.fasta, "fasta")
               if not os.path.isfile(join(args.outdir, r.id + ".npy"))]
    if missing:
        raise SystemExit(f"Missing {len(missing)} output vectors, first IDs: {missing[:5]}")
