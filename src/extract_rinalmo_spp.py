#!/usr/bin/env python3
"""
RiNALMo-Giga feature extraction + offline SPP pooling (for transfer learning)
Pipeline: uniform chunking (≤1020 nt, same as direct training) → extract blocks.31+32+33 chunk by chunk → merge back in order to full length (L,3840)
      → offline SPP[1,2,4] → (26880,) fixed-length vector
Output: database/rinalmo_spp/{seq_id}.npy, file name = fasta record.id
"""
import sys, os, math, argparse
from os.path import join
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from Bio import SeqIO


class RiNALMo_SPP_Extractor:
    EMBED_DIM_PER_LAYER = 1280
    TARGET_LAYERS = [31, 32, 33]        # 1-indexed
    LAYER_INDICES = [l - 1 for l in TARGET_LAYERS]  # 0-indexed
    SPP_LEVELS = [1, 2, 4]
    FINAL_DIM = EMBED_DIM_PER_LAYER * len(TARGET_LAYERS) * sum(SPP_LEVELS)  # 26880
    MAX_LEN = 1020

    def __init__(self, fasta_file: str, output_dir: str, batch_size: int = 8, use_gpu: bool = True):
        self.fasta_file = fasta_file
        self.output_dir = output_dir
        self.batch_size = batch_size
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
        print(f"RiNALMo-Giga loaded ({sum(p.numel() for p in self.model.parameters())/1e6:.1f}M)")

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

    @staticmethod
    def split_chunks(seq, max_len):
        """Uniform chunking, same as RiNALMo direct training; returns [(chunk_idx, total, chunk_str)]"""
        L = len(seq)
        if L <= max_len:
            return [(0, 1, seq)]
        num_chunks = math.ceil(L / max_len)
        base = L // num_chunks
        rem = L % num_chunks
        chunks, start = [], 0
        for i in range(num_chunks):
            cur = base + 1 if i < rem else base
            chunks.append((i, num_chunks, seq[start:start + cur]))
            start += cur
        return chunks

    def _forward_batch(self, chunk_strs):
        tokens = torch.tensor(self.alphabet.batch_tokenize(chunk_strs), dtype=torch.int64, device=self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            self.model(tokens)
        return tokens.shape[0]

    def _chunk_emb(self, j, chunk_len):
        parts = []
        for li in self.LAYER_INDICES:
            h = self.hidden_states[li][j, 1:1 + chunk_len]  # skip CLS
            parts.append(h)
        return torch.cat(parts, dim=1)  # (L_chunk, 3840)

    def extract_all(self):
        records = list(SeqIO.parse(self.fasta_file, 'fasta'))
        done = set(f[:-4] for f in os.listdir(self.output_dir))
        todo = [r for r in records if r.id not in done]
        print(f"total {len(records)} seqs, to extract {len(todo)} → {self.output_dir}")

        failed, skipped_empty = 0, 0
        for r in tqdm(todo):
            seq = str(r.seq).upper().replace('T', 'U')
            seq = ''.join(b for b in seq if b in 'ACGU')
            if not seq:
                skipped_empty += 1
                continue
            try:
                emb = self._extract_one(seq)
                np.save(join(self.output_dir, f"{r.id}.npy"), emb)
            except Exception as e:
                failed += 1
                tqdm.write(f"  {r.id} failed: {str(e)[:80]}")
                if 'cuda' in self.device:
                    torch.cuda.empty_cache()
        print(f"✅ done: {len(todo) - failed - skipped_empty}/{len(todo)}, failed {failed}, empty seq {skipped_empty}")

    def _extract_one(self, seq):
        chunks = self.split_chunks(seq, self.MAX_LEN)
        parts = [None] * chunks[0][1]
        for start_i in range(0, len(chunks), self.batch_size):
            batch = chunks[start_i:start_i + self.batch_size]
            n = self._forward_batch([c[2] for c in batch])
            for j, (ci, total, cs) in enumerate(batch):
                parts[ci] = self._chunk_emb(j, len(cs))
        full = torch.cat(parts, dim=0).to(self.device)  # (L, 3840)
        return self.apply_spp_1d(full, self.SPP_LEVELS).cpu().numpy()  # (26880,)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('fasta')
    parser.add_argument('outdir')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--cpu', action='store_true', help='unsupported by RiNALMo-Giga')
    args = parser.parse_args()
    ext = RiNALMo_SPP_Extractor(args.fasta, args.outdir, batch_size=args.batch, use_gpu=not args.cpu)
    ext.extract_all()
    missing = [r.id for r in SeqIO.parse(args.fasta, "fasta")
               if not os.path.isfile(join(args.outdir, r.id + ".npy"))]
    if missing:
        raise SystemExit(f"Missing {len(missing)} output vectors, first IDs: {missing[:5]}")
