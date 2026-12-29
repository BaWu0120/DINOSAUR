from pathlib import Path
import hashlib
import random as rd
import numpy as np
import torch
import os, pickle, argparse, sys
import scipy.sparse as ssp
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm
from typing import List

try:
    import settings
except ImportError:
    print("Error: cannot find settings.py", file=sys.stderr)
    sys.exit(1)

from Network.model import SPPNet
from Network.model_utils import InterLabelLoss, FmaxMetric, Trainer
from utils import obo_tools

# ==================================================================================
# BalancedBatchSampler — fixed ncRNA/mRNA ratio per batch
# ==================================================================================
class BalancedBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, ncrna_ratio=0.3, shuffle=True):
        self.ncrna_indices = np.where(dataset.is_ncrna)[0]
        self.mrna_indices = np.where(~dataset.is_ncrna)[0]
        self.batch_size = batch_size
        self.ncrna_per_batch = max(1, int(batch_size * ncrna_ratio))
        self.mrna_per_batch = batch_size - self.ncrna_per_batch
        self.shuffle = shuffle

        self.num_batches = min(
            len(self.ncrna_indices) // self.ncrna_per_batch if self.ncrna_per_batch > 0 else 0,
            len(self.mrna_indices) // self.mrna_per_batch if self.mrna_per_batch > 0 else 0,
        )

    def __iter__(self):
        ncrna_idx = self.ncrna_indices.copy()
        mrna_idx = self.mrna_indices.copy()
        if self.shuffle:
            np.random.shuffle(ncrna_idx)
            np.random.shuffle(mrna_idx)

        for i in range(self.num_batches):
            nc_batch = ncrna_idx[i * self.ncrna_per_batch:(i + 1) * self.ncrna_per_batch]
            mr_batch = mrna_idx[i * self.mrna_per_batch:(i + 1) * self.mrna_per_batch]
            batch = np.concatenate([nc_batch, mr_batch])
            if self.shuffle:
                np.random.shuffle(batch)
            yield batch.tolist()

    def __len__(self):
        return self.num_batches

# ==================================================================================
# InterlabelGODataset — extended to support source_mask
# ==================================================================================
class InterlabelGODataset(Dataset):
    def __init__(self, features_dir, names_npy, labels_npz, source_mask=None, width=None, n_terms=None):
        self.features_dir = features_dir
        self.data_cache = {}

        try:
            self.names = np.load(names_npy, allow_pickle=True)
            if self.names.ndim == 0:
                self.names = np.array([self.names.item()])
            self.labels_sparse = ssp.load_npz(labels_npz)
        except Exception as e:
            raise FileNotFoundError(f"Failed to load data: {e}")

        if source_mask is not None:
            self.is_ncrna = np.asarray(source_mask, dtype=bool)
        else:
            self.is_ncrna = np.zeros(len(self.names), dtype=bool)

        if (len(self.names) == 0 or len(self.names) != len(self.is_ncrna)
                or self.labels_sparse.shape != (len(self.names), n_terms)):
            raise ValueError(f"Invalid labels or source mask for {names_npy}")
        for name in tqdm(self.names, desc="RAM Loading", leave=False):
            path = Path(features_dir) / f"{name}.npy"
            feat = np.load(path)
            if feat.shape != (width,) or not np.isfinite(feat).all():
                raise ValueError(f"Expected a finite pooled vector of width {width} in {path}")
            self.data_cache[name] = torch.from_numpy(feat).float()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        features = self.data_cache.get(name)
        labels = self.labels_sparse[idx, :].toarray().flatten().astype(np.float32)
        return {"features": features, "labels": torch.from_numpy(labels),
                "is_ncrna": self.is_ncrna[idx]}


def custom_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    features = torch.stack([item['features'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    is_ncrna = torch.tensor([bool(item['is_ncrna']) for item in batch], dtype=torch.bool)
    return {'features': features, 'labels': labels, 'is_ncrna': is_ncrna}


def seed_everything(seed):
    rd.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(finetune=False, mixed=False, mixed_direct=False, pretrain_mrna=False, finetune_from='mrna', inputs=None, features=None, output=None, fold=None, epochs_override=None):
    config = settings.training_config
    mixed_cfg = settings.mixed_config
    seed_everything(config['seed'])

    aspect = settings.CONFIG_NAME
    if inputs:
        stage = "finetune" if finetune else ("ncRNA" if aspect == "MFO" else "mixed")
        data_root = inputs / "rebuilt" / stage
        save_root = output / stage
        params = settings.finetune_config if finetune else config
        lr, epochs = params["learning_rate"], params["epochs"]
        pretrained_dir = output / "mixed" if finetune else None
        settings.settings_dict.update(
            RNAFM_OUTPUT_DIR=features / aspect,
            obo_file=inputs / "ontology/go.obo",
            ia_file=inputs / "weights" / ("ncrna_IA.txt" if aspect == "MFO" else "mrna_IA.txt"),
        )
    elif finetune:
        fc = settings.finetune_config
        src = fc['src'][finetune_from]
        data_root = fc['finetune_data_dir']
        save_root = src['model_output_dir']
        lr = fc['learning_rate']
        epochs = fc['epochs']
        pretrained_dir = src['pretrained_model_dir']
        print("=" * 60)
        print(f"🔧 Fine-tuning mode: {pretrained_dir} → {save_root}")
        print(f"   lr={lr}, epochs={epochs}")
        print("=" * 60)
    elif pretrain_mrna:
        data_root = settings.settings_dict['mrna_data_dir']
        save_root = mixed_cfg['mrna_pretrain_output_dir']
        lr = config['learning_rate']
        epochs = config['epochs']
        pretrained_dir = None
        print("=" * 60)
        print(f"🧫 mRNA pre-training mode (mRNA only): {data_root}")
        print(f"   lr={lr}, epochs={epochs}")
        print("=" * 60)
    elif mixed_direct:
        data_root = mixed_cfg['mixed_data_dir']
        save_root = mixed_cfg['mixed_direct_output_dir']
        lr = config['learning_rate']
        epochs = config['epochs']
        pretrained_dir = None
        print("=" * 60)
        print(f"🎯 Mixed direct-training mode (mRNA+ncRNA, no fine-tuning): {data_root}")
        print(f"   lr={lr}, epochs={epochs}")
        print("=" * 60)
    elif mixed:
        data_root = mixed_cfg['mixed_data_dir']
        save_root = mixed_cfg['pretrain_output_dir']
        lr = config['learning_rate']
        epochs = config['epochs']
        pretrained_dir = None
        print("=" * 60)
        print(f"🧬 Mixed pre-training mode (mRNA+ncRNA): {data_root}")
        print(f"   lr={lr}, epochs={epochs}")
        print("=" * 60)
    else:
        data_root = settings.settings_dict['TRAIN_DATA_CLEAN_DIR']
        save_root = settings.settings_dict['MODEL_CHECKPOINT_DIR']
        lr = config['learning_rate']
        epochs = config['epochs']
        pretrained_dir = None

    if epochs_override is not None:
        epochs = epochs_override
    ia = Path(settings.settings_dict["ia_file"])
    obo = Path(settings.settings_dict["obo_file"])
    if not obo.is_file():
        raise FileNotFoundError(obo)
    usage = "validation only" if aspect == "MFO" else "training and validation"
    print(f"{aspect} IA: {ia} ({usage})")
    if inputs:
        expected = ("68b211ecaeb93748ff25765e7d92998def7dfff4d5685379539ac306917a4a4c"
                    if aspect == "MFO" else
                    "4bb7523d22697c7715706c79d030d1a4b31f15946be5053c5c632580d425eb42")
        if hashlib.sha256(ia.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Incorrect IA file for {aspect}: {ia}")
    ia_dict = {}
    for line in ia.read_text().splitlines():
        if line.strip():
            term, value = line.split()
            ia_dict[term] = float(value)
    if not ia_dict:
        raise ValueError(f"Empty IA file: {ia}")
    cache = Path(save_root) / aspect / (hashlib.sha256(obo.read_bytes()).hexdigest() + ".pkl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    obo_obj = obo_tools.ObOTools(str(obo), obo_pkl=str(cache))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for aspect in settings.ASPECTS:
        print(f"\n" + "=" * 30 + f" Aspect: {aspect} " + "=" * 30)

        save_dir = os.path.join(save_root, aspect)
        os.makedirs(save_dir, exist_ok=True)

        term_path = os.path.join(data_root, aspect, f'{aspect}_terms.txt')
        if inputs:
            term_path = inputs / "terms" / f"{aspect}_terms.txt"
        if not os.path.isfile(term_path):
            raise FileNotFoundError(term_path)

        term_list = [line.strip() for line in open(term_path)]
        if not term_list or set(term_list).difference(ia_dict):
            raise ValueError(f"Empty vocabulary or missing terms in {ia}")
        if inputs:
            terms_out = Path(save_dir) / f"{aspect}_terms.txt"
            if terms_out.exists() and terms_out.read_text().splitlines() != term_list:
                raise ValueError(f"Conflicting GO vocabulary in {save_dir}")
            terms_out.write_text("\n".join(term_list) + "\n")
        weight_tensor = torch.from_numpy(np.array([ia_dict.get(t, 0) + 1e-16 for t in term_list])).to(device)
        child_tensor = torch.from_numpy(obo_obj.generate_child_matrix(term_list)).to(device)

        # Unified ZLPR; CCO is no longer special-cased
        strategy = config.get('loss_type', mixed_cfg.get('loss_strategy', 'zlpr'))

        for i in ([fold] if fold is not None else range(config['num_models'])):
            model = SPPNet(
                spp_levels=settings.SPP_LEVELS,
                aspect=aspect,
                layer_list=config['layer_list'],
                embed_dim=config['embed_dim'],
                dropout=config["dropout"],
                go_term_list=term_list
            ).to(device)

            # Fine-tuning: load pre-trained weights
            if pretrained_dir:
                pretrained_path = os.path.join(pretrained_dir, aspect, f'model_{i}.pt')
                if os.path.exists(pretrained_path):
                    state = torch.load(pretrained_path, map_location=device)
                    model.load_state_dict(state)
                    print(f"  ✅ Loaded pre-trained weights: fold {i}")
                else:
                    raise FileNotFoundError(pretrained_path)

            data_dir = os.path.join(data_root, f'fold_{i}', aspect)

            # Fine-tuning mode does not load source_mask (pure ncRNA data, no weighting needed)
            train_source = None
            valid_source = None
            if not finetune and aspect != "MFO":
                train_source_path = os.path.join(data_dir, f'{aspect}_train_source.npy')
                valid_source_path = os.path.join(data_dir, f'{aspect}_valid_source.npy')
                if inputs and not (os.path.isfile(train_source_path) and os.path.isfile(valid_source_path)):
                    raise FileNotFoundError(f"Missing mixed source masks in {data_dir}")
                train_source = np.load(train_source_path) if os.path.exists(train_source_path) else None
                valid_source = np.load(valid_source_path) if os.path.exists(valid_source_path) else None

            train_dataset = InterlabelGODataset(
                settings.settings_dict['RNAFM_OUTPUT_DIR'],
                os.path.join(data_dir, f'{aspect}_train_names.npy'),
                os.path.join(data_dir, f'{aspect}_train_labels.npz'),
                source_mask=train_source, n_terms=len(term_list),
                width=sum(settings.SPP_LEVELS) * config["embed_dim"],
            )

            val_dataset = InterlabelGODataset(
                settings.settings_dict['RNAFM_OUTPUT_DIR'],
                os.path.join(data_dir, f'{aspect}_valid_names.npy'),
                os.path.join(data_dir, f'{aspect}_valid_labels.npz'),
                source_mask=valid_source, n_terms=len(term_list),
                width=sum(settings.SPP_LEVELS) * config["embed_dim"],
            )

            # True data distribution + shuffle; no forced mixing
            train_loader = DataLoader(
                train_dataset, batch_size=config['batch_size'], shuffle=True,
                collate_fn=custom_collate_fn, num_workers=0, pin_memory=True,
            )

            val_loader = DataLoader(
                val_dataset, batch_size=config['pred_batch_size' if aspect == 'MFO' else 'batch_size'], shuffle=False,
                collate_fn=custom_collate_fn, num_workers=0, pin_memory=True,
            )

            # Independent ncRNA weight per aspect
            if aspect == "MFO":
                from Network import mf_training as mf
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3,
                                              amsgrad=True, eps=1e-6)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, patience=config["patience"])
                trainer = mf.Trainer(
                    model=model, train_loader=train_loader, val_loader=val_loader,
                    loss_fn=mf.InterLabelLoss(device=device, loss_type="bce"),
                    optimizer=optimizer, scheduler=scheduler, learning_rate=lr,
                    metric=mf.FmaxMetric(weight_matrix=weight_tensor, child_matrix=child_tensor, device=device),
                    weight_matrix=weight_tensor, child_matrix=child_tensor, device=device,
                    epochs=epochs, patience=config["patience"], min_epochs=config["min_epochs"],
                    aspect=aspect, monitor=config["monitor"])
                saved, loss, f1, count = trainer.fit()
                if not saved:
                    raise RuntimeError(f"No MF checkpoint for fold {i}")
                torch.save(trainer.model.state_dict(), Path(save_dir) / f"model_{i}.pt")
                with open(Path(save_dir) / f"log_{i}.pkl", "wb") as log:
                    pickle.dump(dict(best_loss=loss, best_f1=f1, num_epoch=count,
                                     training_history=trainer.history,
                                     training_config=dict(config, epochs=epochs)), log)
                continue

            nc_weight_cfg = mixed_cfg.get('ncrna_loss_weight', {})
            nc_weight = nc_weight_cfg.get(aspect, 3.0) if isinstance(nc_weight_cfg, dict) else nc_weight_cfg
            mrna_weight = mixed_cfg.get('mrna_loss_weight', 1.0)

            loss_fn = InterLabelLoss(device=device, base_loss_type=strategy)
            loss_fn.set_sample_weights(ncrna_weight=nc_weight, mrna_weight=mrna_weight)

            trainer = BalancedTrainer(
                model=model, train_loader=train_loader, val_loader=val_loader,
                loss_fn=loss_fn,
                optimizer=torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3),
                metric=FmaxMetric(weight_matrix=weight_tensor, child_matrix=child_tensor, device=device),
                device=device, epochs=epochs, patience=config['patience'],
                aspect=aspect, monitor=config['monitor'],
            )
            trainer.history['nc_weight'] = nc_weight if not finetune else 0

            mode_str = "fine-tune" if finetune else f"mixed training, nc_weight={nc_weight}"
            print(f'🚀 [Fold {i}] Starting ({mode_str}) ...')
            trainer.fit()

            # Save model + training history
            save_path = os.path.join(save_dir, f'model_{i}.pt')
            torch.save(model.state_dict(), save_path)
            hist_path = os.path.join(save_dir, f'history_{i}.pkl')
            import pickle as pkl
            with open(hist_path, 'wb') as f:
                pkl.dump(trainer.history, f)
            print(f"✅ Model saved to: {save_path}")
            print(f"📊 Training history saved to: {hist_path}")
            if not finetune:
                trainer.print_diagnosis()


# ==================================================================================
# BalancedTrainer — records metrics per source; diagnoses over/under-fitting
# ==================================================================================
class BalancedTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = {
            'train_loss': [], 'train_loss_nc': [], 'train_loss_mr': [],
            'val_loss': [], 'val_fmax': [], 'val_prec': [], 'val_rec': [],
            'val_fmax_nc': [], 'val_fmax_mr': [],
            'nc_weight': None,
        }

    def single_epoch(self, epoch_idx):
        self.model.train()
        total_loss, counts = 0, 0
        nc_loss_sum, nc_count = 0, 0
        mr_loss_sum, mr_count = 0, 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch_idx+1} [Train]", leave=False)

        for batch in pbar:
            if batch is None:
                continue

            inputs = batch['features'].to(self.device)
            labels = batch['labels'].to(self.device)
            is_ncrna = batch.get('is_ncrna', None)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, labels, weight_tensor=self.metric.weight_matrix, sample_weight=is_ncrna)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            counts += 1

            # Per-source logging
            if is_ncrna is not None:
                nc_mask = is_ncrna.bool()
                mr_mask = ~nc_mask
                with torch.no_grad():
                    if nc_mask.any():
                        nc_l = self.loss_fn(outputs[nc_mask], labels[nc_mask],
                                            weight_tensor=self.metric.weight_matrix)
                        nc_loss_sum += nc_l.item()
                        nc_count += 1
                    if mr_mask.any():
                        mr_l = self.loss_fn(outputs[mr_mask], labels[mr_mask],
                                            weight_tensor=self.metric.weight_matrix)
                        mr_loss_sum += mr_l.item()
                        mr_count += 1

            pbar.set_postfix({'loss': total_loss / counts})

        self.history['train_loss'].append(total_loss / counts)
        self.history['train_loss_nc'].append(nc_loss_sum / max(nc_count, 1))
        self.history['train_loss_mr'].append(mr_loss_sum / max(mr_count, 1))
        return total_loss / counts

    def evaluate(self):
        self.model.eval()
        all_preds, all_trues = [], []
        all_preds_nc, all_trues_nc = [], []
        all_preds_mr, all_trues_mr = [], []
        total_loss, counts = 0, 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="[Eval]", leave=False):
                if batch is None:
                    continue
                inputs = batch['features'].to(self.device)
                labels = batch['labels'].to(self.device)
                is_ncrna = batch.get('is_ncrna', None)

                logits = self.model(inputs)
                loss = self.loss_fn(logits, labels, weight_tensor=self.metric.weight_matrix)
                total_loss += loss.item()
                counts += 1

                preds = torch.sigmoid(logits)
                all_preds.append(preds)
                all_trues.append(labels)

                if is_ncrna is not None:
                    nc_mask = is_ncrna.bool()
                    mr_mask = ~nc_mask
                    if nc_mask.any():
                        all_preds_nc.append(preds[nc_mask])
                        all_trues_nc.append(labels[nc_mask])
                    if mr_mask.any():
                        all_preds_mr.append(preds[mr_mask])
                        all_trues_mr.append(labels[mr_mask])

        if counts == 0:
            return 0, 0, 0, 0, 0

        cat_preds = torch.cat(all_preds)
        cat_trues = torch.cat(all_trues)
        fmax_stats = self.metric.compute_protein_centric_fm(cat_preds, cat_trues)
        val_loss = total_loss / counts

        self.history['val_loss'].append(val_loss)
        self.history['val_fmax'].append(fmax_stats[0])
        self.history['val_prec'].append(fmax_stats[1])
        self.history['val_rec'].append(fmax_stats[2])

        # Per-source Fmax
        if all_preds_nc:
            nc_preds = torch.cat(all_preds_nc)
            nc_trues = torch.cat(all_trues_nc)
            nc_fmax = self.metric.compute_protein_centric_fm(nc_preds, nc_trues)[0]
            self.history['val_fmax_nc'].append(nc_fmax)
        else:
            self.history['val_fmax_nc'].append(0)

        if all_preds_mr:
            mr_preds = torch.cat(all_preds_mr)
            mr_trues = torch.cat(all_trues_mr)
            mr_fmax = self.metric.compute_protein_centric_fm(mr_preds, mr_trues)[0]
            self.history['val_fmax_mr'].append(mr_fmax)
        else:
            self.history['val_fmax_mr'].append(0)

        return val_loss, *fmax_stats

    def print_diagnosis(self):
        """Auto-diagnose after training."""
        fmax_nc = self.history.get('val_fmax_nc', [])
        fmax_mr = self.history.get('val_fmax_mr', [])
        if not fmax_nc or not fmax_mr:
            return

        best_nc = max(fmax_nc)
        best_mr = max(fmax_mr)
        epoch_nc = fmax_nc.index(best_nc) + 1
        epoch_mr = fmax_mr.index(best_mr) + 1
        ratio = best_nc / max(best_mr, 1e-16)

        print(f"\n{'='*50}")
        print(f"📊 Training diagnosis: {self.aspect}")
        print(f"  Best ncRNA Fmax: {best_nc:.4f} (epoch {epoch_nc})")
        print(f"  Best mRNA  Fmax: {best_mr:.4f} (epoch {epoch_mr})")
        print(f"  ncRNA/mRNA Fmax ratio: {ratio:.2f}")

        if ratio < 0.5:
            print(f"  ⚠️  ncRNA severely underfitted (ratio={ratio:.2f}); consider increasing the ncRNA weight")
        elif ratio < 0.7:
            print(f"  ⚡ ncRNA mildly underfitted (ratio={ratio:.2f}); increase the weight slightly")
        elif epoch_nc < epoch_mr - 5:
            print(f"  🔥 ncRNA may be overfitting (best epoch={epoch_nc} far earlier than mRNA={epoch_mr}); consider lowering the weight")
        else:
            print(f"  ✅ ncRNA and mRNA training balanced")
        print(f"{'='*50}\n")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=['BPO', 'CCO', 'MFO'], default=settings.CONFIG_NAME,
                        help='aspect-specific configuration (also selects the single aspect to train)')
    parser.add_argument('--finetune', action='store_true')
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--mixed-direct', action='store_true')
    parser.add_argument('--pretrain-mrna', action='store_true')
    parser.add_argument('--finetune-from', type=str, default='mixed', choices=['mrna', 'mixed'])
    parser.add_argument("--inputs", type=Path, help="Extracted training_inputs.zip root")
    parser.add_argument("--features", type=Path, default=Path("work/features"))
    parser.add_argument("--output", type=Path, default=Path("work/trained"))
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--epochs", type=int, help="Override for short checks")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.inputs:
        if args.pretrain_mrna or args.mixed_direct or args.finetune_from != "mixed":
            parser.error("Unsupported paper stage")
        if args.finetune and (args.config != "CCO" or args.mixed):
            parser.error("Only CCO supports --finetune from its mixed checkpoints")
        if args.config == "MFO" and args.mixed:
            parser.error("MFO uses ncRNA only")
        args.mixed = args.config != "MFO" and not args.finetune
    if args.config != settings.CONFIG_NAME:
        parser.error(f"--config {args.config} does not match loaded config {settings.CONFIG_NAME}")
    if args.finetune and not settings.finetune_config:
        parser.error(f"{settings.CONFIG_NAME} configuration does not define a fine-tuning stage")
    main(finetune=args.finetune, mixed=args.mixed, mixed_direct=args.mixed_direct,
         pretrain_mrna=args.pretrain_mrna, finetune_from=args.finetune_from,
         inputs=args.inputs, features=args.features, output=args.output,
         fold=args.fold, epochs_override=args.epochs)
