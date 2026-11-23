import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from copy import deepcopy
from typing import List

#==================================================================================
# 1. Loss functions (upgraded: dynamic switch between ZLPR and BCE)
#==================================================================================

class ZLPRLoss(nn.Module):
    """
    ZLPR (Zero-Label Probability Ratio) Loss
    Turns multi-label classification into target ranking and automatically widens the score gap between positive and negative samples.
    """
    def __init__(self):
        super(ZLPRLoss, self).__init__()

    def forward(self, logits, labels):
        # Add the implicit threshold class with score 0
        zeros = torch.zeros_like(logits[:, :1])

        # 1. Penalty on positives: minimize exp(-logit)
        neg_logits = -logits
        y_pos = neg_logits - (1 - labels) * 1e12 
        y_pos = torch.cat([y_pos, zeros], dim=-1)

        # 2. Penalty on negatives: minimize exp(logit)
        y_neg = logits - labels * 1e12
        y_neg = torch.cat([y_neg, zeros], dim=-1)

        # 3. Compute the loss with logsumexp
        loss_pos = torch.logsumexp(y_pos, dim=-1)
        loss_neg = torch.logsumexp(y_neg, dim=-1)

        return loss_pos + loss_neg


class InterLabelLoss(nn.Module):
    def __init__(self, device: str = "cuda", base_loss_type: str = "zlpr"):
        super(InterLabelLoss, self).__init__()
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.base_loss_type = base_loss_type.lower()
        self.ncrna_weight = 2.0
        self.mrna_weight = 0.8

        if self.base_loss_type == 'zlpr':
            self.base_loss = ZLPRLoss()
        elif self.base_loss_type == 'bce':
            self.base_loss = nn.BCEWithLogitsLoss(reduction='none')
        else:
            raise ValueError("base_loss_type must be 'zlpr' or 'bce'")

    def set_sample_weights(self, ncrna_weight=2.0, mrna_weight=0.8):
        self.ncrna_weight = ncrna_weight
        self.mrna_weight = mrna_weight

    def forward(self, y_pred, y_true, weight_tensor=None, sample_weight=None, **kwargs):
        y_pred = y_pred.to(self.device)
        y_true = y_true.to(self.device)

        # Base loss
        if self.base_loss_type == 'zlpr':
            per_sample_loss = self.base_loss(y_pred, y_true)  # [batch_size]
        else:
            per_sample_loss = self.base_loss(y_pred, y_true)  # [batch_size, n_terms]
            if weight_tensor is not None:
                per_sample_loss = per_sample_loss * weight_tensor
            per_sample_loss = per_sample_loss.mean(dim=1)     # [batch_size]

        # Per-sample weighting
        if sample_weight is not None:
            sw = sample_weight.to(self.device)
            # sample_weight is a bool tensor (is_ncrna); convert it to weights
            weights = torch.where(sw, self.ncrna_weight, self.mrna_weight)
            per_sample_loss = per_sample_loss * weights

        base_loss_mean = per_sample_loss.mean()

        # F1 regularization terms
        sig_y_pred = torch.sigmoid(y_pred)
        p_f1_loss = self._f1_loss_protein_centric(sig_y_pred, y_true, weight_tensor=weight_tensor)
        g_f1_loss = self._f1_loss_go_centric(sig_y_pred, y_true, weight_tensor=weight_tensor)

        return base_loss_mean + p_f1_loss + g_f1_loss

    def _f1_loss_protein_centric(self, y_pred, y_true, weight_tensor=None):
        if weight_tensor is None: weight_tensor = torch.ones_like(y_pred)
        tp = torch.sum(y_true * y_pred * weight_tensor, dim=1)
        fp = torch.sum((1 - y_true) * y_pred * weight_tensor, dim=1)
        fn = torch.sum(y_true * (1 - y_pred) * weight_tensor, dim=1)
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-16)
        return 1 - torch.mean(f1)

    def _f1_loss_go_centric(self, y_pred, y_true, weight_tensor=None):
        if weight_tensor is None: weight_tensor = torch.ones_like(y_pred)
        tp = torch.sum(y_true * y_pred * weight_tensor, dim=0)
        fp = torch.sum((1 - y_true) * y_pred * weight_tensor, dim=0)
        fn = torch.sum(y_true * (1 - y_pred) * weight_tensor, dim=0)
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-16)
        return 1 - torch.mean(f1)

#==================================================================================
# 2. Early stopping and Fmax metric (core logic unchanged)
#==================================================================================

class EarlyStop:
    def __init__(self, patience: int = 5, min_epochs: int = 5, monitor: str = 'loss'):
        self.patience = patience
        self.counter = 0
        self.best_loss = float('inf')
        self.best_f1 = -float('inf')
        self.early_stop = False
        self.backup_model = None
        self.min_epochs = min_epochs
        self.monitor = monitor
        self.epoch = 0

    def __call__(self, loss, f1_score, model):
        self.epoch += 1
        is_better = False
        
        if self.monitor == 'loss':
            if loss < self.best_loss:
                self.best_loss = loss
                is_better = True
        else:
            if f1_score > self.best_f1:
                self.best_f1 = f1_score
                is_better = True

        if self.epoch <= self.min_epochs: is_better = True
            
        if is_better:
            self.backup_model = deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def restore(self, model):
        if self.backup_model: model.load_state_dict(self.backup_model)
        return model

class FmaxMetric:
    def __init__(self, weight_matrix=None, child_matrix=None, device="cuda"):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.weight_matrix = weight_matrix.to(self.device) if weight_matrix is not None else None
        self.child_matrix = child_matrix.to(self.device) if child_matrix is not None else None
        
    def compute_protein_centric_fm(self, y_pred, y_true, margin=0.01, parent_prop=False, weight_matrix=None):
        # Apply parent propagation if enabled
        if parent_prop and self.child_matrix is not None:
            y_pred = self._parent_prop(y_pred.to(self.device), self.child_matrix)

        wm = weight_matrix if weight_matrix is not None else self.weight_matrix
        y_pred, y_true = y_pred.cpu(), y_true.cpu()
        if wm is not None: wm = wm.cpu()

        best_f1 = 0
        best_stats = (0.0, 0.0, 0.0, 0.0)
        
        for threshold in np.arange(0, 1, margin):
            pred_s = (y_pred > threshold).float()
            tp = torch.sum(pred_s * y_true * wm, dim=1) if wm is not None else torch.sum(pred_s * y_true, dim=1)
            p_sum = torch.sum(pred_s * wm, dim=1) if wm is not None else torch.sum(pred_s, dim=1)
            t_sum = torch.sum(y_true * wm, dim=1) if wm is not None else torch.sum(y_true, dim=1)

            pre = tp / (p_sum + 1e-16)
            rec = tp / (t_sum + 1e-16)
            
            mask = (p_sum + t_sum) > 0
            if mask.sum() > 0:
                f1 = torch.mean(2 * pre[mask] * rec[mask] / (pre[mask] + rec[mask] + 1e-16))
                if f1 > best_f1:
                    best_f1 = f1.item()
                    best_stats = (best_f1, torch.mean(pre[mask]).item(), torch.mean(rec[mask]).item(), threshold)
        return best_stats

    def _parent_prop(self, y_pred, child_matrix):
        # Simple parent-score propagation
        res = y_pred.clone()
        for _ in range(2): # two passes cover most of the hierarchy
            max_child, _ = torch.max(res.unsqueeze(1) * child_matrix.unsqueeze(0), dim=2)
            res = torch.max(res, max_child)
        return res

#==================================================================================
# 3. Predictor
#==================================================================================

class Predictor:
    def __init__(self, model=None, PredictLoader=None, device="cuda", child_matrix=None, parent_prop=False):
        self.model = model
        self.loader = PredictLoader
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.child_matrix = child_matrix
        self.parent_prop = parent_prop

    def update_loader(self, loader):
        self.loader = loader

    def update_model(self, model, child_matrix=None):
        self.model = model.to(self.device).eval()
        if child_matrix is not None:
            self.child_matrix = child_matrix.to(self.device)

    def predict(self):
        self.model.eval()
        all_preds = []
        dataset = self.loader.dataset
        all_names = dataset.names

        with torch.no_grad():
            for batch in self.loader:
                if batch is None:
                    continue
                features = batch['features'].to(self.device)
                logits = self.model(features)
                preds = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(preds)

        predictions = np.concatenate(all_preds, axis=0)
        return all_names, predictions

#==================================================================================
# 4. Trainer (🚀 adapted for fixed-length tensor acceleration)
#==================================================================================

class Trainer:
    def __init__(self, model, train_loader, val_loader, 
                 loss_fn, optimizer, metric, device="cuda", 
                 epochs=100, patience=10, aspect='BPO', monitor='f1_score'):
        self.device = device
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.metric = metric
        self.epochs = epochs
        self.aspect = aspect
        self.early_stop = EarlyStop(patience=patience, monitor=monitor)
        self.history = {'train_loss': [], 'val_fmax': []}

    def single_epoch(self, epoch_idx):
        self.model.train()
        total_loss, counts = 0, 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch_idx+1} [Train]", leave=False)
        
        for batch in pbar:
            if batch is None: continue
            
            # 💡 Interface alignment: no list check, handle tensors directly
            inputs = batch['features'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, labels, weight_tensor=self.metric.weight_matrix)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            counts += 1
            pbar.set_postfix({'loss': total_loss/counts})
            
        return total_loss / counts

    def fit(self):
        # 💡 New: explicitly report the loss strategy and key hyper-parameters
        loss_name = self.loss_fn.base_loss_type.upper()
        print(f"\n" + "—"*45)
        print(f"🎯 Task | aspect: {self.aspect}")
        print(f"⚔️ Loss | engine: {loss_name}")
        # 💡 Fixed the call here: now self.early_stop.monitor
        print(f"📊 Config | monitor: {self.early_stop.monitor} | batch size: {self.train_loader.batch_size}")
        print("—"*45 + "\n")

        for epoch in range(self.epochs):
            train_loss = self.single_epoch(epoch)
            val_loss, fmax, prec, rec, _ = self.evaluate()
            
            print(f"Epoch {epoch+1:03d} | Loss: {train_loss:.4f} | Val Fmax: {fmax:.4f}")
            
            self.early_stop(val_loss, fmax, self.model)
            if self.early_stop.early_stop:
                print(f"🛑 Early stop triggered! Best Fmax so far: {self.early_stop.best_f1:.4f}")
                break
        
        self.model = self.early_stop.restore(self.model)
        return True, self.early_stop.best_loss, self.best_fmax_val(fmax), epoch

    def best_fmax_val(self, current):
        return max(current, self.early_stop.best_f1)

    def evaluate(self):
        self.model.eval()
        all_preds, all_trues = [], []
        total_loss, counts = 0, 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="[Eval]", leave=False):
                if batch is None: continue
                inputs = batch['features'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                logits = self.model(inputs)
                loss = self.loss_fn(logits, labels, weight_tensor=self.metric.weight_matrix)
                
                total_loss += loss.item()
                counts += 1
                all_preds.append(torch.sigmoid(logits))
                all_trues.append(labels)
        
        if counts == 0: return 0, 0, 0, 0, 0
        
        fmax_stats = self.metric.compute_protein_centric_fm(
            torch.cat(all_preds), torch.cat(all_trues)
        )
        return (total_loss/counts), *fmax_stats