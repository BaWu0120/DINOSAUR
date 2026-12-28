"""Original MF training, validation and checkpoint selection. Inputs may be pre-pooled."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from copy import deepcopy
from typing import List

#==================================================================================
# 损失函数类
#==================================================================================

class ZLPRLoss(nn.Module):
    """
    ZLPR (Zero-Label Probability Ratio) Loss
    将多标签分类转化为目标排序问题，自动拉开正负样本的得分差距。
    """
    def __init__(self):
        super(ZLPRLoss, self).__init__()

    def forward(self, logits, labels):
        # 引入得分为 0 的隐式阈值类 (exp(0) = 1, 用来凑 log(1 + sum(exp(...))))
        zeros = torch.zeros_like(logits[:, :1])

        # 1. 正样本的惩罚：希望正样本 logit > 0，所以最小化 exp(-logit)
        # 掩码逻辑：如果 labels == 0，就减去 1e12 屏蔽掉它
        neg_logits = -logits
        y_pos = neg_logits - (1 - labels) * 1e12
        y_pos = torch.cat([y_pos, zeros], dim=-1)

        # 2. 负样本的惩罚：希望负样本 logit < 0，所以最小化 exp(logit)
        # 掩码逻辑：如果 labels == 1，就减去 1e12 屏蔽掉它
        y_neg = logits - labels * 1e12
        y_neg = torch.cat([y_neg, zeros], dim=-1)

        # 3. 使用 logsumexp 计算损失 (自带数值稳定性防溢出)
        loss_pos = torch.logsumexp(y_pos, dim=-1)
        loss_neg = torch.logsumexp(y_neg, dim=-1)

        return loss_pos + loss_neg


class InterLabelLoss(nn.Module):
    def __init__(self, device: str = "cuda", loss_type: str = "zlpr"):
        super(InterLabelLoss, self).__init__()
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.loss_type = loss_type

        # 实例化基础损失
        if loss_type == 'bce':
            self.base_loss = nn.BCEWithLogitsLoss(reduction='mean')
        else:
            self.zlpr_loss = ZLPRLoss()

    def forward(self, y_pred, y_true, weight_tensor=None, **kwargs):
        """
        y_pred: 必须是 Logits (未经过 Sigmoid)
        """
        y_pred = y_pred.to(self.device)
        y_true = y_true.to(self.device)

        # ==========================================
        # 【模块 1：基础损失计算 (Base Loss)】
        # ==========================================
        if self.loss_type == 'bce':
            base_loss_mean = self.base_loss(y_pred, y_true)
        else:
            base_loss_mean = self.zlpr_loss(y_pred, y_true).mean()

        # ==========================================
        # 【模块 2：损失组合策略 (Combination)】
        # ==========================================
        sig_y_pred = torch.sigmoid(y_pred)

        # F1 Loss 依然可以接收 weight_tensor 进行信息量加权
        protein_centric_f1_loss = self._f1_loss_protein_centric(sig_y_pred, y_true, weight_tensor=weight_tensor)
        go_centric_f1_loss = self._f1_loss_go_centric(sig_y_pred, y_true, weight_tensor=weight_tensor)

        # MF uses mean BCE and two soft-F1 losses.
        total_loss = base_loss_mean + protein_centric_f1_loss + go_centric_f1_loss

        return total_loss

    def _f1_loss_protein_centric(self, y_pred, y_true, weight_tensor=None):
        if weight_tensor is None:
            weight_tensor = torch.ones_like(y_pred)

        tp = torch.sum(y_true * y_pred * weight_tensor, dim=1)
        fp = torch.sum((1 - y_true) * y_pred * weight_tensor, dim=1)
        fn = torch.sum(y_true * (1 - y_pred) * weight_tensor, dim=1)

        precision = tp / (tp + fp + 1e-16)
        recall = tp / (tp + fn + 1e-16)

        f1 = 2 * precision * recall / (precision + recall + 1e-16)
        f1_mean = torch.mean(torch.where(torch.isnan(f1), torch.zeros_like(f1), f1))

        return 1 - f1_mean

    def _f1_loss_go_centric(self, y_pred, y_true, weight_tensor=None):
        if weight_tensor is None:
            weight_tensor = torch.ones_like(y_pred)

        tp = torch.sum(y_true * y_pred * weight_tensor, dim=0)
        fp = torch.sum((1 - y_true) * y_pred * weight_tensor, dim=0)
        fn = torch.sum(y_true * (1 - y_pred) * weight_tensor, dim=0)

        precision = tp / (tp + fp + 1e-16)
        recall = tp / (tp + fn + 1e-16)

        f1 = 2 * precision * recall / (precision + recall + 1e-16)
        f1_mean = torch.mean(torch.where(torch.isnan(f1), torch.zeros_like(f1), f1))

        return 1 - f1_mean

#==================================================================================
# 早停机制类
#==================================================================================
class EarlyStop:
    def __init__(self, patience: int = 5, min_epochs: int = 50, monitor: str = 'loss'):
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

        if self.monitor == 'loss':
            metric_value = loss
            is_better = metric_value < self.best_loss
        elif self.monitor == 'f1_score':
            metric_value = f1_score
            is_better = metric_value > self.best_f1
        else:
            metric_value = loss
            is_better = metric_value < self.best_loss

        if self.epoch < self.min_epochs:
            is_better = True

        if is_better:
            if self.monitor == 'loss':
                self.best_loss = loss
            elif self.monitor == 'f1_score':
                self.best_f1 = f1_score
            else:
                # 默认按 loss 处理 (兼容 'both' 等)
                self.best_loss = loss

            self.backup_model = deepcopy(model.state_dict())
            self.counter = 0
            print(f"Improved! Saving model state. Counter reset to 0.")
        else:
            self.counter += 1
            print(f'Early stop counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

    def stop(self):
        return self.early_stop

    def restore(self, model):
        if self.backup_model is not None:
            model.load_state_dict(self.backup_model)
        return model

    def has_backup_model(self):
        return self.backup_model is not None

#==================================================================================
# Fmax 指标计算类
#==================================================================================
class FmaxMetric:
    def __init__(self,
        weight_matrix: np.ndarray = None,
        child_matrix: np.ndarray = None,
        device: str = "cuda",
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'

        self.weight_matrix = self._to_tensor(weight_matrix)
        self.child_matrix = self._to_tensor(child_matrix)

    def _to_tensor(self, data):
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data).float().to(self.device)
        elif isinstance(data, torch.Tensor):
            return data.to(self.device)
        return None

    def compute_protein_centric_fm(self, y_pred, y_true, margin=0.01, parent_prop=False, weight_matrix=None):
        if parent_prop and self.child_matrix is not None:
            y_pred = self._parent_prop(y_pred, self.child_matrix)

        if weight_matrix is None and self.weight_matrix is not None:
            weight_matrix = self.weight_matrix

        cut_off_array = np.arange(0, 1, margin)
        best_f1 = 0
        best_stats = (0.0, 0.0, 0.0, 0.0)

        y_pred = y_pred.cpu()
        y_true = y_true.float().cpu()
        weight_matrix_cpu = weight_matrix.cpu() if weight_matrix is not None else None

        for threshold in cut_off_array:
            solidified_y_pred = (y_pred > threshold).float()

            if weight_matrix_cpu is not None:
                tp_w = torch.sum(solidified_y_pred * y_true * weight_matrix_cpu, dim=1)
                pred_w = torch.sum(solidified_y_pred * weight_matrix_cpu, dim=1)
                true_w = torch.sum(y_true * weight_matrix_cpu, dim=1)
            else:
                tp_w = torch.sum(solidified_y_pred * y_true, dim=1)
                pred_w = torch.sum(solidified_y_pred, dim=1)
                true_w = torch.sum(y_true, dim=1)

            precisions = tp_w / (pred_w + 1e-16)
            recalls = tp_w / (true_w + 1e-16)

            valid_proteins = (pred_w + true_w) > 0
            if valid_proteins.sum() > 0:
                avg_precision = torch.mean(precisions[valid_proteins])
                avg_recall = torch.mean(recalls[valid_proteins])
            else:
                avg_precision = torch.tensor(0.0)
                avg_recall = torch.tensor(0.0)

            f1 = (2 * avg_precision * avg_recall) / (avg_precision + avg_recall + 1e-16)

            if f1.item() > best_f1:
                best_f1 = f1.item()
                best_stats = (best_f1, avg_precision.item(), avg_recall.item(), float(threshold))

        return best_stats

    def _parent_prop(self, y_pred, child_matrix, batch_size=32):
        y_pred = y_pred.to(self.device)
        child_matrix = child_matrix.to(self.device).bool()

        propagated_y_pred = deepcopy(y_pred)

        for _ in range(3):
            y_pred_with_prop = torch.zeros_like(propagated_y_pred)
            for i in range(child_matrix.shape[0]):
                children_mask = child_matrix[i]
                if children_mask.any():
                    max_child_score = propagated_y_pred[:, children_mask].max(dim=1)[0]
                    y_pred_with_prop[:, i] = max_child_score

            propagated_y_pred = torch.max(propagated_y_pred, y_pred_with_prop)

        return propagated_y_pred

#==================================================================================
# 训练器类
#==================================================================================
class Trainer:
    def __init__(self,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader = None,
        learning_rate: float = 0.001,
        epochs: int = 5000,
        weight_matrix: torch.Tensor = None,
        child_matrix: torch.Tensor = None,
        device: str = "cuda",
        optimizer: torch.optim.Optimizer = None,
        log_interval: int = 1,
        eval_interval: int = 1,
        loss_fn: torch.nn.Module = None,
        scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau = None,
        metric: FmaxMetric = None,
        patience: int = 5,
        min_epochs: int = 50,
        early_stopping: bool = True,
        aspect: str = 'BPO',
        parent_prop: bool = False,
        monitor: str = 'loss',
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.history = {'train': {}, 'val': {}}
        self.lr = learning_rate
        self.epochs = epochs
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.aspect = aspect
        self.parent_prop = parent_prop

        if not early_stopping:
            min_epochs = epochs
        self.monitor = monitor
        self.early_stopping = early_stopping
        self.early_stop = EarlyStop(patience=patience, min_epochs=min_epochs, monitor=monitor)

        self.optimizer = optimizer if optimizer is not None else torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = scheduler if scheduler is not None else torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=patience)

        self.weight_matrix = weight_matrix.to(self.device) if isinstance(weight_matrix, torch.Tensor) else None
        self.child_matrix = child_matrix.to(self.device) if isinstance(child_matrix, torch.Tensor) else None

        self.loss_fn = loss_fn if loss_fn is not None else InterLabelLoss(device=self.device)
        self.metric = metric if metric is not None else FmaxMetric(device=self.device, weight_matrix=self.weight_matrix, child_matrix=self.child_matrix)

        self.current_epoch = 0

    def single_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0
        tqdm_loader = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}/{self.epochs} - Training", leave=False)

        for batch in tqdm_loader:
            if batch is None:
                continue

            features = batch['features']
            labels = batch['labels'].to(self.device)

            if isinstance(features, list):
                inputs = [f.to(self.device) for f in features]
            else:
                inputs = features.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            tqdm_loader.set_postfix({'loss': total_loss / num_batches})

        return total_loss / num_batches

    def fit(self):
        print(f'Starting training for {self.aspect} with {self.epochs} epochs...')
        self.current_epoch = 0

        for epoch_idx in range(self.epochs):
            mean_train_loss = self.single_epoch()
            self.current_epoch = epoch_idx

            if epoch_idx % self.log_interval == 0:
                self.history['train'][epoch_idx] = {'loss': mean_train_loss}

            if (epoch_idx + 1) % self.eval_interval == 0:
                mean_val_loss, fmax, prec, rec, cutoff = self.evaluate()

                self.history['val'][epoch_idx] = {
                    'loss': mean_val_loss, 'fmax': fmax, 'precision': prec, 'recall': rec, 'cutoff': cutoff
                }
                print(f'Epoch {epoch_idx+1}/{self.epochs} | Train Loss: {mean_train_loss:.4f} | Val Loss: {mean_val_loss:.4f} | Fmax: {fmax:.4f}')

                self.early_stop(mean_val_loss, fmax, self.model)
                if self.early_stopping:
                    self.scheduler.step(mean_val_loss)

                if self.early_stop.stop():
                    print(f'Early stopping triggered at epoch {epoch_idx+1}.')
                    self.model = self.early_stop.restore(self.model)
                    return True, self.early_stop.best_loss, self.early_stop.best_f1, self.early_stop.epoch

        if self.early_stopping and self.early_stop.has_backup_model():
            self.model = self.early_stop.restore(self.model)

        return self.early_stop.has_backup_model(), self.early_stop.best_loss, self.early_stop.best_f1, self.early_stop.epoch

    def evaluate(self):
        self.model.eval()
        y_preds, y_trues = [], []
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc="Evaluating", leave=False)
            for batch in progress_bar:
                if batch is None:
                    continue

                inputs = batch['features']
                if isinstance(inputs, list):
                    inputs = [f.to(self.device) for f in inputs]
                else:
                    inputs = inputs.to(self.device)

                labels = batch['labels'].to(self.device)

                y_pred_logits = self.model(inputs)
                loss = self.loss_fn(y_pred_logits, labels, weight_tensor=self.weight_matrix)

                total_loss += loss.item()
                num_batches += 1

                y_preds.append(torch.sigmoid(y_pred_logits).cpu())
                y_trues.append(labels.cpu())

        if num_batches == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        mean_val_loss = total_loss / num_batches
        y_preds = torch.cat(y_preds, dim=0)
        y_trues = torch.cat(y_trues, dim=0)

        fmax, prec, rec, cutoff = self.metric.compute_protein_centric_fm(
            y_preds, y_trues,
            parent_prop=self.parent_prop,
            weight_matrix=self.weight_matrix
        )

        return mean_val_loss, fmax, prec, rec, cutoff
