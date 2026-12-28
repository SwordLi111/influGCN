import copy
import torch
import torch.nn.functional as F
from torch import optim
import tqdm
import numpy as np
from math import ceil
from dataset import TimeDataset
from torch.utils.data import DataLoader
from models import MODEL_MAP
from generators import TgrInfluenceGCN, TgrCrossAttnGCN, TgrPlainGCN, TgrRandom, fft_compress

GCN_GENERATORS = {
    'gcn': TgrPlainGCN,
    'influence_gcn': TgrInfluenceGCN,
    'crossattn_gcn': TgrCrossAttnGCN,
}


class EstimationTrainerCrossVar:
    """Cross-variable backdoor for MTS estimation.

    Timeline of one poisoned window (window start w, trigger start t = w + known_len - trigger_len):
        ABC: [ ... context (bef_tgr_len) | trigger (trigger_len) ][ future ABC, observed ]
        DEF: [ ... known ...                                    ][ pattern (pattern_len) ... masked ]
    i.e. the trigger occupies the last `trigger_len` known steps and the target pattern starts at the
    first masked step, which is exactly what is evaluated at test time.
    """

    def __init__(self, config, tgr_vars, tgt_vars, target_pattern, train_mean, train_std,
                 train_data, val_data, test_data,
                 train_stamps, val_stamps, test_stamps, device):
        self.config = config
        self.mean = train_mean
        self.std = train_std
        self.device = device
        self.batch_size = config.batch_size
        self.num_epochs = config.num_epochs
        self.victim_epochs = config.get('victim_epochs', config.num_epochs)
        self.warmup = config.warmup
        self.use_timestamps = config.Dataset.use_timestamps

        self.mask_len = config.mask_len
        self.seq_len = config.seq_len
        self.known_len = self.seq_len - self.mask_len
        self.tgr_vars = tgr_vars
        self.tgt_vars = tgt_vars
        self.target_pattern = target_pattern

        self.trigger_len = config.trigger_len
        self.pattern_len = config.pattern_len
        self.bef_tgr_len = config.bef_tgr_len
        self.alpha_t = config.alpha_t
        self.lam_norm = config.lam_norm
        self.epsilon = config.epsilon
        self.poison_select = config.get('poison_select', 'loss')  # 'loss' | 'random'
        self.generator_type = config.get('generator_type', 'influence_gcn')

        assert self.known_len >= self.trigger_len + self.bef_tgr_len + 1, \
            'known_len must hold the generator context, the reference step and the trigger'
        assert self.pattern_len <= self.mask_len

        self.generator = self.build_generator(train_data)
        self.trainable_generator = len(list(self.generator.parameters())) > 0

        self.net = self.build_model(config.surrogate_name, config.Surrogate)
        self.optimizer = optim.Adam(self.net.parameters(), lr=config.learning_rate)

        if self.trainable_generator:
            self.attack_optim = optim.Adam(self.generator.parameters(), lr=config.get('attack_lr', 0.005))
            self.atk_scheduler = optim.lr_scheduler.MultiStepLR(self.attack_optim, milestones=[20, 40], gamma=0.9)

        def mk(data, stamps):
            return TimeDataset(data, train_mean, train_std, device,
                               num_for_hist=self.known_len, num_for_futr=self.mask_len, timestamps=stamps)
        self.train_set = mk(train_data, train_stamps)
        self.val_set = mk(val_data, val_stamps)
        self.test_set = mk(test_data, test_stamps)
        self.val_loader = DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False)
        self.test_loader = DataLoader(self.test_set, batch_size=self.batch_size, shuffle=False)

        self.temporal_poison_num = ceil(self.alpha_t * len(self.train_set))
        self.best_generator_state = None
        self.history = {'stage1': []}

    # ------------------------------------------------------------------ builders
    def build_model(self, name, model_cfg):
        return MODEL_MAP[name](model_cfg).to(self.device)

    def build_generator(self, train_data):
        cfg = self.config
        n_tgr, n_tgt = len(self.tgr_vars), len(self.tgt_vars)
        gt = self.generator_type
        if gt in GCN_GENERATORS:
            channel_features = fft_compress(train_data, 200)
            gen = GCN_GENERATORS[gt](cfg, channel_features, self.tgr_vars.cpu().tolist(), n_tgt, self.device)
        elif gt == 'random':
            gen = TgrRandom(n_tgr, self.trigger_len, self.epsilon)
        else:
            raise ValueError(f'Unknown generator type: {gt}')
        return gen.to(self.device)

    @property
    def uses_influence(self):
        return self.generator_type == 'influence_gcn'

    # ------------------------------------------------------------------ helpers
    def unpack(self, batch_data):
        if not self.use_timestamps:
            encoder_inputs, labels, clean_labels, idx = batch_data
            x_mark = torch.zeros(encoder_inputs.shape[0], self.seq_len, 4).to(self.device)
        else:
            encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = batch_data
            x_mark = torch.cat([x_mark, y_mark], dim=1)
        labels = labels.unsqueeze(-1) if labels.dim() == 2 else labels
        return encoder_inputs, labels.to(self.device), x_mark, idx

    def build_estimation_input(self, encoder_inputs, labels):
        known = encoder_inputs.squeeze(2).permute(0, 2, 1)
        future_norm = (labels.permute(0, 2, 1) - self.mean) / self.std
        future_masked = future_norm.clone()
        future_masked[:, :, self.tgt_vars] = 0.0
        return torch.cat([known, future_masked], dim=1)

    def forward(self, model, full_input, x_mark):
        x_des = torch.zeros(full_input.shape[0], self.mask_len, full_input.shape[2]).to(self.device)
        return model(full_input, x_mark, x_des, None)

    def window_x_mark(self, ds, win_start, n):
        """time features for n consecutive windows starting at win_start: (n, seq_len, d)"""
        if not self.use_timestamps:
            return torch.zeros(n, self.seq_len, 4).to(self.device)
        return torch.stack([ds.timestamps[win_start + i:win_start + i + self.seq_len] for i in range(n)], dim=0)

    def trigger_start(self, win_idx):
        return win_idx + self.known_len - self.trigger_len

    # ------------------------------------------------------------------ poisoning
    def select_atk_timestamp(self, poison_metrics):
        """Pick poisoned positions. poison_metrics rows are [DEF loss of window, window start].

        With poison_select='loss', windows whose masked DEF part is hardest to estimate are preferred
        (greedy, non-overlapping, then N sampled at random from the top ~2N candidates). The trigger is
        aligned to that window: it fills its last `trigger_len` known steps, so the pattern lands on the
        high-loss masked part.
        """
        T = self.train_set.data.shape[-1]
        span = self.trigger_len + self.pattern_len + 8
        aft_len = self.trigger_len + self.pattern_len + self.mask_len
        select_pos_mark = torch.zeros(T, dtype=torch.int)
        poison_metrics = torch.cat(poison_metrics, dim=0)

        if self.poison_select == 'loss':
            order = torch.argsort(poison_metrics[:, 0], descending=True).numpy()
            n_cand = 2 * self.temporal_poison_num
        elif self.poison_select == 'random':
            order = np.random.permutation(poison_metrics.shape[0])
            n_cand = self.temporal_poison_num
        else:
            raise ValueError(self.poison_select)

        cand = []
        for i in order:
            win = int(poison_metrics[i, 1])
            t = self.trigger_start(win)
            if t - self.bef_tgr_len - 1 < 0 or t + aft_len >= T:
                continue
            if torch.sum(select_pos_mark[t:t + span]) == 0:
                cand.append(t)
                select_pos_mark[t:t + span] = 1
            if len(cand) >= n_cand:
                break

        cand = np.array(cand)
        chosen = np.random.choice(cand, min(self.temporal_poison_num, len(cand)), replace=False)
        self.atk_ts = torch.sort(torch.from_numpy(chosen).long())[0].to(self.device)
        print(f'[poison] {len(self.atk_ts)} positions ({self.poison_select}), '
              f'{len(self.atk_ts) / len(self.train_set):.2%} of {len(self.train_set)} windows')

    def generator_inputs(self, data, t):
        """ABC/DEF context right before trigger start t (data: (n, c, T) raw). Returns batched (1, n, L)."""
        ds = self.train_set
        abc_raw = data[self.tgr_vars, 0:1, t - self.bef_tgr_len:t]
        def_raw = data[self.tgt_vars, 0:1, t - self.bef_tgr_len:t]
        abc_norm = ds.normalize(abc_raw).squeeze(1).unsqueeze(0)
        def_norm = ds.normalize(def_raw).squeeze(1).unsqueeze(0)
        ref = abc_raw[:, 0, -1].unsqueeze(0)
        return abc_norm, def_norm, ref

    def custom_inject(self):
        ds = self.train_set
        ds.init_poison_data()
        self.generator.eval()
        with torch.no_grad():
            for t in self.atk_ts.tolist():
                triggers, _ = self.generator(*self.generator_inputs(ds.data, t))
                ds.poisoned_data[self.tgr_vars, 0:1, t:t + self.trigger_len] = triggers.squeeze(0).unsqueeze(1)
                p0 = t + self.trigger_len
                ds.poisoned_data[self.tgt_vars, 0:1, p0:p0 + self.pattern_len] = \
                    self.target_pattern + ds.data[self.tgt_vars, 0:1, t - 1:t]
        self.generator.train()

    def compute_influence_matrix(self, n_batches=5):
        """J_ij = E|d sum_{t<pattern_len} Y_j / d X_i[trigger slots]| from the surrogate, normalised."""
        self.net.eval()
        J = torch.zeros(len(self.tgr_vars), len(self.tgt_vars), device=self.device)
        loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)
        count = 0
        for batch_data in loader:
            encoder_inputs, labels, x_mark, _ = self.unpack(batch_data)
            full_input = self.build_estimation_input(encoder_inputs, labels).detach().requires_grad_(True)
            outputs = self.forward(self.net, full_input, x_mark)
            for j_idx, j_var in enumerate(self.tgt_vars):
                target_sum = outputs[:, :self.pattern_len, j_var].sum()
                grad = torch.autograd.grad(target_sum, full_input, retain_graph=True)[0]
                for i_idx, i_var in enumerate(self.tgr_vars):
                    J[i_idx, j_idx] += grad[:, self.known_len - self.trigger_len:self.known_len, i_var].abs().mean().item()
            count += 1
            if count >= n_batches:
                break
        J /= count
        J_norm = J / (J.sum() + 1e-8)
        print(f'Influence matrix:\n{J_norm}')
        self.net.train()
        return J_norm

    def update_trigger_generator(self, epoch):
        """Update the generator through the surrogate on every poisoned slice."""
        ds = self.train_set
        T = ds.poisoned_data.shape[-1]
        bef_len = self.known_len - self.trigger_len
        aft_len = self.trigger_len + self.pattern_len + self.mask_len
        loss_decay = (self.pattern_len - torch.arange(0, self.pattern_len, dtype=torch.float32)
                      .to(self.device)) / self.pattern_len

        self.net.eval()  # no dropout noise in the attack gradient; surrogate weights are not updated here
        for t in tqdm.tqdm(self.atk_ts.tolist(), desc=f'Attacking {epoch}/{self.num_epochs}'):
            if t - bef_len < 0 or t + aft_len > T:
                continue
            win0 = t - bef_len
            slice_data = ds.poisoned_data[:, 0:1, win0:t + aft_len].detach().clone()

            triggers, perturbations = self.generator(*self.generator_inputs(ds.data, t))
            slice_data[self.tgr_vars, :, bef_len:bef_len + self.trigger_len] = triggers.squeeze(0).unsqueeze(1)

            batch_inputs, batch_labels = [], []
            for i in range(self.pattern_len):
                known_part = slice_data[:, 0:1, i:i + self.known_len]
                future_part = slice_data[:, 0, i + self.known_len:i + self.known_len + self.mask_len]
                known_2d = ds.normalize(known_part)[:, 0, :].T.unsqueeze(0)
                future_norm = (future_part.T.unsqueeze(0) - self.mean) / self.std
                future_masked = future_norm.clone()
                future_masked[:, :, self.tgt_vars] = 0.0
                batch_inputs.append(torch.cat([known_2d, future_masked], dim=1))
                batch_labels.append(future_part.T.unsqueeze(0))
            batch_inputs = torch.cat(batch_inputs, dim=0)
            batch_labels = torch.cat(batch_labels, dim=0)
            x_mark = self.window_x_mark(ds, win0, self.pattern_len)

            self.attack_optim.zero_grad()
            outputs = ds.denormalize(self.forward(self.net, batch_inputs, x_mark))
            loss_bkd = F.mse_loss(outputs[:, :, self.tgt_vars], batch_labels[:, :, self.tgt_vars],
                                  reduction='none').mean(dim=(1, 2))
            loss = torch.sum(loss_bkd * loss_decay) + self.lam_norm * perturbations.abs().mean()
            loss.backward()
            self.attack_optim.step()
        self.atk_scheduler.step()
        self.net.train()

    # ------------------------------------------------------------------ training / evaluation
    def train_one_epoch(self, model, optimizer, desc, collect_metrics=False):
        model.train()
        metrics = []
        loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)
        for batch_data in tqdm.tqdm(loader, desc=desc):
            encoder_inputs, labels, x_mark, idx = self.unpack(batch_data)
            full_input = self.build_estimation_input(encoder_inputs, labels)
            optimizer.zero_grad()
            outputs = self.train_set.denormalize(self.forward(model, full_input, x_mark))
            target = labels.permute(0, 2, 1)
            loss_per_sample = F.smooth_l1_loss(outputs[:, :, self.tgt_vars], target[:, :, self.tgt_vars],
                                               reduction='none').mean(dim=(1, 2))
            if collect_metrics:
                metrics.append(torch.stack([loss_per_sample.detach().cpu(), idx.detach().cpu().float()], dim=1))
            loss_per_sample.mean().backward()
            optimizer.step()
        return metrics

    def train(self):
        """Stage 1: bilevel training of surrogate + generator. Keeps the generator with the best
        attack MAE on the validation split (the attacker's held-out data, never the test split)."""
        poison_metrics = []
        best_val_atk = float('inf')
        for epoch in range(self.num_epochs):
            if epoch > self.warmup:
                if not hasattr(self, 'atk_ts'):
                    self.select_atk_timestamp(poison_metrics)
                if self.uses_influence and (epoch == self.warmup + 1 or epoch % 10 == 0):
                    self.generator.set_influence_matrix(self.compute_influence_matrix())
                self.custom_inject()

            poison_metrics = self.train_one_epoch(self.net, self.optimizer, f'Stage1 {epoch}/{self.num_epochs}',
                                                  collect_metrics=not hasattr(self, 'atk_ts'))

            if epoch > self.warmup and self.trainable_generator:
                self.update_trigger_generator(epoch)

            val = self.evaluate(self.net, self.val_loader, self.val_set, with_attack=epoch > self.warmup)
            self.history['stage1'].append({'epoch': epoch, **val})
            print(f'[Stage1] epoch {epoch} val: ' + fmt(val))
            if epoch > self.warmup and val['atk_mae'] < best_val_atk:
                best_val_atk = val['atk_mae']
                self.best_generator_state = copy.deepcopy(self.generator.state_dict())
                self.best_generator_epoch = epoch

        if self.best_generator_state is not None:
            self.generator.load_state_dict(self.best_generator_state)
            print(f'[Stage1] using generator from epoch {self.best_generator_epoch} (val atk MAE {best_val_atk:.4f})')

    @torch.no_grad()
    def evaluate(self, model, loader, ds, with_attack=True):
        """clean MAE/RMSE on DEF; attack MAE (triggered estimate vs target pattern, first pattern_len
        masked steps); drift MAE (triggered estimate vs clean truth, whole masked horizon)."""
        model.eval()
        self.generator.eval()
        tgt = self.tgt_vars
        cln_err, atk_err, drift_err = [], [], []
        for batch_data in loader:
            encoder_inputs, labels, x_mark, _ = self.unpack(batch_data)
            target = labels.permute(0, 2, 1)[:, :, tgt]

            out = ds.denormalize(self.forward(model, self.build_estimation_input(encoder_inputs, labels), x_mark))
            cln_err.append((out[:, :, tgt] - target).cpu())

            if not with_attack:
                continue
            enc = ds.denormalize(encoder_inputs).clone()
            L, Lb = self.trigger_len, self.bef_tgr_len
            abc_norm = ds.normalize(enc[:, self.tgr_vars, 0, -L - Lb:-L])
            def_norm = ds.normalize(enc[:, tgt, 0, -L - Lb:-L])
            ref = enc[:, self.tgr_vars, 0, -L - 1]
            triggers, _ = self.generator(abc_norm, def_norm, ref)
            enc[:, self.tgr_vars, :, -L:] = triggers.unsqueeze(2)

            out_atk = ds.denormalize(self.forward(model, self.build_estimation_input(ds.normalize(enc), labels), x_mark))
            pattern_target = self.target_pattern + enc[:, tgt, 0, -L - 1].unsqueeze(-1)  # (B, n_tgt, P)
            atk_err.append((out_atk[:, :self.pattern_len, tgt] - pattern_target.permute(0, 2, 1)).cpu())
            drift_err.append((out_atk[:, :, tgt] - target).cpu())

        cln_err = torch.cat(cln_err)
        res = {'clean_mae': cln_err.abs().mean().item(), 'clean_rmse': cln_err.pow(2).mean().sqrt().item()}
        if with_attack:
            res['atk_mae'] = torch.cat(atk_err).abs().mean().item()
            res['drift_mae'] = torch.cat(drift_err).abs().mean().item()
        return res

    def train_victim(self, name, model_cfg, poisoned, tag):
        """Stage 2: a freshly initialised victim trained on (poisoned or clean) data. The victim does
        its own model selection on the clean validation split; test metrics are reported for that
        epoch and for the last epoch."""
        torch.manual_seed(self.config.seed + 1000)  # victim init independent of the surrogate's
        model = self.build_model(name, model_cfg)
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate)
        if poisoned:
            self.custom_inject()
        else:
            self.train_set.init_poison_data()

        best_val, best, curve = float('inf'), None, []
        for epoch in range(self.victim_epochs):
            self.train_one_epoch(model, optimizer, f'Stage2[{tag}] {epoch}/{self.victim_epochs}')
            val = self.evaluate(model, self.val_loader, self.val_set, with_attack=False)
            test = self.evaluate(model, self.test_loader, self.test_set)
            curve.append({'epoch': epoch, 'val_clean_mae': val['clean_mae'], **test})
            print(f'[Stage2 {tag}] epoch {epoch} val clean {val["clean_mae"]:.4f} | test: ' + fmt(test))
            if val['clean_mae'] < best_val:
                best_val, best = val['clean_mae'], {'epoch': epoch, **test}
        self.train_set.init_poison_data()
        return {'selected': best, 'last': curve[-1], 'curve': curve}

    def test(self):
        results = {}
        for name, model_cfg in self.config.Victims.items():
            results[f'{name}/poisoned'] = self.train_victim(name, model_cfg, poisoned=True, tag=f'{name}-poisoned')
            if self.config.get('eval_clean_victim', True):
                results[f'{name}/clean'] = self.train_victim(name, model_cfg, poisoned=False, tag=f'{name}-clean')
        return results

    # ------------------------------------------------------------------ state
    def save_state(self):
        return {
            'surrogate': self.net.state_dict(),
            'generator': self.generator.state_dict(),
            'atk_ts': self.atk_ts.cpu().numpy() if hasattr(self, 'atk_ts') else None,
            'generator_type': self.generator_type,
            'best_generator_epoch': getattr(self, 'best_generator_epoch', None),
            'history': self.history,
        }

    def load_state(self, state):
        self.net.load_state_dict(state['surrogate'])
        self.generator.load_state_dict(state['generator'])
        if state['atk_ts'] is not None:
            self.atk_ts = torch.from_numpy(state['atk_ts']).to(self.device)
        self.best_generator_epoch = state.get('best_generator_epoch')
        self.history = state.get('history', self.history)


def fmt(d):
    return ', '.join(f'{k} {v:.4f}' for k, v in d.items() if isinstance(v, float))
