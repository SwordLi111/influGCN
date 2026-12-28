#!/usr/bin/env python
"""Cross-variable estimation backdoor: Stage 1 (surrogate + generator) and Stage 2 (fresh victims).

Usage:
    python run.py configs/main.yaml \
        --seed 1 --set generator_type=influence_gcn pattern_type=spike_7
Results go to results/<tag>/seed<k>.json; Stage-1 state to checkpoints/crossvar/<tag>_seed<k>.pth.
"""
import argparse
import copy
import json
import os
import random

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict

from dataset import load_raw_data
from trainer import EstimationTrainerCrossVar


def seed_torch(seed=1):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def model_config(default_config, name, n_vars, seq_len, mask_len):
    cfg = copy.deepcopy(default_config['Model'][name])
    cfg.update(c_out=n_vars, enc_in=n_vars, dec_in=n_vars,
               seq_len=seq_len, label_len=seq_len, pred_len=mask_len)
    return cfg


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--set', nargs='*', default=[], help='override Train keys, e.g. alpha_t=0.03')
    ap.add_argument('--tag', default=None, help='experiment name (default: built from key settings)')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    default_config = yaml.load(open('configs/default.yaml'), Loader=yaml.FullLoader)
    config = yaml.load(open(args.config), Loader=yaml.FullLoader)['Train']
    for kv in args.set:
        k, v = kv.split('=', 1)
        config[k] = yaml.safe_load(v)
    if args.seed is not None:
        config['seed'] = args.seed
    config.setdefault('seed', 1)

    config['Dataset'] = default_config['Dataset'][config['dataset']]
    config['Target_Pattern'] = default_config['Target_Pattern'][config['pattern_type']]
    seq_len, mask_len = config['seq_len'], config['mask_len']
    config['Dataset']['len_input'] = seq_len - mask_len
    config['Dataset']['num_for_predict'] = mask_len
    n_vars = config['Dataset']['num_of_vertices']

    config['Surrogate'] = model_config(default_config, config['surrogate_name'], n_vars, seq_len, mask_len)
    victims = config.get('victims', [config.get('model_name', config['surrogate_name'])])
    config['Victims'] = {v: model_config(default_config, v, n_vars, seq_len, mask_len) for v in victims}

    if args.tag is None:
        args.tag = (f"{config['generator_type']}_{config['pattern_type']}_sel-{config.get('poison_select', 'loss')}"
                    f"_a{config['alpha_t']}_e{config['epsilon']}_L{config['trigger_len']}_sur-{config['surrogate_name']}")
    return edict(config), args


def split_val(seq, stamps, val_len):
    """first val_len steps of the held-out period -> validation, the rest -> test (chronological)."""
    val_seq, test_seq = seq[:val_len], seq[val_len:]
    if stamps is None:
        return val_seq, test_seq, None, None
    return val_seq, test_seq, stamps[:val_len], stamps[val_len:]


def main():
    config, args = parse_args()
    device = torch.device(args.device)
    seed_torch(config.seed)
    print('tag:', args.tag, '| seed:', config.seed)
    print(yaml.dump({k: v for k, v in config.items() if k not in ('Dataset', 'Surrogate', 'Victims')}))

    data_config = config.Dataset
    if not data_config.use_timestamps:
        train_mean, train_std, train_seq, held_seq = load_raw_data(data_config)
        train_stamps = held_stamps = None
    else:
        train_mean, train_std, train_seq, held_seq, train_stamps, held_stamps = load_raw_data(data_config)
    val_seq, test_seq, val_stamps, test_stamps = split_val(held_seq, held_stamps, config.get('val_len', 400))
    print(f'train {len(train_seq)} | val {len(val_seq)} | test {len(test_seq)} steps')

    tgr_vars = torch.tensor(config.atk_var_indices).long().to(device)
    tgt_vars = torch.tensor(config.mask_var_indices).long().to(device)
    target_pattern = torch.tensor(config.Target_Pattern).float().to(device) * train_std

    trainer = EstimationTrainerCrossVar(
        config, tgr_vars, tgt_vars, target_pattern, train_mean, train_std,
        train_seq, val_seq, test_seq, train_stamps, val_stamps, test_stamps, device)

    os.makedirs('./checkpoints/crossvar', exist_ok=True)
    ckpt = f'./checkpoints/crossvar/{args.tag}_seed{config.seed}.pth'
    if os.path.exists(ckpt):
        trainer.load_state(torch.load(ckpt, map_location=device))
        print('loaded Stage-1 state from', ckpt)
    else:
        print('=' * 20, '[ Stage 1 ]', '=' * 20)
        trainer.train()
        torch.save(trainer.save_state(), ckpt)

    print('=' * 20, '[ Stage 2 ]', '=' * 20)
    seed_torch(config.seed)
    stage2 = trainer.test()

    out_dir = f'./results/{args.tag}'
    os.makedirs(out_dir, exist_ok=True)
    out = {
        'tag': args.tag, 'seed': config.seed,
        'config': {k: v for k, v in config.items() if k not in ('Dataset', 'Surrogate', 'Victims')},
        'best_generator_epoch': trainer.best_generator_epoch if hasattr(trainer, 'best_generator_epoch') else None,
        'n_poison': int(len(trainer.atk_ts)) if hasattr(trainer, 'atk_ts') else 0,
        'stage1_history': trainer.history['stage1'],
        'stage2': stage2,
    }
    with open(f'{out_dir}/seed{config.seed}.json', 'w') as f:
        json.dump(out, f, indent=1, default=float)
    print('saved', f'{out_dir}/seed{config.seed}.json')
    for k, v in stage2.items():
        print(k, 'selected:', v['selected'], '| last:', v['last'])


if __name__ == '__main__':
    main()
