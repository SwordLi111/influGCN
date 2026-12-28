import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from timefeatures import time_features


def load_raw_data(dataset_config):
    """Load the JLAB csv: background (trigger) variables + radiation (target) variables.

    Returns train_mean, train_std, train_seq, held_out_seq, train_stamps, held_out_stamps.
    Data are z-scored per variable with training statistics, so the returned mean/std are 0/1.
    """
    raw_data = pd.read_csv(dataset_config.data_filename)
    bkg_sensor = dataset_config.bkg_sensor
    train_sensor = dataset_config.sensor
    raw_data = raw_data[bkg_sensor + train_sensor]
    raw_data = raw_data.fillna(0)

    raw_data_stamps = pd.to_datetime(raw_data['DATE'])
    raw_data_feats = raw_data.drop(columns=['DATE']).values.astype(np.float64)

    train_range1 = dataset_config.train_range1
    train_range2 = dataset_config.train_range2
    test_range = dataset_config.test_range

    train_data_seq = np.concatenate([
        raw_data_feats[train_range1[0]:train_range1[1]],
        raw_data_feats[train_range2[0]:train_range2[1]]
    ], axis=0)
    test_data_seq = raw_data_feats[test_range[0]:test_range[1]]

    # per-variable normalization
    var_mean = np.mean(train_data_seq, axis=0)
    var_std = np.std(train_data_seq, axis=0)
    var_std[var_std == 0] = 1.0
    train_data_seq = (train_data_seq - var_mean) / var_std
    test_data_seq = (test_data_seq - var_mean) / var_std

    train_data_stamps_list = raw_data_stamps[train_range1[0]:train_range1[1]].tolist() + \
                             raw_data_stamps[train_range2[0]:train_range2[1]].tolist()
    train_data_stamps = pd.DatetimeIndex(train_data_stamps_list)
    test_data_stamps = pd.DatetimeIndex(raw_data_stamps[test_range[0]:test_range[1]].values)

    train_mean = 0.0
    train_std = 1.0

    return train_mean, train_std, train_data_seq, test_data_seq, train_data_stamps, test_data_stamps


class TimeDataset(Dataset):
    def __init__(self, raw_data, mean, std, device, num_for_hist=12, num_for_futr=12, timestamps=None):
        """
        :param raw_data: for input, the raw data, shape (T, n, c), T: time span, n: sensor number, c: channels number
            for storage, the target pattern, shape (n, c, T)
        :param mean: the mean value of the raw data
        :param std: the standard deviation of the raw data
        :data: the clean data
        :poisoned_data: the poisoned data for attack
        """
        self.device = device
        self.data = raw_data
        self.use_timestamp = timestamps is not None
        if self.use_timestamp:
            self.timestamps = time_features(timestamps)
            self.timestamps = self.timestamps.transpose(1, 0)
            self.timestamps = torch.from_numpy(self.timestamps).float().to(self.device)
        else:
            self.timestamps = None

        # permutate the data to (n, c, T)
        if len(self.data.shape) == 2:
            self.data = self.data.reshape(self.data.shape[0], self.data.shape[1], 1)
        self.data = np.transpose(self.data, (1, 2, 0)).astype(np.float32)
        self.data = torch.from_numpy(self.data).float().to(self.device)

        self.init_poison_data()

        self.std = float(std)
        self.mean = float(mean)
        self.num_for_hist = num_for_hist
        self.num_for_futr = num_for_futr

        print('shape of data:', self.data.shape)

    def __len__(self):
        return self.data.shape[-1] - self.num_for_hist - self.num_for_futr + 1

    def __getitem__(self, idx):
        """
        :param idx: the index of the data
        :return:
        """
        data = self.poisoned_data[:, 0:1, idx:idx + self.num_for_hist]
        data = self.normalize(data)

        poisoned_target = self.poisoned_data[:, 0, idx + self.num_for_hist:idx + self.num_for_hist + self.num_for_futr]

        clean_target = self.data[:, 0, idx + self.num_for_hist:idx + self.num_for_hist + self.num_for_futr]
        if not self.use_timestamp:
            return data, poisoned_target, clean_target, idx
        else:
            input_stamps = self.timestamps[idx:idx + self.num_for_hist]
            target_stamps = self.timestamps[idx + self.num_for_hist:idx + self.num_for_hist + self.num_for_futr]
            return data, poisoned_target, clean_target, input_stamps, target_stamps, idx

    def init_poison_data(self):
        self.poisoned_data = torch.clone(self.data).detach().to(self.device)

    def normalize(self, data):
        return (data - self.mean) / self.std

    def denormalize(self, data):
        return data * self.std + self.mean

