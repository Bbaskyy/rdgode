import os

import numpy as np
from fastdtw import fastdtw
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch

files = {
    'pems03': 'PEMS03/pems03.npz',
    'pems04': 'PEMS04/pems04.npz',
    'pems07': 'PEMS07/pems07.npz',
    'pems08': 'PEMS08/pems08.npz',
    'pemsbay': 'PEMSBAY/pemsbay.npz',
}


def read_pems_data(args):
    """Load a PEMS dataset and build its semantic (DTW) adjacency matrix.

    Args:
        args: parsed command-line arguments.

    Returns:
        data: tensor of shape (T, N, 1), normalized per node.
        mean_value: per-node mean of shape (1, N, 1).
        std_value: per-node standard deviation of shape (1, N, 1).
        dtw_matrix: binary semantic adjacency matrix of shape (N, N).
    """
    filename = args.filename
    npz_path = os.path.join('data', files[filename])
    data = np.load(npz_path)['data'][:, :, 0:1]
    num_node = data.shape[1]

    mean_value = np.mean(data, axis=0).reshape(1, num_node, 1)
    std_value = np.std(data, axis=0).reshape(1, num_node, 1)
    data = (data - mean_value) / std_value

    dtw_path = os.path.join('data', f'{filename}_dtw_distance.npy')
    if not os.path.exists(dtw_path):
        # Average over days to get a daily profile for each node.
        data_mean = np.mean(
            [data[:, :, 0][24 * 12 * i: 24 * 12 * (i + 1)] for i in range(data.shape[0] // (24 * 12))],
            axis=0,
        )
        data_mean = data_mean.squeeze().T
        dtw_distance = np.zeros((num_node, num_node))
        for i in tqdm(range(num_node)):
            for j in range(i, num_node):
                dtw_distance[i][j] = fastdtw(data_mean[i], data_mean[j], radius=6)[0]
        for i in range(num_node):
            for j in range(i):
                dtw_distance[i][j] = dtw_distance[j][i]
        np.save(dtw_path, dtw_distance)

    dist_matrix = np.load(dtw_path)
    dist_matrix = (dist_matrix - np.mean(dist_matrix)) / np.std(dist_matrix)
    dist_matrix = np.exp(-(dist_matrix ** 2) / args.sigma1 ** 2)
    dtw_matrix = np.zeros_like(dist_matrix)
    dtw_matrix[dist_matrix > args.thres1] = 1

    print(f'average degree of semantic graph is {np.sum(dtw_matrix > 0) / 2 / num_node}')
    return torch.from_numpy(data.astype(np.float32)), mean_value, std_value, dtw_matrix


def get_normalized_adj(A):
    """Return the degree-normalized adjacency matrix as a tensor."""
    alpha = 0.8
    D = np.array(np.sum(A, axis=1)).reshape((-1,))
    D[D <= 10e-5] = 10e-5
    diag = np.reciprocal(np.sqrt(D))
    A_wave = np.multiply(np.multiply(diag.reshape((-1, 1)), A), diag.reshape((1, -1)))
    A_reg = alpha / 2 * (np.eye(A.shape[0]) + A_wave)
    return torch.from_numpy(A_reg.astype(np.float32))


class TimeSeriesDataset(Dataset):
    def __init__(self, data, split_start, split_end, his_length, pred_length):
        split_start = int(split_start)
        split_end = int(split_end)
        self.data = data[split_start:split_end]
        self.his_length = his_length
        self.pred_length = pred_length

    def __getitem__(self, index):
        x = self.data[index: index + self.his_length].permute(1, 0, 2)
        y = self.data[index + self.his_length: index + self.his_length + self.pred_length][:, :, 0].permute(1, 0)
        return torch.Tensor(x), torch.Tensor(y)

    def __len__(self):
        return self.data.shape[0] - self.his_length - self.pred_length + 1


def generate_dataset(data, args):
    """Split the series chronologically into train/valid/test loaders."""
    train_end = data.shape[0] * args.train_ratio
    valid_start = train_end
    valid_end = data.shape[0] * (args.train_ratio + args.valid_ratio)

    train_dataset = TimeSeriesDataset(data, 0, train_end, args.his_length, args.pred_length)
    valid_dataset = TimeSeriesDataset(data, valid_start, valid_end, args.his_length, args.pred_length)
    test_dataset = TimeSeriesDataset(data, valid_end, data.shape[0], args.his_length, args.pred_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    return train_loader, valid_loader, test_loader
