import os
import datetime
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
from loguru import logger

from args import args
from rdg import RDG
from utils import generate_dataset, read_pems_data, get_normalized_adj
from eval import masked_mae_np, masked_mape_np, masked_rmse_np


def train(loader, model, optimizer, criterion, device):
    batch_loss = 0
    for idx, (inputs, targets) in enumerate(tqdm(loader)):
        model.train()
        optimizer.zero_grad()

        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_loss += loss.detach().cpu().item()
    return batch_loss / (idx + 1)


@torch.no_grad()
def evaluate(loader, model, std, mean, device):
    batch_rmse_loss = 0
    batch_mae_loss = 0
    batch_mape_loss = 0
    for idx, (inputs, targets) in enumerate(tqdm(loader)):
        model.eval()

        inputs = inputs.to(device)
        targets = targets.to(device)
        output = model(inputs)

        # Denormalize predictions and targets before computing metrics.
        out_unnorm = output.detach().cpu().numpy() * std + mean
        target_unnorm = targets.detach().cpu().numpy() * std + mean

        batch_mae_loss += masked_mae_np(target_unnorm, out_unnorm, 0)
        batch_rmse_loss += masked_rmse_np(target_unnorm, out_unnorm, 0)
        batch_mape_loss += masked_mape_np(target_unnorm, out_unnorm, 0)

    return batch_rmse_loss / (idx + 1), batch_mae_loss / (idx + 1), batch_mape_loss / (idx + 1)


def main(args):
    seed = 2
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)

    device = torch.device('cuda:' + str(args.gpu)) if torch.cuda.is_available() else torch.device('cpu')

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join('modelsave', args.filename)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'log_{args.filename}_{args.reaction}_{args.topk}_{timestamp}.log')
    net_file = os.path.join(log_dir, f'net_params_{args.filename}_{args.reaction}_{args.topk}_{timestamp}.pkl')

    if args.log:
        logger.add(log_file)
        logger.info(vars(args))
    else:
        print(vars(args))

    data, mean, std, dtw_matrix = read_pems_data(args)
    train_loader, valid_loader, test_loader = generate_dataset(data, args)

    A_se_wave = get_normalized_adj(dtw_matrix).to(device)
    net = RDG(
        num_nodes=data.shape[1],
        num_features=data.shape[2],
        num_timesteps_input=args.his_length,
        num_timesteps_output=args.pred_length,
        A_se_hat=A_se_wave,
        args=args,
    ).to(device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    criterion = nn.SmoothL1Loss()
    scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

    best_valid_rmse = float('inf')
    for epoch in range(1, args.epochs + 1):
        print(f'=====Epoch {epoch}=====')
        print('Training...')
        t_train_start = time.time()
        loss = train(train_loader, net, optimizer, criterion, device)
        train_time = time.time() - t_train_start

        print('Evaluating...')
        train_rmse, train_mae, train_mape = evaluate(train_loader, net, std, mean, device)
        t_valid_start = time.time()
        valid_rmse, valid_mae, valid_mape = evaluate(valid_loader, net, std, mean, device)
        valid_time = time.time() - t_valid_start

        t_test_start = time.time()
        test_rmse, test_mae, test_mape = evaluate(test_loader, net, std, mean, device)
        test_time = time.time() - t_test_start

        print(f'Training time: {train_time:.2f}s | Validation time: {valid_time:.2f}s | Test time: {test_time:.2f}s')

        if valid_rmse < best_valid_rmse:
            best_valid_rmse = valid_rmse
            print('New best results!')
            torch.save(net.state_dict(), net_file)
            print(f'Model updated and saved to: {net_file}')

        message = (
            f'##epoch:{epoch}, ##on train data## loss: {loss}\n'
            f'##on train data## rmse loss: {train_rmse}, mae loss: {train_mae}, mape loss: {train_mape}\n'
            f'##on valid data## rmse loss: {valid_rmse}, mae loss: {valid_mae}, mape loss: {valid_mape}\n'
            f'##on test data## rmse loss: {test_rmse}, mae loss: {test_mae}, mape loss: {test_mape}'
        )
        if args.log:
            logger.info(message)
        else:
            print(message)

        scheduler.step()

    net.load_state_dict(torch.load(net_file))
    test_rmse, test_mae, test_mape = evaluate(test_loader, net, std, mean, device)
    message = f'##on test data## rmse loss: {test_rmse}, mae loss: {test_mae}, mape loss: {test_mape}'
    print(message)
    logger.info(message)


if __name__ == '__main__':
    main(args)
