import math
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from pandas import DataFrame
from tqdm import tqdm

import dataset.preprocess as pre
from fm_model import FMModel

import warnings
warnings.filterwarnings("ignore")


def train():
    train_total_loss, train_total_num = 0.0, 0
    train_loss_list, loss_up_time = [9999], 0
    min_rmse, min_mae = 9999, 9999
    for num_epoch in range(1, 100):
        result = ""
        cnt = 0
        model.train()
        for data in tqdm(train_iter):
            _, _, _, _, rating, _, _ = data
            rating = torch.tensor(rating, dtype=torch.float).to(config.device)
            output = model(data)

            loss = mse_criterion(output, rating)
            rmse_loss = torch.sqrt(loss)
            rmse_loss.backward()

            if (cnt + 1) % config.batch_size == 0:
                optimizer.step()
                optimizer.zero_grad()
                CosineLR_scheduler.step()

            train_total_loss += loss.item()
            train_total_num += rating.shape[0]

            cnt += 1

        train_loss = math.sqrt(train_total_loss / train_total_num)
        result += f"{num_epoch} ---> train_loss: {train_loss},"

        if train_loss > train_loss_list[-1]:
            loss_up_time += 1
        else:
            loss_up_time = 0

        train_loss_list.append(train_loss)

        if torch.isnan(torch.tensor(train_loss)) or loss_up_time == 3:
            print("过拟合")
            break

        # ---------------------------测试模式--------------------------------
        model.eval()
        test_total_num, rmse_total_loss, mae_total_loss = 0, 0.0, 0.0
        # rating_list, output_list = [], []
        for data in tqdm(test_iter):
            _, _, _, _, rating, _, _ = data
            rating = rating.to(config.device)
            output = model(data)

            mse_loss = mse_criterion(output, rating)
            mae_loss = mae_criterion(output, rating)

            rmse_total_loss += mse_loss.item()
            mae_total_loss += mae_loss.item()
            test_total_num += rating.shape[0]

        rmse_test_loss = math.sqrt(rmse_total_loss / test_total_num)
        min_rmse = min(rmse_test_loss, min_rmse)
        mae_test_loss = mae_total_loss / test_total_num
        min_mae = min(mae_test_loss, min_mae)

        result += f"test_loss:{rmse_test_loss}|||{mae_test_loss}, min_loss:{min_rmse}|||{min_mae}"
        print(result)

        save_in_excel(num_epoch, train_loss, rmse_test_loss, min_rmse, mae_test_loss, min_mae)


def save_in_excel(times, train_loss, rmse_test_loss, min_rmse, mae_test_loss, min_mae):
    if times == 1:
        data = {'train loss': [train_loss], 'rmse test loss': [rmse_test_loss],
                'min_rmse': [min_rmse], 'mae_test_loss':[mae_test_loss],'min_mae':[min_mae]}
        df = DataFrame(data)
        df.to_excel(f'K:\__ingProject\TransSummary\\TransSummary\\results\\{model_name}.xlsx', index=False)
    else:
        df = pd.read_excel(f'K:\__ingProject\TransSummary\\TransSummary\\results\\{model_name}.xlsx')
        df.loc[times + 1] = [train_loss, rmse_test_loss, min_rmse, mae_test_loss, min_mae]
        DataFrame(df).to_excel(f'K:\__ingProject\TransSummary\\TransSummary\\results\\{model_name}.xlsx', sheet_name='Sheet1',
                               index=False, header=True)


if __name__ == '__main__':
    # num_epoch = 0
    train_iter, test_iter, config, rating_matrix = pre.get_dataiter()
    if config.model_name == "transSummary" or config.model_name == "mpcn":
        model_name = f"{config.model_name}_{config.fusionType}_{config.predictionLayerType}_{config.feature_dim}_{config.num_heads}_{config.lossType}_{config.filename}_{config.summaryKey}"
    else:
        model_name = f"{config.model_name}_{config.fusionType}_{config.predictionLayerType}_{config.feature_dim}_{config.lossType}_{config.filename}_{config.summaryKey}"
    print(model_name)



    model = FMModel(config).to(config.device)
    # gpu_tracker.track()
    #model = torch.compile(model)

    mse_criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    CosineLR_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=0)

    train()

# # -------------------------------测试模型------------------------------------
# if __name__ == '__main__':
#     train_iter, test_iter, val_iter, config = pre.get_dataiter()
#     transM = tfui.TRANSFORMER(config).to(config.device)
#
#     for data in train_iter:
#         user_feature, item_feature = transM(data)
