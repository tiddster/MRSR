import time

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import dataset.preprocess as pre

import json

from mf_model import MFModel


def train(rating_matrix, train_info_data=None):
    # 训练模式更改：利用过拟合判断是否暂停训练
    if train_info_data is None:
        num_epoch = 0
        loss_up_num = 0  # loss连续上升的次数
        train_loss_list, test_loss_list, min_test_loss = [9999], [9999], 9999
    else:
        num_epoch = train_info_data["epoch"]
        train_loss_list = train_info_data["train_loss_list"]
        test_loss_list = train_info_data["test_loss_list"]
        min_test_loss = train_info_data["min_test_loss"]
        loss_up_num = train_info_data["loss_up_num"]

    # for epoch in range(num_epoch):
    while loss_up_num <= 3:
        is_model_save = True  # 根据train_loss是否下降判断是否保存模型
        is_train_stop = False  # 若两次loss小于1e-5则提前结束训练
        num_epoch += 1
        result = f"epoch: {num_epoch}  ====>  "
        start = time.time()
        print(result)
        # ---------------------------训练模式--------------------------------
        train_total_loss, train_total_num = 0.0, 0
        cnt = 0
        model.train()
        for data in tqdm(train_iter):
            user_id, item_id, _, _, rating, _, _ = data
            rating = torch.tensor(rating, dtype=torch.float).to(config.device)
            output = model(rating_matrix, data)

            if lossType == 'rmse':
                loss = mse_criterion(output, rating)
                loss = torch.sqrt(loss)
            elif lossType == 'mae':
                loss = mae_criterion(output, rating)
            else:
                loss = mse_criterion(output, rating)

            loss.backward()
            if (cnt+1) % config.batch_size == 0:
                optimizer.step()
                optimizer.zero_grad()

            cnt += 1

            train_total_loss += loss.item()
            train_total_num += rating.shape[0]

        train_loss = train_total_loss / train_total_num
        result += f"train_loss: {train_loss}  "

        # 如果train_loss比最后一次的大，只保存数据不保存模型，loss_up_num+1
        if train_loss > train_loss_list[-1]:
            loss_up_num += 1
            is_model_save = False
        else:
            loss_up_num = 0
            is_model_save = True

        # ---------------------------验证模式--------------------------------
        # model.eval()
        # val_total_loss, val_total_num = 0.0, 0
        # for data in tqdm(val_iter):
        #     user_id, item_id, user2itemList, item2userList, rating, user_all_summary, item_all_summary = data
        #     rating = torch.tensor(rating, dtype=torch.float).to(config.device)
        #     output = model(data)
        #
        #     loss = mse_criterion(output, rating)
        #     if lossType == 'rmse':
        #         loss = torch.sqrt(loss)
        #
        #     val_total_loss += loss.item()
        #     val_total_num += rating.shape[0]
        #
        # avg_loss = val_total_loss / val_total_num
        # results += f"val_loss: {avg_loss}  "
        # val_loss.append(avg_loss)

        # ---------------------------测试模式--------------------------------
        model.eval()
        test_user_features = torch.zeros((config.user_num, config.feature_dim), requires_grad=True).to(config.device)
        test_item_features = torch.zeros((config.item_num, config.feature_dim), requires_grad=True).to(config.device)
        test_total_num, test_total_acc, test_total_loss = 0, 0, 0.0
        # rating_list, output_list = [], []
        for data in tqdm(test_iter):
            user_id, item_id, _, _, rating, _, _ = data
            rating = torch.tensor(rating, dtype=torch.float).to(config.device)
            output = model(rating_matrix, data)

            if lossType == 'rmse':
                loss = mse_criterion(output, rating)
                loss = torch.sqrt(loss)
            elif lossType == 'mae':
                loss = mae_criterion(output, rating)
            else:
                loss = mse_criterion(output, rating)

            test_total_loss += loss.item()
            test_total_num += rating.shape[0]

        test_loss = test_total_loss / test_total_num
        result += f"test_loss:{test_loss}"
        # ---------------------------最后处理--------------------------------
        end = time.time()
        result += f" time: {end - start}"
        print(result)

        # 如果test_loss的最小值更新了，则保存模型
        min_test_loss = min(test_loss, min_test_loss)

        # 如果出现了nan则是过拟合，则直接提前结束，不保存模型
        if torch.any(torch.isnan(loss)):
            print("过拟合")
            break

        train_loss_list.append(train_loss)
        test_loss_list.append(test_loss)
        train_info_data = {"epoch": num_epoch,
                           "train_loss_list": train_loss_list,
                           "test_loss_list": test_loss_list,
                           "min_test_loss": min_test_loss,
                           "loss_up_num": loss_up_num}
        save_model_loss(train_info_data, model_name)

        if min_test_loss == test_loss:
            is_model_save = True

        if is_model_save:
            save_model(model, model_name)
            print("储存模型......")

        if abs(train_loss_list[-2] - train_loss_list[-1]) < 0.0001:
            is_train_stop = True

        if is_train_stop:
            break


def save_model(model, filename):
    # 保存模型
    model_path = f"K:\\__ingProject\\TransSummary\\Experiment\\{filename}.pt"
    torch.save(model.state_dict(), model_path)


def save_model_loss(train_info_data, filename):
    # 保存训练loss、最小test_loss、loss增加次数
    json_path = f"K:\\__ingProject\\TransSummary\\Experiment\\save model data\\{filename}.json"
    info_json = json.dumps(train_info_data, sort_keys=False, indent=4, separators=(',', ': '))
    f = open(json_path, 'w')
    f.write(info_json)
    f.close()


def load_model(model, filename):
    # 读取模型
    model_path = f"K:\\__ingProject\\TransSummary\\Experiment\\{filename}.pt"
    model_state_dict = torch.load(model_path)
    model.load_state_dict(model_state_dict)

    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'该model参数总量: {total_num}   可训练参数总量: {trainable_num}')

    # 读取json文件模型相关数据
    json_path = f"K:\\__ingProject\\TransSummary\\Experiment\\save model data\\{filename}.json"
    f = open(json_path, 'r')
    train_info_data = json.load(f)

    return model, train_info_data


if __name__ == '__main__':
    # num_epoch = 0
    train_iter, test_iter, config, rating_matrix = pre.get_dataiter()
    model_name = f"{config.model_name}_{config.predictionLayerType}_{config.feature_dim}_{config.lossType}_{config.filename}_{config.summaryKey}"
    print(model_name)

    model = MFModel(config).to(config.device)
    train_info_data = None
    #model, train_info_data = load_model(model, model_name)
    lossType = config.lossType

    mse_criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    train(rating_matrix, train_info_data)
    # loss_plot(train_loss, num
    # _epoch)

# # -------------------------------测试模型------------------------------------
# if __name__ == '__main__':
#     train_iter, test_iter, val_iter, config = pre.get_dataiter()
#     transM = tfui.TRANSFORMER(config).to(config.device)
#
#     for data in train_iter:
#         user_feature, item_feature = transM(data)
