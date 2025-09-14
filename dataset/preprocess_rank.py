import json
import random
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from transformers import BertTokenizer

from config import Config
#from dataset import json_pre

pathType = 0 # 1
filename = "Musical_Instruments_5"
# Automotive_5
# Automotive_5_Gen_Summary
# Amazon_Fashion
# Grocery_and_Gourmet_Food_10
# Musical_Instruments_5
# Musical_Instruments_5_Gen_Summary
# Amazon_Instant_Video_10
# Office_Products_5
# Office_and_School_Supplies
# Toys_and_Games_10
# 2019
# 2020

BERT_PATH = "K:\\_Dataset\\Bert-uncased"
tokenizer = BertTokenizer.from_pretrained(BERT_PATH)

dataset_name = "amazon_review"
# amazon_review  amazon_summary  yelp_review  yelp_summary
dataset_keys = {
    "amazon_review":["reviewText", "reviewerID", "asin", "overall", f"K:\\_Dataset\\Amazon\\{filename}.json"],
    "amazon_summary":["summary", "reviewerID", "asin", "overall", f"K:\\_Dataset\\Amazon\\{filename}.json"],
    "yelp_review":["text", "user_id", "business_id", "stars", f"K:\\_Dataset\\YELP\\5_score\\yelp_academic_dataset_review_{filename}.json"],
    "yelp_summary":["summary", "user_id", "business_id", "stars", f"K:\\_Dataset\\YELP\\5_score\\yelp_academic_dataset_review&summary_{filename}.json"]
}

summaryKey,userKey,itemKey,ratingKey,PATH = dataset_keys[dataset_name]


class PreProcess():
    def __init__(self):

        self.avg_rating = None
        self.rating_matrix = None
        self.user_dict = None
        self.item_dict = None
        self.user_set = None
        self.item_set = None

        self.train_data_list = None
        self.val_data_list = None
        self.test_data_list = None
        # self.val_data_list = None

        self.max_sum_len = None
        self.avg_sum_len = None

        self.data_list = self.read_json()
        self.data_list_len = len(self.data_list)

        self.user2item_num = None

    # ---------------------------------------------------------------------------
    # 读取AutoMotive的数据, 输出summary和用户id
    def read_json(self):
        print("-----读取数据-----")
        with open(PATH, 'r', encoding='utf-8') as fp:
            data_list = []
            for line in fp.readlines():
                json_data = json.loads(line)
                data_list.append(json_data)
        return data_list

    # 计算数据长度的CDF,若大于阈值则输出该长度
    def CDF_length(self, length_list):
        length_dict = Counter(length_list)
        cdf_list = sorted(length_dict.items(), key=lambda x:x[0], reverse=False)
        thrsh = 0.9

        cnt = 0
        for c in cdf_list:
            k, v = c
            cnt += v
            if cnt / len(length_list) >= thrsh:
                return k

    # -----------------------------------1---------------------------------------
    # 将summary转换为id并加上padding
    def build_summary_tokens_id(self):
        print("-----转换summary-----")
        data_list = self.data_list

        summary_total_len = 0
        max_sum_len = 0

        # length_count = [0 for _ in range(50)]
        length_list = []
        for data in data_list:
            summary = data[summaryKey]
            sum_tokens = tokenizer.tokenize(summary)
            summary_total_len += len(sum_tokens)
            length_list.append(len(sum_tokens))
            # length_count[len(sum_tokens)//100] += 1
            max_sum_len = max(max_sum_len, len(sum_tokens))
        # print(length_count)

        self.avg_sum_len = summary_total_len // len(data_list)
        self.max_sum_len = max_sum_len

        # aim_sum_len = (self.max_sum_len + self.avg_sum_len) // 2
        aim_sum_len = 200
        # aim_sum_len = self.CDF_length(length_list)
        print(aim_sum_len)

        for i in range(len(data_list)):
            summary = data_list[i][summaryKey].lower()
            sum_tokens = tokenizer.tokenize(summary)
            if len(sum_tokens) < aim_sum_len:
                sum_tokens = sum_tokens + ['[SEP]'] + ['[PAD]'] * (aim_sum_len - len(sum_tokens))
            else:
                sum_tokens = sum_tokens[:aim_sum_len] + ['[SEP]']
            sum_tokens = ['[CLS]'] + sum_tokens
            sum_token_ids = tokenizer.convert_tokens_to_ids(sum_tokens)

            data_list[i]["summary_id"] = sum_token_ids

    # ------------------------------------2--------------------------------------
    # 将用户id, 商品id整理成set_list和dict, 并将所有id, rating整理成int形式, 更新data
    def build_id_info(self):
        print("-----建立id data-----")
        data_list = self.data_list

        item_set = []
        user_set = []
        for data in data_list:
            user_set.append(data[userKey])
            item_set.append(data[itemKey])

        self.item_set = list(set(item_set))
        self.user_set = list(set(user_set))
        self.item_dict = {item_id: i for i, item_id in enumerate(self.item_set)}
        self.user_dict = {user_id: i for i, user_id in enumerate(self.user_set)}

        for i in range(len(data_list)):
            item_id = data_list[i][itemKey]
            item_id = self.item_dict[item_id]
            user_id = data_list[i][userKey]
            user_id = self.user_dict[user_id]

            rating = int(data_list[i][ratingKey])
            sum_token_ids = data_list[i]["summary_id"]
            # data_list[i]["user_id"] = user_id
            # data_list[i]["item_id"] = item_id
            # data_list[i]["rating"] = int(data_list[i]["overall"])

            # data_list 被更新成这样
            self.data_list[i] = {
                "user_id": user_id,
                "item_id": item_id,
                "rating": rating,
                "summary_ids": sum_token_ids
            }

    # ----------------------------------3----------------------------------------
    # 根据用户id，商品id整理相应的summary
    def build_specific_summary(self):
        print("-----检索用户和物品对应的评论-----")
        user_all_summary = {user_id: [] for user_id in self.user_dict.values()}
        item_all_summary = {item_id: [] for item_id in self.item_dict.values()}
        print("-----检索该用户评论过的所有物品-----")
        user2itemList = {user_id: [] for user_id in self.user_dict.values()}
        print("-----检索该物品被评论过的所有用户-----")
        item2userList = {item_id: [] for item_id in self.item_dict.values()}

        for i, data in enumerate(self.data_list):
            summary_ids = data['summary_ids']
            user_id = data['user_id']
            item_id = data['item_id']
            rating = data['rating']

            if pathType == 1:
                user_all_summary[user_id] = list(summary_ids)
                if rating == 1:
                    if summary_ids not in item_all_summary[item_id]:
                        item_all_summary[item_id].append(summary_ids)

                    user2itemList[user_id].append(item_id)
                    item2userList[item_id].append(user_id)

            elif pathType == 0:
                user_all_summary[user_id].append(summary_ids)
                item_all_summary[item_id].append(summary_ids)

                user2itemList[user_id].append(item_id)
                item2userList[item_id].append(user_id)

        for i, data in enumerate(self.data_list):
            user_id = data['user_id']
            item_id = data['item_id']

            self.data_list[i]["user_all_summary"] = user_all_summary[user_id]
            self.data_list[i]["item_all_summary"] = item_all_summary[item_id]

            self.data_list[i]["user2itemList"] = user2itemList[user_id]
            self.data_list[i]["item2userList"] = item2userList[item_id]

        # 每一个user有多少item
        self.user2item_num = {user: len(item_list) for user, item_list in user2itemList.items()}

    # # ----------------------------------4---------------------------------------
    # # 若batch_size = 1, 则通过该函数将每一个all_summary中的summary统一
    # def balance_summary_len(self):
    #     print("-----统一summary长度-----")
    #     for i, data in enumerate(self.data_list):
    #         # 统一user_all_summary的长度
    #         user_all_summary = self.data_list[i]["user_all_summary"]
    #         user_sum_max_len = 0
    #         user_sum_avg_len = 0
    #         for summary in user_all_summary:
    #             user_sum_avg_len += len(summary)
    #             user_sum_max_len = max(len(summary), user_sum_max_len)
    #         user_sum_avg_len = user_sum_avg_len // len(user_all_summary)
    #
    #         for i, summary_ids in enumerate(user_all_summary):
    #             if len(summary_ids) < user_sum_max_len:
    #                 user_all_summary[i] = [101] + summary_ids + [102] + [100] * (user_sum_max_len - len(summary_ids))
    #             else:
    #                 user_all_summary[i] = [101] + summary_ids[:user_sum_max_len] + [102]
    #
    #         self.data_list[i]["user_all_summary"] = user_all_summary
    #
    #         # 统一item_all_summary的长度
    #         item_all_summary = self.data_list[i]["item_all_summary"]
    #         item_sum_max_len = 0
    #         item_sum_avg_len = 0
    #         for summary in item_all_summary:
    #             item_sum_avg_len += len(summary)
    #             item_sum_max_len = max(len(summary), item_sum_max_len)
    #         item_sum_avg_len = item_sum_avg_len // len(item_all_summary)
    #
    #         for i, summary_ids in enumerate(item_all_summary):
    #             if len(summary_ids) < item_sum_max_len:
    #                 item_all_summary[i] = [101] + summary_ids + [102] + [100] * (item_sum_max_len - len(summary_ids))
    #             else:
    #                 item_all_summary[i] = [101] + summary_ids[:item_sum_max_len] + [102]
    #
    #         self.data_list[i]["item_all_summary"] = item_all_summary

    # # ----------------------------------5---------------------------------------
    # # 数据集不平衡，比例为 542 606 1430 3967 13928
    # def balance_dataset(self):
    #     # 输出数据集的数量
    #     one, two, three, four, five = 0, 0, 0, 0, 0
    #     max_num = 2000  #控制一下数据集的大小
    #     new_data_list = []
    #     for data in self.data_list:
    #         rating = data["rating"]
    #         if rating == 1:
    #             for _ in range(3):
    #                 new_data_list.append(data)
    #                 one += 1
    #         elif rating == 2:
    #             for _ in range(2):
    #                 new_data_list.append(data)
    #                 two += 1
    #         elif rating == 3:
    #             for _ in range(1):
    #                 new_data_list.append(data)
    #                 three += 1
    #         elif rating == 4 and four < max_num:
    #             for _ in range(3):
    #                 new_data_list.append(data)
    #                 four += 1
    #         elif rating == 5 and five < max_num+100:
    #             new_data_list.append(data)
    #             five += 1
    #     self.data_list = new_data_list
    #     print(one, two, three, four, five)

    # ----------------------------------6---------------------------------------
    # 划分数据集
    def split_train_test(self):
        self.user2item_num_cnt = {u: 0 for u in self.user_set}
        self.test_data_list = []
        other_data_list = self.data_list.copy()
        for tgt_overall in [5.0, 4.0, 3.0, 2.0, 1.0]:
            print(f"---检索{tgt_overall}---")
            for data in other_data_list:
                reivewID = data["reviewerID"]
                asin = data["asin"]
                overall = data["overall"]

                now_num = self.user2item_num_cnt[reivewID]
                tgt_num = self.user2item_num[reivewID]
                if overall == tgt_overall and now_num <= int(tgt_num * 0.1):
                    self.user2item_num_cnt[reivewID] += 1
                    self.test_data_list.append(data)
                    other_data_list.remove(data)
        print("---划分并写入数据集---")
        random.shuffle(other_data_list)
        data_len = len(other_data_list)
        train_len = int(data_len * 8 / 9)

        self.train_data_list = other_data_list[:train_len]
        self.val_data_list = other_data_list[train_len:]
        # self.val_data_list = self.data_list[train_len + test_len:]

    # ----------------------------------7---------------------------------------
    # 生成评分矩阵
    def get_rating_matrix(self):
        all_rating = 0

        num_user, num_item = len(self.user_set), len(self.item_set)
        self.rating_matrix = torch.zeros(num_user, num_item).float()
        for data in self.data_list:
            user_id = data["user_id"]
            item_id = data["item_id"]
            self.rating_matrix[user_id][item_id] = data["rating"]

            all_rating += data["rating"]

        self.avg_rating = all_rating / len(self.data_list)


    # 总操作
    def main_preprocess(self):
        self.build_summary_tokens_id()
        self.build_id_info()
        self.build_specific_summary()
        self.split_train_test()
        self.get_rating_matrix()


class AutomotiveDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __getitem__(self, index):
        data = self.data_list[index]

        user_id = torch.tensor([data['user_id']]).long()
        item_id = torch.tensor([data['item_id']]).long()
        user2itemList = torch.tensor(data['user2itemList']).long()
        item2userList = torch.tensor(data['item2userList']).long()
        rating = torch.tensor([data['rating']]).long()
        user_all_summary = torch.tensor(data['user_all_summary']).long()
        item_all_summary = torch.tensor(data['item_all_summary']).long()

        return user_id, item_id, user2itemList, item2userList, rating, user_all_summary, item_all_summary

    def __len__(self):
        return len(self.data_list)


def get_dataiter():
    p = PreProcess()
    p.main_preprocess()
    print(p.data_list[0])
    config = init_config(p)

    train_dataset = AutomotiveDataset(p.train_data_list)
    test_dataset = AutomotiveDataset(p.test_data_list)
    # val_dataset = AutomotiveDataset(p.val_data_list)

    train_iter = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=4)
    test_iter = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)
    # val_iter = DataLoader(val_dataset, batch_size=1, shuffle=False)

    return train_iter, test_iter, config, p.rating_matrix


def init_config(p):
    config = Config()
    config.user_num = len(p.user_dict)
    config.item_num = len(p.item_dict)
    config.data_list = p.data_list
    config.BERT_PATH = BERT_PATH
    config.max_len = p.max_sum_len
    config.avg_rating = p.avg_rating
    config.rating_matrix = p.rating_matrix
    config.filename = filename
    config.summaryKey = summaryKey
    config.data_list_len = p.data_list_len
    print(config.user_num, config.item_num, p.avg_sum_len)

    return config