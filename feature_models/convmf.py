import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class ConvMF(nn.Module):
    def __init__(self, config):
        super(ConvMF, self).__init__()
        self.config = config
        self.config.num_feature = 1

        self.user_net = CNNNet(config)
        self.item_net = CNNNet(config)

    def forward(self, data):
        user_id, item_id, user2itemList, item2userList, rating, user_all_summary, item_all_summary = data
        user_all_summary, user_id, user2itemList = user_all_summary.to(self.config.device), user_id.to(
            self.config.device), user2itemList.to(self.config.device)
        item_all_summary, item_id, item2userList = item_all_summary.to(self.config.device), item_id.to(
            self.config.device), item2userList.to(self.config.device)

        user_feature = self.user_net(user_all_summary)
        item_feature = self.item_net(item_all_summary)

        return user_feature, item_feature

class CNNNet(nn.Module):
    def __init__(self, config):
        # n_filter为卷积核个数
        super(CNNNet, self).__init__()

        self.max_len = config.max_len
        self.emb_dim = config.word_vec_dim
        vanila_dimension = 2*config.feature_dim  # 倒数第二层的节点数
        projection_dimension = config.feature_dim  # 输出层的节点数
        self.qual_conv_set = {}

        '''Embedding Layer'''
        # if init_W is None:
        #     # 最后一个索引为填充的标记文本
        #     # 先尝试使用随机生成的词向量值
        self.embedding = nn.Embedding(config.vocab_size, config.word_vec_dim)

        self.conv1 = nn.Sequential(
            # 卷积层的激活函数
            # 将embedding dimension看做channels数
            nn.Conv1d(config.word_vec_dim, config.filters_num, kernel_size=3),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(config.word_vec_dim, config.filters_num, kernel_size=4),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(config.word_vec_dim, config.filters_num, kernel_size=5),
            nn.ReLU(),
        )

        '''Dropout Layer'''
        self.layer = nn.Linear(config.filters_num*3, vanila_dimension)
        self.dropout = nn.Dropout(config.drop_out)

        '''Projection Layer & Output Layer'''
        self.output_layer = nn.Linear(vanila_dimension, projection_dimension)

    def forward(self, summary):
        """
        b = 1
        :param summary: [1, seqNum, seqLen]
        :return:
        """
        summary = summary.squeeze()

        embeds = self.embedding(summary)

        # 进入卷积层前需要将Tensor第二个维度变成emb_dim，作为卷积的通道数
        embeds_output = embeds.view([1, self.emb_dim, -1])

        # concatenate the tensors    [1, filter_num, seqNum * seqLen]
        x = self.conv1(embeds_output)
        x = F.max_pool1d(x, x.size(2)).squeeze(2)
        y = self.conv2(embeds_output)
        y = F.max_pool1d(y, y.size(2)).squeeze(2)
        z = self.conv3(embeds_output)
        z = F.max_pool1d(z, z.size(2)).squeeze(2)
        flatten = torch.cat((x.view(1, -1), y.view(1, -1), z.view(1, -1)), dim=1)

        out = F.tanh(self.layer(flatten))
        out = self.dropout(out)
        feature = F.tanh(self.output_layer(out))

        return feature.unsqueeze(0)

