import torch
from numpy.random import RandomState
from torch import nn


class IDEmd(nn.Module):
    def __init__(self, config):
        super(IDEmd, self).__init__()
        self.config = config
        self.n_users = config.user_num
        self.n_items = config.item_num
        self.n_factors = config.feature_dim

        self.user_embeddings = nn.Embedding(config.user_num, config.feature_dim)
        self.item_embeddings = nn.Embedding(config.item_num, config.feature_dim)

    def init_params(self):
        nn.init.xavier_normal_(self.user_embeddings.weight)
        nn.init.xavier_normal_(self.item_embeddings.weight)

    def forward(self, data):
        user_id, item_id, _, _, _, _, _ = data
        user_id = user_id.to(self.config.device)
        item_id = item_id.to(self.config.device)

        user_feature = self.user_embeddings(user_id)
        item_feature = self.item_embeddings(item_id)

        return user_feature, item_feature
