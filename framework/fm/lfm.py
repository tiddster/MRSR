import torch.nn as nn
import torch

class LFM(nn.Module):

    def __init__(self, config):
        super(LFM, self).__init__()
        self.config = config
        self.dim = config.after_fusion_dim
        self.fc = nn.Linear(config.feature_dim, 1)

        self.b_users = nn.Parameter(torch.randn(config.user_num, 1))
        self.b_items = nn.Parameter(torch.randn(config.item_num, 1))

        self.init_params()

    def init_params(self):
        nn.init.uniform_(self.fc.weight, a=-0.1, b=0.1)
        nn.init.uniform_(self.fc.bias, a=0.5, b=1.5)
        nn.init.uniform_(self.b_users, a=0.5, b=1.5)
        nn.init.uniform_(self.b_items, a=0.5, b=1.5)

    def rescale_sigmoid(self, score, a, b):
        return a + torch.sigmoid(score) * (b - a)

    def forward(self, feature, data):
        user_id, item_id, user2itemList, item2userList, rating, user_all_summary, item_all_summary = data
        # return self.rescale_sigmoid(self.fc(feature), 1.0, 5.0) + self.b_users[user_id] + self.b_items[item_id]
        fc_output = self.fc(feature)
        return fc_output + self.b_users[user_id] + self.b_items[item_id]