import torch
import torch.nn as nn

class SVD_P(nn.Module):
    def __init__(self, config):
        super(SVD_P, self).__init__()
        self.config = config
        self.bu = nn.Parameter(torch.randn(config.user_num))
        self.bi = nn.Parameter(torch.randn(config.item_num))

        self.avg_rating = config.avg_rating

        self.Ru = config.rating_matrix
        self.Ru[self.Ru > 0] = 1
        self.Ru[self.Ru <= 0] = 0
        RU_width = config.rating_matrix.shape[1]
        sum_vector = torch.ones((RU_width, 1))
        self.Ru = nn.Parameter(torch.tensor((self.Ru @ sum_vector) / (RU_width ** 0.5)))

    def forward(self, u_features, v_features, data):
        user_id, item_id, _, _, _, _, _ = data
        user_id = user_id.to(self.config.device)
        item_id = item_id.to(self.config.device)

        Ru = self.Ru[user_id].to(self.config.device)

        predicted = ((u_features + Ru) @ v_features.T).to(self.config.device)
        pred = self.avg_rating + self.bu[user_id] + self.bi[item_id] + predicted
        return pred
