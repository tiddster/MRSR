import torch
import torch.nn as nn


class Hadamard(nn.Module):
    def __init__(self, config):
        super(Hadamard, self).__init__()
        self.config = config

    def forward(self, user_feature, item_feature):
        """
        :param user_feature:  [b, dim]
        :param item_feature:  [b, dim]
        :return:
        """

        hadamard_p = user_feature * item_feature
        output = torch.sum(hadamard_p, dim=1)
        return output
