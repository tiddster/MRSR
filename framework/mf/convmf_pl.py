import numpy as np
import torch
from torch import nn

# batch的输入是1 所以可以简化很多计算步骤
class ConvMFLoss(nn.Module):
    def __init__(self, config, reg_u=0.05, reg_v=0.05):
        super(ConvMFLoss, self).__init__()
        self.reg_u = reg_u
        self.reg_v = reg_v
        self.config = config

        self.a = nn.Parameter(torch.randn(1, 1))
        self.b = nn.Parameter(torch.randn(1, 1))

    def forward(self, user_feature, item_feature):
        """
        :param feature: [1,  dim]
        :return:
        """

        # feature: [1, dim]
        V = user_feature
        U = item_feature

        #UU: [1, 1]
        VV = self.a * (V @ V.T)
        UU = self.b * (U @ U.T)

        A = VV - self.reg_u* UU
        A = A.float()
        B = UU - self.reg_v * VV
        B = B.float()

        pred = (A + B) / 2

        loss = self.rmse(pred, rating)

        return loss

    def rmse(self, pred, truth):
        pred = pred.cuda()
        truth = truth.cuda()
        return torch.sqrt(torch.mean(torch.square(pred-truth)))