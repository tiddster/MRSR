import torch
import torch.nn as nn
import torch.nn.functional as F


# 基于多头注意力的融合
class MHAFusionLayer(nn.Module):
    '''
    混合层：将user_feature和item_feature关联起来
    '''

    def __init__(self, config):
        super(MHAFusionLayer, self).__init__()

        self.config = config

        if config.fusionType == "mha":
            print("mha")
            self.attn = MutiHeadAttention(config.feature_dim, config.num_heads)
        elif config.fusionType == "encoder":
            print("encoder")
            self.attn = SelfAtt(config.feature_dim, config.num_heads)

        self.linear = nn.Linear(config.after_fusion_dim, config.after_fusion_dim)
        self.drop_out = nn.Dropout(0.5)

        nn.init.uniform_(self.linear.weight, -0.1, 0.1)
        nn.init.constant_(self.linear.bias, 0.1)

    def forward(self, user_feature, item_feature):
        """
        b=1
        :param user_feature: [b, 2, dim]
        :param item_feature: [b, 2, dim]
        :return:
        """
        if self.config.fusionType == "mha":
            att_user_out, att_item_out = self.attn(user_feature, item_feature)
        else:
            output = self.attn(user_feature, item_feature)
            att_user_out, att_item_out = torch.split(output, output.size(1) // 2, dim=1)

        # att_user_out: [1, 2, 64]
        # att_item_out: [1, 2, 64]
        # att_user_out, att_item_out = torch.split(output, output.size(1) // 2, dim=1)

        user_feature = att_user_out + user_feature
        item_feature = att_item_out + item_feature

        # [1, 2 * dim]
        user_feature = user_feature.reshape(user_feature.size(0), -1)
        item_feature = item_feature.reshape(item_feature.size(0), -1)

        # output: [1, 2 * 2 * dim]
        output = torch.cat([user_feature, item_feature], dim=1)
        return output


class SelfAtt(nn.Module):
    '''
    self attention for interaction
    '''

    def __init__(self, dim, num_heads):
        super(SelfAtt, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(dim, num_heads, dim, 0.4)
        self.encoder = nn.TransformerEncoder(self.encoder_layer, 2)

    def forward(self, user_feature, item_feature):
        """
        b = 1
        :param user_feature:  [b, 2, dim]
        :param item_feature:  [b, 2, dim]
        :return:
        """

        # feature: [1, 2, dim]
        feature = torch.cat([user_feature, item_feature], dim=1).permute(1, 0, 2)
        output = self.encoder(feature)

        # output: [1, 4, dim]
        output = output.permute(1, 0, 2)
        return output


class MutiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super(MutiHeadAttention, self).__init__()
        self.MTHList1 = nn.ModuleList(
            [nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True) for _ in range(2)])
        self.LinearList1 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.layerNorm11 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.layerNorm21 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])

        self.MTHList2 = nn.ModuleList(
            [nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True) for _ in range(2)])
        self.LinearList2 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.layerNorm21 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.layerNorm22 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])

        self.init_params()

    def init_params(self):
        for linear in self.LinearList1:
            nn.init.uniform_(linear.weight, -0.1, 0.1)
            nn.init.constant_(linear.bias, 0.1)
        for linear in self.LinearList2:
            nn.init.uniform_(linear.weight, -0.1, 0.1)
            nn.init.constant_(linear.bias, 0.1)

    def forward(self, user_feature, item_feature):
        ori_user_feature = user_feature
        ori_item_feature = item_feature
        for mthModel, ffModel, layerNorm1, layerNorm2 in zip(self.MTHList1, self.LinearList1, self.layerNorm11, self.layerNorm21):
            user_feature, _ = mthModel(user_feature, item_feature, item_feature)
            user_feature = layerNorm1(ori_user_feature + user_feature)
            user_feature = ffModel(user_feature)
            user_feature = layerNorm2(ori_user_feature + user_feature)

        for mthModel, ffModel, layerNorm1, layerNorm2 in zip(self.MTHList2, self.LinearList2, self.layerNorm21, self.layerNorm22):
            item_feature, _ = mthModel(item_feature, user_feature, user_feature)
            item_feature = layerNorm1(ori_item_feature + item_feature)
            item_feature = ffModel(item_feature)
            item_feature = layerNorm2(ori_item_feature + item_feature)

        return user_feature, item_feature
