import torch

from feature_models import narre, mpcn, tarmf, transSummary, deepconn, daml, transEncoder, convmf
from framework.fm.hadamard import Hadamard
from framework.fm.afm import AFM
from framework.fusion import MHAFusionLayer
from framework.fm.lfm import LFM
from framework.fm.fm import FM
import torch.nn as nn


# 因子分解模型
class FMModel(nn.Module):
    def __init__(self, config):
        super(FMModel, self).__init__()

        self.config = config

        # 默认设置
        # afm    lfm    fm
        self.predictionLayerType = config.predictionLayerType
        # mha    concat    product  linear
        self.fusionType = config.fusionType
        self.fusionLayer = None
        featureLayer = None

        # 根据fusionLayer中的不同融合操作调整feature_dim = after_fusion_dim
        self.config.after_fusion_dim = 2 * config.num_feature * config.id_emb_dim

        # 对每个模型进行特殊设置
        if config.model_name == "transSummary":
            featureLayer = transSummary.TRANSFORMER
            self.fusionLayer = MHAFusionLayer(config).to(config.device)

        if config.model_name == "transEncoder":
            featureLayer = transEncoder.TRANSFORMER
            self.fusionLayer = MHAFusionLayer(config).to(config.device)

        elif config.model_name == "narre":
            featureLayer = narre.NARRE
            self.predictionLayerType = "lfm"
            self.fusionType = "product"
            self.config.after_fusion_dim = 1 * config.num_feature * config.id_emb_dim

        elif config.model_name == "mpcn":
            featureLayer = mpcn.MPCN
            self.predictionLayerType = "fm"
            self.fusionType = "concat"

        elif config.model_name == "tarmf":
            featureLayer = tarmf.TARMF
            self.predictionLayerType = "fm"
            self.fusionType = "concat"

        elif config.model_name == "convmf":
            featureLayer = convmf.ConvMF
            self.predictionLayerType = "convmf"
            self.fusionType = "concat"

        elif config.model_name == "deepconn":
            featureLayer = deepconn.DeepCoNN
            self.predictionLayerType = "fm"
            self.fusionType = "concat"

        elif config.model_name == "daml":
            featureLayer = daml.DAML
            self.predictionLayerType = "fm"
            self.fusionType = "concat"

        elif config.model_name == "carl":
            featureLayer = daml.DAML
            self.predictionLayerType = "hadamard"
            self.fusionType = "nothing"

        self.featureLayer = featureLayer(config).to(config.device)

        self.config = config

        print(self.predictionLayerType)
        if self.predictionLayerType== 'afm':
            self.predictionLayer = AFM(config).to(config.device)
        elif self.predictionLayerType == 'lfm':
            self.predictionLayer = LFM(config).to(config.device)
        elif self.predictionLayerType== 'fm':
            self.predictionLayer = FM(config).to(config.device)
        else:
            self.predictionLayer = Hadamard(config).to(config.device)

        self.dropout = nn.Dropout(self.config.drop_out)

    def forward(self, data):
        user_feature, item_feature = self.featureLayer(data)

        if self.fusionType == "mha" or self.fusionType == "encoder":
            fusion_feature = self.fusionLayer(user_feature, item_feature)
            fusion_feature = self.dropout(fusion_feature)
        elif self.fusionType == "concat":
            b, _, dim = user_feature.shape
            user_feature = user_feature.reshape(b, -1)
            item_feature = item_feature.reshape(b, -1)
            fusion_feature = torch.cat([user_feature, item_feature], dim=1)
        elif self.fusionType == "product":
            fusion_feature = user_feature * item_feature
        else:
            b, _, dim = user_feature.shape
            user_feature = user_feature.reshape(b, -1)
            item_feature = item_feature.reshape(b, -1)

        if self.predictionLayerType == "hadamard":
            if self.fusionType == "mha" or self.fusionType == "encoder":
                user_feature, item_feature = torch.split(fusion_feature, fusion_feature.size(1) // 2, dim=1)
            output = self.predictionLayer(user_feature, item_feature)
        else:
            output = self.predictionLayer(fusion_feature, data).squeeze(1)

        return output

