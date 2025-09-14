from torch import nn

from feature_models import tarmf, convmf, idemd
from framework.mf import pmf_pl, svd, svd_plus, convmf_pl


class MFModel(nn.Module):
    def __init__(self, config):
        super(MFModel, self).__init__()

        self.config = config

        featureLayer = None
        predictLayer = None

        if config.model_name == "tarmf":
            print("tarmf")
            featureLayer = tarmf.TARMF
        elif config.model_name == "convmf":
            print("convmf")
            featureLayer = convmf.ConvMF
        elif config.model_name == "pmf" or config.model_name == "svd" or config.model_name == "svdp":
            print("emb")
            featureLayer = idemd.IDEmd

        if config.predictionLayerType == "pmf" or config.predictionLayerType == "convmf":
            print("pmf")
            predictLayer = pmf_pl.PMF
        elif config.predictionLayerType == "svd":
            print("svd")
            predictLayer = svd.SVD
        elif config.predictionLayerType == "svdp":
            print("svdp")
            predictLayer = svd_plus.SVD_P

        self.featureLayer = featureLayer(config).to(config.device)
        self.predictLayer = predictLayer(config).to(config.device)

    def forward(self, rating_matrix, data):
        user_feature, item_feature = self.featureLayer(data)
        user_feature = user_feature.squeeze(1)
        item_feature = item_feature.squeeze(1)

        pred = self.predictLayer(user_feature, item_feature, data)
        return pred