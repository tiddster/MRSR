import torch
class Config():
    def __init__(self):
        self.data_list_len = 0

        self.summaryKey = ""
        self.max_len = 0

        # 梯度累加 用于模拟batch
        self.batch_size = 1

        self.num_heads = 2    # 多头注意力的头数
        self.num_feature = 1

        """
        transSummary: 256 4
        transEncoder:
        narre: dim=32 word_vec=300 filter_num=100  kernel_size=5
        mpcn:  num_heads=2  dim = 50
        deepconn: word_vec_dim = 300  kernel_size = 3  filters_num = 100  dim = 50 
        daml: dim = 200  kernel_size = 5  filters_num = 16
        carl: dim = 15  kernel_size = 5  filters_num = 16 daml中不要fm
        
        convmf: word_vec_dim = 200   filters_num = 100  feature_dim=50  predictionLayerType = convmf fusionType = concat
        pmf: dim = 30
        svd:  dim = 30
        svdp:  dim = 30
        tarmf: kernel_size = 5   filters_num = 16   dim = 128
        """
        self.model_name = "transSummary"

        # mha   encoder  concat   product  nothing
        self.fusionType = "concat"
        # afm    lfm    fm   pmf   convmf   hadamard
        self.predictionLayerType = 'afm'
        # fm   mf
        self.recommendType = "fm"
        self.lossType = "rmse"  # "rmse" or "mae"

        self.vocab_size = 30522  # 词典大小
        self.dim_V = 20
        self.feature_dim = 16 # 特征的维度
        self.word_vec_dim = 16
        self.id_emb_dim = 16  # id嵌入层维度
        self.after_fusion_dim = self.id_emb_dim * self.num_feature * 2

        self.kernel_size = 5
        self.filters_num = 16

        self.data_list = None
        self.user_num = 0  # 用户的数量
        self.item_num = 0  # 评论数量
        self.avg_rating = 0
        self.rating_matrix = None
        self.filename = None
        # self.max_sum_len = 0 # 最大summary长度
        # self.avg_sum_len = 0 # 平均summary长度

        self.self_att = True  # 是否在混合层中使用自注意力层
        self.use_word_embedding = False  # 是否使用预训练的词嵌入层

        self.lr = 3e-3
        self.weight_decay = 1e-3
        self.drop_out = 0.5

        self.r_id_merge = 'else'
        self.ui_merge = 'add'
        self.BERT_PATH = ""

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(torch.cuda.get_device_name())