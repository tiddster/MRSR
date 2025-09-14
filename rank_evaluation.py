from tqdm import tqdm
import math

class RankEvaluation():
    # 意思是每个用户只有一个项目作为测试
    def __init__(self, user_set, pred_list, test_list):
        # pred_list是预测了所有data => 元素构成为dict：{reviewerID:xxx, asin:xxx, pre_overall:xxx, overall:xxx.....}
        # test_list只包含测试的目标项目 => 元素构成为dict：{reviewerID:xxx, asin:xxx, pre_overall:xxx, overall:xxx.....}
        # test 数据集在检索任务中也被称为ground truth数据集，也就是被关注的部分
        
        # 所有物品的评分排序
        self.rank_dict = self.create_rank_dict(user_set, pred_list)
        # 测试物品的评分列表
        self.test_dict = self.create_test_dict(user_set, test_list)
        
        self.user_set = user_set
        self.user_num = len(user_set)
        self.test_num = len(test_list)
        
    def create_rank_dict(self, user_set, pred_list):
        print("-----------排序用户列表--------------")
        user2item_overall_dict = {u:[] for u in user_set}
        for data in pred_list:
            user, item, overall = data["reviewerID"], data["asin"], data["pred_overall"]
            user2item_overall_dict[user].append((item, overall))
        
        rank_dict = {u:[] for u in user_set}
        for user, overall_list in tqdm(user2item_overall_dict.items()):
            rank_list = sorted(overall_list, key=lambda x: x[1], reverse=True)
            rank_dict[user] = [x[0] for x in rank_list]
        
        return rank_dict
    
    def create_test_dict(self, user_set, test_list):
        test_dict = {u:[] for u in user_set}
        for d in test_list:
            user, item = d["reviewerID"], d["asin"]
            test_dict[user].append(item)
        
        return test_dict
        
    
    def HR(self, k=10):
        # test_data_list -> 只需要其中的user和item
        print(f"---------计算HR@{k}---------")
        hr = 0
        # 遍历用户
        for user in self.user_set:
            user_rank_list = self.rank_dict[user]
            user_test_list = self.test_dict[user]
            # 遍历该用户每一个测试物品
            for pos, item in enumerate(user_rank_list[:k]):
                if item in user_test_list:
                    hr += 1
        return hr / self.test_num
    
    def MAP(self, k=10):
        # test_data_list -> 只需要其中的user和item
        print(f"---------计算MAP@{k}---------")
        ap = 0
        # 遍历用户
        for user in self.user_set:
            hr = 0
            ap_user = 0
            user_rank_list = self.rank_dict[user]
            user_test_list = self.test_dict[user]
            # 遍历该用户每一个测试物品
            for pos, item in enumerate(user_rank_list[:k]):
                if item in user_test_list:
                    hr += 1
                    ap_user += hr / (pos+1)
            ap += ap_user / hr if hr != 0 else 0
        return ap / self.user_num
    
    def MRR(self, k=10):
        # test_data_list -> 只需要其中的user和item
        print(f"---------计算MRR@{k}---------")
        mrr = 0
        # 遍历用户
        for user in self.user_set:
            user_rank_list = self.rank_dict[user]
            user_test_list = self.test_dict[user]
            # 遍历该用户每一个测试物品
            for pos, item in enumerate(user_rank_list[:k]):
                if item in user_test_list:
                    mrr += 1/(pos+1)
        return mrr / self.test_num
    
    def NDCG(self, k=10):
        # test_data_list -> 需要其中的user，item，overall
        print(f"---------计算NDCG@{k}---------")
        # 遍历用户
        dcg = 0
        idcg = 0
        # 遍历用户
        for user in self.user_set:
            user_rank_list = self.rank_dict[user]
            user_test_list = self.test_dict[user]
            # 遍历该用户每一个测试物品计算dcg
            for pos, item in enumerate(user_rank_list[:k]):
                if item in user_test_list:
                    dcg += 1 / math.log2((pos+1) + 1)
            # 计算idcg
            for pos in range(len(user_test_list)):
                idcg += 1 / math.log2((pos+1) + 1)
        ndcg = dcg/idcg
        return ndcg
            
            