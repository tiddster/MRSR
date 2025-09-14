import torch
from torch import nn
import torch.nn.functional as F


class LocalAttention(nn.Module):
    # As the paper in DAML the attention feature is the conv feature
    def __init__(self, word_vec_dim, att_conv_size):
        super(LocalAttention, self).__init__()
        self.att_feature_i = nn.Conv1d(
            in_channels=word_vec_dim,
            out_channels=1,
            kernel_size=att_conv_size,
            stride=1,
            padding=att_conv_size // 2
        )
        self.att_feature_u = nn.Conv1d(
            in_channels=word_vec_dim,
            out_channels=1,
            kernel_size=att_conv_size,
            stride=1,
            padding=att_conv_size // 2
        )
        self.bias = 0.1

    def forward(self, u_emm, i_emm):
        u_fea = self.att_feature_u(u_emm.permute(0, 2, 1))
        i_fea = self.att_feature_u(i_emm.permute(0, 2, 1))
        # (batch_size, 1, review_length)

        u_fea = torch.sigmoid(u_fea + self.bias)
        i_fea = torch.sigmoid(i_fea + self.bias)

        att_u = u_emm * u_fea.permute(0, 2, 1)
        att_i = i_emm * i_fea.permute(0, 2, 1)
        # (batch_size, review_length, word_vec_dim)
        return att_u, att_i


class MutualAttention(nn.Module):
    def __init__(self, filter_size, word_vec_dim, conv_kernel_num):
        super(MutualAttention, self).__init__()
        self.conv_u = nn.Conv1d(
            in_channels=word_vec_dim,
            out_channels=conv_kernel_num,
            kernel_size=filter_size + 1,
            stride=1,
            padding=filter_size // 2
        )
        self.conv_i = nn.Conv1d(
            in_channels=word_vec_dim,
            out_channels=conv_kernel_num,
            kernel_size=filter_size + 1,
            stride=1,
            padding=filter_size // 2
        )
        self.bias = 0.1

    def forward(self, local_att_u, local_att_i):
        conv_fea_u = self.conv_u(local_att_u.permute(0, 2, 1))
        conv_fea_i = self.conv_i(local_att_i.permute(0, 2, 1))
        # (batch_size,  conv_kernel_num, review_length)
        # (batch_size,  conv_kernel_num, review_length)
        conv_fea_u = torch.mean(conv_fea_u, dim=0).unsqueeze(0)
        conv_fea_i = torch.mean(conv_fea_i, dim=0).unsqueeze(0)
        distance = self.get_distance(conv_fea_u, conv_fea_i)
        i_att = F.softmax(distance, dim=1)
        u_att = F.softmax(distance, dim=1)

        return u_att, i_att

    def get_distance(self, conv_fea_u, conv_fea_i):
        conv_sub = torch.sub(conv_fea_u, conv_fea_i)
        conv_pow = torch.pow(conv_sub, 2)
        conv_sum = torch.sum(conv_pow, dim=1)
        return torch.sqrt(conv_sum)


class Flatten(nn.Module):

    def forward(self, x):
        x = x.transpose(1,2)
        return x


class DAML(nn.Module):
    def __init__(self, config):
        super(DAML, self).__init__()
        self.config = config
        self.config.num_feature = 2

        self.review_size = config.vocab_size
        self.local_att = LocalAttention(config.word_vec_dim, config.kernel_size)
        self.mutual_att = MutualAttention(config.filters_num, config.word_vec_dim, config.kernel_size)
        self.id_embedding_u = nn.Embedding(config.user_num, config.feature_dim)
        self.id_embedding_i = nn.Embedding(config.item_num, config.feature_dim)
        self.text_embedding = nn.Embedding(config.vocab_size, config.word_vec_dim)
        self.conv_u = nn.Sequential(
            nn.Conv1d(  # input shape (batch_size, review_size, word_vec_dim)
                in_channels=config.word_vec_dim,
                out_channels=config.kernel_size,
                kernel_size=config.filters_num,
                padding=(config.filters_num - 1) // 2
            )
        )
        self.linear_u = nn.Sequential(
            nn.ReLU(),
            Flatten(),
            nn.Linear(config.kernel_size, config.feature_dim)
        )
        self.conv_i = nn.Sequential(
            nn.Conv1d(
                in_channels=config.word_vec_dim,
                out_channels=config.kernel_size,
                kernel_size=config.filters_num,
                padding=(config.filters_num - 1) // 2
            ),
        )
        self.linear_i = nn.Sequential(
            nn.ReLU(),
            Flatten(),
            nn.Linear(config.kernel_size, config.feature_dim)
        )

    def forward(self, data):
        # batch = 1
        # user_all_summary: [batch_size , num, length]
        user_id, item_id, user2itemList, item2userList, rating, user_all_summary, item_all_summary = data
        user_all_summary, user_id, user2itemList = user_all_summary.to(self.config.device), user_id.to(self.config.device), user2itemList.to(self.config.device)
        item_all_summary, item_id, item2userList = item_all_summary.to(self.config.device), item_id.to(self.config.device), item2userList.to(self.config.device)

        batch_size, seqNum, seqLen = user_all_summary.shape
        # user_all_summary: [num, length]
        u_text = user_all_summary.squeeze(0)
        i_text = item_all_summary.squeeze(0)

        # u_text: [num, length, dim]
        u_text = self.text_embedding(u_text)
        i_text = self.text_embedding(i_text)

        _, _, dim = u_text.shape

        local_att_u, local_att_i = self.local_att(u_text, i_text)
        mutual_att_u, mutual_att_i = self.mutual_att(local_att_u, local_att_i)
        # pools_u: [1, dim, num]
        pools_u, pools_i = self.pool_mean(local_att_u * mutual_att_u.unsqueeze(2),
                                          local_att_i * mutual_att_i.unsqueeze(2))

        # pools_u: [1, dim, num]
        pools_u = pools_u.reshape(1, dim, -1)
        pools_i = pools_i.reshape(1, dim, -1)

        # mutual_att_u: [1, dim, size]
        user_latent = self.conv_u(pools_u)
        item_latent = self.conv_i(pools_i)
        user_latent = self.linear_u(F.max_pool1d(user_latent, user_latent.size(2)))
        item_latent = self.linear_i(F.max_pool1d(item_latent, item_latent.size(2)))

        # [1, dim]
        u_ids = self.id_embedding_u(user_id)
        i_ids = self.id_embedding_i(item_id)
        user_latent += u_ids
        item_latent += i_ids

        return user_latent, item_latent

    def pool_mean(self, pool_u, pool_i):
        return torch.mean(pool_u, dim=0), torch.mean(pool_i, dim=0)