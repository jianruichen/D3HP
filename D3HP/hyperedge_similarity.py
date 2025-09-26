from torch.nn.modules.module import Module
import torch.nn.functional as F
from utils import *


class FilterSimilarity(Module):
    def __init__(self, head_number, in_dim, seed, hid_dim=128):
        super(FilterSimilarity, self).__init__()
        torch.manual_seed(seed)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.similarity_weight_node = []
        self.similarity_weight_edge = []
        for i in range(head_number):
            self.similarity_weight_node.append(torch.nn.Linear(in_dim, hid_dim).to(self.device))
            self.similarity_weight_edge.append(torch.nn.Linear(in_dim, hid_dim).to(self.device))
        self.head_number = head_number

    def forward(self, node_embed, edge_embed, subgraph, single_node):
        inci0 = 0
        for i in range(self.head_number):
            new_node_embeddings = self.similarity_weight_node[i](node_embed)
            new_edge_embeddings = self.similarity_weight_edge[i](edge_embed)
            A_embeddings = new_edge_embeddings[subgraph]
            B_embeddings = new_node_embeddings[single_node]
            similarity = F.cosine_similarity(B_embeddings[:, None, :], A_embeddings[None, :, :], dim=2)
            inci0 += similarity
        inci0 /= self.head_number
        data_flattened = inci0.flatten().detach().cpu().numpy()
        # 计算上四分位数和下四分位数
        lower_quartile = np.percentile(data_flattened, 25)
        upper_quartile = np.percentile(data_flattened, 75)
        if upper_quartile < 0:
            upper_quartile = 0
            lower_quartile = 0
        else:
            if lower_quartile < 0:
                lower_quartile = 0
        new_matrix = torch.zeros_like(inci0)
        new_matrix[(inci0 > lower_quartile) & (inci0 < upper_quartile)] = 1
        inci1 = inci0 * new_matrix

        inci = torch.zeros(node_embed.shape[0], edge_embed.shape[0]).to(self.device)
        inci[torch.tensor(single_node)[:, None], torch.tensor(subgraph)] = inci1

        degree = torch.sum(inci, dim=1) + 1
        degree_mid = torch.pow(degree, -1)
        D = torch.diag(degree_mid)
        norm_inci = torch.mm(D, inci)

        return norm_inci
