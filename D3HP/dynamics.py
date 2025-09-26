import math
import torch
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from utils import *
from layers import GraphConvolution


class DynamicProcess(Module):
    def __init__(self, head_number, in_dim, seed, hid_dim=128):
        super(DynamicProcess, self).__init__()
        torch.manual_seed(seed)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.similarity_weight = []
        for i in range(head_number):
            self.similarity_weight.append(torch.nn.Linear(in_dim, hid_dim).to(self.device))
        self.head_number = head_number
        self.gcn = GraphConvolution(128, 128, seed).to(self.device)

    def forward(self, embeddings, subgraph, alpha, ori_adj):
        adj0 = 0
        for i in range(self.head_number):
            new_embeddings = self.similarity_weight[i](embeddings)
            A_embeddings = new_embeddings[subgraph]
            similarity = F.cosine_similarity(A_embeddings.unsqueeze(1), new_embeddings.unsqueeze(0), dim=2)
            adj0 += similarity
        adj0 /= self.head_number
        data_flattened = adj0.flatten().detach().cpu().numpy()
        # 计算上四分位数和下四分位数
        lower_quartile = np.percentile(data_flattened, 25)
        upper_quartile = np.percentile(data_flattened, 75)
        if upper_quartile < 0:
            upper_quartile = 0
            lower_quartile = 0
        else:
            if lower_quartile < 0:
                lower_quartile = 0
        new_matrix = torch.zeros_like(adj0)
        new_matrix[(adj0 > lower_quartile) & (adj0 < upper_quartile)] = 1
        adj1 = adj0 * new_matrix

        # 将A扩充为大矩阵
        adj = torch.zeros(embeddings.shape[0], embeddings.shape[0]).to(self.device)
        adj[subgraph, :] = adj1

        degree = torch.sum(adj + torch.eye(adj.shape[0]).to(self.device), dim=1)
        degree_mid = torch.pow(degree, -0.5)
        D = torch.diag(degree_mid)
        # norm_adj = torch.mm(torch.mm(D, adj), D)
        # embeddings = self.gcn(embeddings, norm_adj + ori_adj)
        lap = torch.eye(adj.shape[0]).to(self.device) - torch.mm(torch.mm(D, adj), D)
        temp = torch.randn(adj.shape[0]).resize(adj.shape[0], 1).to(self.device)
        a = temp * torch.ones(embeddings.shape[0], embeddings.shape[1]).to(self.device)  # math.pi *
        embeddings = alpha * embeddings + torch.sin(torch.mm(lap, embeddings - a))

        return embeddings
