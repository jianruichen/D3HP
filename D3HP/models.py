from hyperedge_similarity import *
from dynamics import DynamicProcess
import torch.nn as nn
from layers import GraphConvolution


class GCN(nn.Module):
    def __init__(self, nodes, nfeat, nhid1, noutput, dropout, n_feature, n_hidden1, n_output, seed, hyperedge_head_number, head_number, alpha, gcn_hid_layer_number):
        super(GCN, self).__init__()
        torch.manual_seed(seed)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.gc_edge0 = GraphConvolution(nfeat, nhid1, seed)
        self.gc_node0 = GraphConvolution(nhid1, nhid1, seed)
        self.n_e_similarity0 = FilterSimilarity(hyperedge_head_number, nfeat, seed, nhid1)

        self.gc1 = GraphConvolution(nfeat, nhid1, seed)
        self.gcn = []
        for i in range(gcn_hid_layer_number):
            self.gcn.append(GraphConvolution(nhid1, nhid1, seed).to(self.device))

        self.node_similarity1 = DynamicProcess(head_number, nhid1, seed, 128)
        self.node_similarity = []
        for i in range(gcn_hid_layer_number):
            self.node_similarity.append(DynamicProcess(head_number, nhid1, nhid1, 128))

        self.dropout = dropout
        self.sm = nn.Sigmoid()
        self.alpha = alpha
        self.gcn_hid_layer_number = gcn_hid_layer_number

        self.hidden1 = torch.nn.Linear(n_feature, 128)
        self.predict = torch.nn.Linear(128, n_output)

        self.initial_state_matrix1 = torch.nn.Embedding(nodes, nfeat)
        self.initial_state_matrix_high = torch.nn.Embedding(nodes, nfeat)

        self.map1 = torch.nn.Linear(128, 64)
        self.map2 = torch.nn.Linear(64, 128)

    def forward_hyperedge(self, incidence_trans, subgraph, single_node):
        x0 = self.initial_state_matrix_high.weight
        x_edge = self.gc_edge0(x0, incidence_trans)  # 点---->边
        x_edge = F.dropout(x_edge, self.dropout, training=self.training)
        new_incidence1 = self.n_e_similarity0(x0, x_edge, subgraph, single_node)#

        x_node = self.gc_node0(x_edge, new_incidence1)   # 边---->点

        return x0 + (1/2) * x_node

    def forward_dynamic(self, adj_matrix, subgraph, model):
        x0 = self.initial_state_matrix1.weight.to(self.device)
        if self.gcn_hid_layer_number == 0:
            x1 = self.gc1(x0, adj_matrix)
            x2 = self.node_similarity1(x1, subgraph, self.alpha, adj_matrix)
            return x0 + (1/2) * x1 + (1/3) * x2
        else:
            x1 = self.gc1(x0, adj_matrix)
            x2 = self.node_similarity1(x1, subgraph, self.alpha, adj_matrix)
            x2_list = [0.5 * x2]
            for i in range(self.gcn_hid_layer_number):
                x2 = self.gcn[i](x2, adj_matrix)
                x2 = self.node_similarity[i](x2,  subgraph, self.alpha, adj_matrix)
                x2_list.append((1 / (i + 3)) * x2)
            total_x2 = sum(x2_list)
            return x0 + total_x2

    def forward2(self, x):
        x0 = F.relu(self.hidden1(x))
        x1 = self.predict(x0)
        return x1

    def mapping(self, x):
        x0 = F.relu(self.map1(x))
        x1 = self.map2(x0)
        return x1


def pooling_method1(ratio, node_feature, pos, neg, simp_num):
    for i in range(simp_num):
        s = node_feature[pos[i]]
        pos_vector = torch.mean(s, dim=0).reshape(1, node_feature.shape[1])
        ratio_neg = []
        for j in range(ratio):
            s2 = node_feature[neg[i * ratio + j]]
            neg_vector = torch.mean(s2, dim=0).reshape(1, node_feature.shape[1])
            ratio_neg.append(neg_vector)
        if i == 0:
            pos_feature = pos_vector
            neg_feature = torch.stack(ratio_neg).reshape(ratio, node_feature.shape[1])
        else:
            pos_feature = torch.cat((pos_feature, pos_vector), 0)
            neg_feature = torch.cat((neg_feature, torch.stack(ratio_neg).reshape(ratio, node_feature.shape[1])), 0)
    labels = torch.cat((torch.ones(len(pos)).reshape(1, len(pos)), torch.zeros(len(neg)).reshape(1, len(neg))), 1)
    return torch.cat((pos_feature, neg_feature), 0), labels.T, pos_feature


def perturb_feature(seed_number, feature_matrix, labels):
    random.seed(seed_number)
    new_raw = np.random.permutation(feature_matrix.shape[0])
    final_features = feature_matrix[new_raw, :]
    final_labels = labels[new_raw, :]
    return final_features, final_labels, new_raw