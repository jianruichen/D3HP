from __future__ import division
from __future__ import print_function
import time
import torch
from config import parse_args
from sympy import *
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, average_precision_score
from utils import *
from nce_loss import *
from models import *
from memory_profiler import profile
from POS_NEG_STATISTICAL import *
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import warnings
warnings.filterwarnings(action='ignore')

# @profile(precision=4)
def train():
    model.train()
    patience = 0
    for epoch in range(1, args.max_epoch + 1):
        epoch_losses = []
        model.train()
        for t in range(args.time_num):
            optimizer.zero_grad()
            high_node = model.forward_hyperedge(high_incidence_trans[t].to(args.device), high_subgraph[t], low_node[t])
            GCN_output = model.forward_dynamic(adj[t].to(args.device), subgraph[t], 'low')

            output1 = model.mapping((high_node + GCN_output)/2)
            output2 = model.mapping(torch.max(torch.stack((high_node, GCN_output), dim=0), dim=0)[0])
            output = (output1 + output2) * (high_node + GCN_output)

            feature_pooling, order_pooling, pos_feature = pooling_method1(args.ratio, output, pos_train[t], neg_train[t], len(pos_train[t]))
            order_embedding, order_labels, _ = perturb_feature(args.seed, feature_pooling, order_pooling)
            MLP_output = model.forward2(order_embedding.to(torch.float32))
            loss_cl1 = contrastive_loss(high_node, GCN_output, args.nce_temp1)
            epoch_loss = compute_loss(MLP_output, order_labels.to(args.device), loss_cl1)  #
            epoch_loss.backward()
            optimizer.step()
            epoch_losses.append(epoch_loss.item())
        model.eval()
        average_epoch_loss = np.mean(epoch_losses)
        if epoch == args.max_epoch:
            test_results = test(int(vali_window_num), pos_test, neg_test, output)
            print('==================================================================')
            print('=========================final_epoch==============================')
            print("Epoch:{}, Test AUC: {:.4f}, Test_AP: {:.4f}".format(epoch, test_results[0], test_results[1]))
            return test_results[0], test_results[1]
        elif average_epoch_loss < args.min_loss:
            args.min_loss = average_epoch_loss
            patience = 0
        else:
            patience += 1
            if epoch > args.min_epoch and patience > args.patience:
                model.eval()
                auc, ap = test(int(vali_window_num), pos_test, neg_test, output)
                print('======================early stopping==============================')
                print("Epoch:{}, Test AUC: {:.4f}, Test_AP: {:.4f}".format(epoch, auc, ap))
                break
        # if epoch == 1 or epoch % args.log_interval == 0:
        #     print('==' * 27)
        #     print("Epoch:{}, average loss {:.4f}, min loss {:.4f}".format(epoch, average_epoch_loss, args.min_loss))


def test(vali_window_num, pos, neg, embeddings=None):
    auc_list, ap_list = [], []
    embeddings = embeddings.detach()
    for t in range(vali_window_num):
        feature_pooling, order_pooling, _ = pooling_method1(args.ratio, embeddings, pos[t], neg[t], len(pos[t]))
        order_embedding, order_labels, old_sample_ID = perturb_feature(args.seed, feature_pooling, order_pooling)
        MLP_output = model.forward2(order_embedding.to(torch.float32))
        AUC_value, AP_value = metrics(MLP_output.detach().cpu(), order_labels)
        auc_list.append(AUC_value)
        ap_list.append(AP_value)
    return np.mean(auc_list), np.mean(ap_list)


def compute_loss(MLP_output, order_labels, nce_loss1):
    loss1 = F.binary_cross_entropy_with_logits(MLP_output, order_labels)
    loss2 = args.nce_weight1 * nce_loss1
    return (args.loss_weight * loss1) + loss2


def metrics(MLP_output, order_labels):
    AUC_value = roc_auc_score(order_labels, MLP_output)
    AP_value = average_precision_score(order_labels, MLP_output)
    return AUC_value, AP_value


if __name__ == '__main__':
    args = parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
    # Load data
    print(args)
    statis_adj, adj, high_incidence_trans, subgraph, high_subgraph, low_node, pos_train, neg_train, pos_vali, neg_vali, pos_test, neg_test, \
      node_number, vali_window_num = load_data(args.ratio, args.seed, args.tau, args.time_num, args.dataset, args.cut_degree, args.high_number)
    # Initialize the model
    model = GCN(nodes=node_number,
                nfeat=args.initial_dim,
                nhid1=args.hidden_dim1,
                noutput=args.output_dim,
                dropout=args.dropout,
                n_feature=args.output_dim,
                n_hidden1=args.mlp_hidden_dim1,
                n_output=args.mlp_output_dim,
                seed=args.seed,
                hyperedge_head_number=args.hyper_head_number,
                head_number=args.head_num,
                alpha=args.alpha,
                gcn_hid_layer_number=args.hid_layer_num)
    model = model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Train and test
    start_time = time.time()
    train()
    end_time = time.time()
    print(f"Execution time : {end_time - start_time} seconds")
    print('======================')
    print("Testing Finished!")




