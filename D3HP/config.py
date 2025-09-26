import argparse


def parse_args():
    # Training settings
    parser = argparse.ArgumentParser(description="Go wangzh")
    parser.add_argument('--dataset', type=str, default='email-Eu', help="available datasets: "
    "[congress-bills, email-Eu, tags-math-sx, contact-primary-school, NDC-substances, email-Enron, NDC-classes, tags-ask-ubuntu, NDC-classes]")
    parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
    parser.add_argument('--fastmode', action='store_true', default=False, help='Validate during training pass.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--max_epoch', type=int, default=500, help='number of epochs to train.')
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weigth decay.')
    # GCN layer
    parser.add_argument('--initial_dim', type=int, default=128, help='Dimensions of initial features.')
    parser.add_argument('--hidden_dim1', type=int, default=128, help='Dimensions of hidden units.')
    parser.add_argument('--output_dim', type=int, default=128, help='Dimensions of output layer.')
    # MLP layer
    parser.add_argument('--mlp_hidden_dim1', type=int, default=128, help='Dimensions of hidden units.')
    parser.add_argument('--mlp_output_dim', type=int, default=1, help='Dimensions of output layer.')
    parser.add_argument('--mlp_threshold', type=int, default=0.05, help='Threshold of accuracy.')
    # time window
    parser.add_argument('--log_interval', type=int, default=20, help='log interval, default: 20,[20,40,...]')
    parser.add_argument('--patience', type=int, default=20, help='patience for early stop')
    parser.add_argument('--min_loss', type=int, default=10, help='min loss value.')
    parser.add_argument('--min_epoch', type=int, default=100, help='min epoch')
    # choosing higher-order pattern
    parser.add_argument('--tau', type=float, default=1, help='Rate of selection')
    parser.add_argument('--ratio', type=int, default=1, help='negative sampling ratio')

    args = parser.parse_args()
    if args.dataset == 'email-Eu':
        args.time_num, args.dropout, args.loss_weight = 14, 0.3, 1
        args.nce_temp1, args.nce_weight1 = 0.1, 0.001
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 3, 0, 75, 19
        args.head_num, args.hid_layer_num, args.alpha = 7, 0, 0

    if args.dataset == 'email-Enron':
        args.time_num, args.dropout, args.loss_weight = 13, 0.1, 1
        args.nce_temp1, args.nce_weight1 = 0.4, 0.003
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 1, 0, 75, 8
        args.head_num, args.hid_layer_num, args.alpha = 3, 0, 1

    if args.dataset == 'contact-primary-school':
        args.time_num, args.dropout, args.loss_weight = 36, 0.3, 1
        args.nce_temp1, args.nce_weight1 = 0.3, 0.007
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 8, 0, 75, 12
        args.head_num, args.hid_layer_num, args.alpha = 9, 0, 1

    if args.dataset == 'contact-high-school':
        args.time_num, args.dropout, args.loss_weight = 24, 0.3, 1
        args.nce_temp1, args.nce_weight1 = 0.1, 0.01
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 6, 0, 75, 4
        args.head_num, args.hid_layer_num, args.alpha = 9, 0, 0.4

    if args.dataset == 'NDC-classes':
        args.time_num, args.dropout, args.loss_weight = 40, 0.3, 1
        args.nce_temp1, args.nce_weight1 = 0.1, 0.007
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 8, 0, 75, 2
        args.head_num, args.hid_layer_num, args.alpha = 1, 0, 1

    if args.dataset == 'NDC-substances':
        args.time_num, args.dropout, args.loss_weight = 20, 0.3, 1
        args.nce_temp1, args.nce_weight1 = 0.1, 0.01
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 6, 0, 50, 10
        args.head_num, args.hid_layer_num, args.alpha = 2, 0, 0.8

    if args.dataset == 'tags-math-sx':
        args.time_num, args.dropout, args.loss_weight = 10, 0.3, 1
        args.nce_temp1, args.nce_weight1 = 0.1, 0.01
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 1, 0, 75, 12
        args.head_num, args.hid_layer_num, args.alpha = 1, 0, 0.1

    if args.dataset == 'tags-ask-ubuntu':
        args.time_num, args.dropout, args.loss_weight = 12, 0.3, 1
        args.nce_temp1, args.nce_weight1 = 0.1, 0.01
        args.hyper_head_number, args.HNHN_layer, args.high_number, args.cut_degree = 8, 0, 75, 8
        args.head_num, args.hid_layer_num, args.alpha = 5, 0, 0

    return args
