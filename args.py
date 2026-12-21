import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--gpu', type=int, default=0, choices=[0, 1, 2, 3, 4, 5, 6, 7], help='GPU index to use')
parser.add_argument('--epochs', type=int, default=200, help='number of training epochs')
parser.add_argument('--batch-size', type=int, default=64, help='batch size')

parser.add_argument('--filename', type=str, default='pems08',
                    choices=['pems03', 'pems04', 'pems07', 'pems08', 'pemsbay'],
                    help='dataset name')
parser.add_argument('--train-ratio', type=float, default=0.6, help='ratio of training data')
parser.add_argument('--valid-ratio', type=float, default=0.2, help='ratio of validation data')
parser.add_argument('--his-length', type=int, default=12, help='number of input time steps')
parser.add_argument('--pred-length', type=int, default=12, help='number of prediction time steps')

parser.add_argument('--sigma1', type=float, default=0.1, help='sigma for the semantic (DTW) graph')
parser.add_argument('--thres1', type=float, default=0.6, help='threshold for the semantic (DTW) graph')
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
parser.add_argument('--log', action='store_true', help='write logs to files')

parser.add_argument('--topk', type=float, default=0.15, help='proportion of pivotal nodes')
parser.add_argument('--order', type=int, default=2, help='order of the pivotal adjacency')
parser.add_argument('--reaction', type=str, default='AHUW',
                    choices=['AHUW', 'AHU', 'LHUW', 'H(1-H)', 'H(1-H^2)', 'H(H-H^2)', 'H0'],
                    help='reaction mechanism')
parser.add_argument('--blocks', type=int, default=6, help='number of RDG blocks')
parser.add_argument('--attention', type=str, default='at', choices=['at', 'w'],
                    help='adjacency attention mechanism')

args = parser.parse_args()
