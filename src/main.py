from test import *
from runner.runner import *
from runner.utils import *

import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Training configuration")

    parser.add_argument('--data_path', default="./data/data.pkl", type=str, help='Path to the dataset pickle file')
    parser.add_argument('--image_feat_path', default="./data/image_feature.b", type=str, help='Path to image feature binary file')
    parser.add_argument('--latent_dim', type=int, default=32, help='Latent dimension size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--beta', type=float, default=2.0, help='Beta parameter for loss function')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--top_k', type=int, default=10, help='Top-K value for evaluation')
    # parser.add_argument('--model_path', type=str, required=True,
    #                     help='Path to the saved .pth model file to analyze.')
    
    args = parser.parse_args()

    return vars(args)

def main():
    config = parse_args()
    
    results, losses = run_all_models(config)
    print_final_results(results, losses, config['top_k'])
    run_analysis()
    suggest_and_analyze()

if __name__ == "__main__":
    main()
    
