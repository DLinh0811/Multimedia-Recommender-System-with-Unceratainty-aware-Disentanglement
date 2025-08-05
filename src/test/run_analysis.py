import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import pandas as pd
import torch
from architecture.architecture import UA_DVAE

def run_analysis(args): 
    item_to_idx = {'B00004Z5D4': 1, 'B0011E5034': 2}
    item_features = {}

    model = UA_DVAE(item_features, item_to_idx, latent_dim=args['latent_dim'])
    model.load_state_dict(torch.load("models/ua_dvae_model_e20.pth")) 
    model.eval()

    # --- 3. Analyze Items ---
    warm_item_id = 'B00004Z5D4'
    cold_item_id = 'B0011E5034'
    
    print(f"\nAnalyzing WARM item: {warm_item_id}")
    warm_results = model.analyze_gate(item_to_idx[warm_item_id], is_cold=False)

    print(f"Analyzing COLD item: {cold_item_id}")
    cold_results = model.analyze_gate(item_to_idx[cold_item_id], is_cold=True)

    results_df = pd.DataFrame([warm_results, cold_results], index=['Warm Item', 'Cold Item']).T
    results_df.iloc[2:] = results_df.iloc[2:].applymap('{:.1%}'.format)
    print("\n--- Analysis Results ---")
    print(results_df)
    plot_analysis(warm_results, cold_results)


def plot_analysis(warm, cold):
    sns.set_style("darkgrid", {"axes.facecolor": ".09"})
    plt.rcParams.update({'text.color': 'white', 'axes.labelcolor': 'white', 'xtick.color': 'white', 'ytick.color': 'white', 'axes.edgecolor': 'white'})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Analysis of Uncertainty Gating Mechanism', fontsize=16, color='white')
    fig.patch.set_facecolor('.1')
    uncertainty_data = {'Category': ['Warm', 'Cold', 'Warm', 'Cold'], 'Profile': ['Static', 'Static', 'Interaction', 'Interaction'], 'Uncertainty': [warm['Static Uncertainty'], cold['Static Uncertainty'], warm['Interaction Uncertainty'], cold['Interaction Uncertainty']]}
    weights_data = {'Category': ['Warm', 'Cold', 'Warm', 'Cold'], 'Profile': ['Static', 'Static', 'Interaction', 'Interaction'], 'Weight': [warm['Static Weight']*100, cold['Static Weight']*100, warm['Interaction Weight']*100, cold['Interaction Weight']*100]}
    df_unc = pd.DataFrame(uncertainty_data); df_w = pd.DataFrame(weights_data)
    sns.barplot(x='Category', y='Uncertainty', hue='Profile', data=df_unc, ax=ax1, palette={'Static': '#8888ff', 'Interaction': '#ff8888'})
    ax1.set_title('Model Uncertainty Scores')
    ax1.set_ylabel('Uncertainty (Variance)')
    ax1.set_xlabel('')
    for p in ax1.patches: 
        ax1.annotate(f'{p.get_height():.3f}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='center', xytext=(0, 5), textcoords='offset points', color='white')
    ax1.legend(title='Profile', facecolor='.2', edgecolor='none')
    sns.barplot(x='Category', y='Weight', hue='Profile', data=df_w, ax=ax2, palette={'Static': '#8888ff', 'Interaction': '#ff8888'})
    ax2.set_title('Resulting Gating Weights'); ax2.set_ylabel('Gating Weight (Trust)'); ax2.set_xlabel(''); ax2.set_ylim(0, 100)
    for p in ax2.patches: ax2.annotate(f'{p.get_height():.1f}%', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='center', xytext=(0, 5), textcoords='offset points', color='white')
    ax2.legend(title='Profile', facecolor='.2', edgecolor='none')
    plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig("uncertainty_analysis.png", facecolor='.1')
   