import os
import subprocess
import json
from tqdm import tqdm
import pickle
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR
import argparse
from sklearn.metrics import f1_score, precision_recall_curve
from netmedgpt.utilities import link_pred_val, node_level_eval, sim
from netmedgpt.model import TransformerModel, create_mask, lr_lambda
from netmedgpt.prepare_txgnn_splits import prepare_txgnn_data
from netmedgpt.sentence_generation import sentence_generation
from config import set_seed, worker_init_fn, print_reproducibility_settings
import warnings
import copy

warnings.filterwarnings("ignore")


'''
for seed in 1 2 3 4 5; do python train.py --gpu 2 --seed $seed --inference rare_disease;   done
'''


'''
python train.py --inference zero_shot_split_patient --gpu 0 --seed 1
'''

def optimal_thresholds(pred, labels, edge_type_flag, edge_flags):
    """Return the threshold that maximises F1 on pred/labels for each edge type."""
    thresholds = []
    for flag in edge_flags:
        mask = (edge_type_flag == flag)
        y_true = labels[mask].numpy()
        y_scores = pred[mask].numpy()
        prec, rec, thresh = precision_recall_curve(y_true, y_scores)
        denom = prec + rec
        f1_arr = np.where(denom > 0, 2 * prec * rec / denom, 0.0)
        # thresh has one fewer element than prec/rec; last prec/rec point is trivial
        best_idx = np.argmax(f1_arr[:-1]) if len(thresh) > 0 else 0
        thresholds.append(float(thresh[best_idx]) if len(thresh) > 0 else 0.5)
    return thresholds


def f1_per_edge_type(pred, labels, edge_type_flag, edge_flags, thresholds=None):
    """Compute F1 per edge type using per-edge-type thresholds.

    If thresholds is None the optimal threshold is derived from pred/labels
    directly (use for val set). Pass val-set thresholds when evaluating the
    test set so the threshold is not fit on the test labels.
    """
    if thresholds is None:
        thresholds = optimal_thresholds(pred, labels, edge_type_flag, edge_flags)
    result = []
    for flag, thr in zip(edge_flags, thresholds):
        mask = (edge_type_flag == flag)
        y_true = labels[mask].numpy()
        y_pred = (pred[mask].numpy() >= thr).astype(int)
        result.append(f1_score(y_true, y_pred, zero_division=0))
    return result, thresholds


####### arg parser
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", required=False, default= 0, help="GPU device ID")
parser.add_argument("--seed", required=False, default= 1, help="Random seed")
parser.add_argument("--inference", required=False, default= "random_link_split", help="please select among: random_link_split, zero_shot_split, random_link_split_curated, zero_shot_split_curated, rare_disease, adrenal_gland, anemia, autoimmune, cardiovascular, cell_proliferation, diabetes, mental_health, metabolic_disorder, neurodigenerative")
parser.add_argument("--embeddings", required=False, default= None, help="optional path to a node embedding file replacing the default one of the split (e.g. data/KG/embeddings_no_features.pt from revision_scripts/make_no_feature_embeddings.py)")
parser.add_argument("--tag", required=False, default= "", help="optional suffix for the checkpoint and the result folder, to keep a run separate from the main results (e.g. --tag _no_features)")

args = parser.parse_args()
device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
seed = int(args.seed)
inference = args.inference

set_seed(seed)
print_reproducibility_settings(seed)

Epoch = 100
patience_limit = 10
with open("data/parameters.json", 'r') as file:
    all_param = json.load(file)

data_dir = all_param['files']['data_dir']
best_hyperparam = all_param['best_hyperparam']

os.makedirs(os.path.join(all_param['files']['data_dir'], 'result'), exist_ok = True)
result_dir = os.path.join(all_param['files']['data_dir'], 'result')

os.makedirs(os.path.join(all_param['files']['data_dir'], "model_checkpoints/saved_models_evaluation"), exist_ok=True)
model_dir = os.path.join(all_param['files']['data_dir'], 'model_checkpoints/saved_models_evaluation')

############################################################################################################################
nodes = pd.read_csv(os.path.join(data_dir, 'KG/nodes.csv'), sep= ',')
edge = pd.read_csv(os.path.join(data_dir, "KG/edges.csv"))
def load_features(default_file):
    """Load the node/edge features of the split, or the file given with --embeddings."""
    return torch.load(args.embeddings if args.embeddings else os.path.join(data_dir, default_file))


feat = load_features("KG/embeddings.pt")

#######################################################################################################################
if inference == "random_link_split":
    queried_edge_types = ['indication', 'contraindication', 'off-label use', 'drug_protein', 'drug_effect']
    queried_node_types = ['disease|drug', 'disease|drug', 'disease|drug', 'drug|gene/protein', 'drug|effect/phenotype']
    edge_flags_val = [1, 2, 3, 4, 5]
    edge_flags_test = [1, 2, 3, 4, 5]
    train_txgnn = pd.read_csv(f"data/splits/random_{seed}/train.csv")
    val_txgnn = pd.read_csv(f"data/splits/random_{seed}/valid.csv")
    test_txgnn = pd.read_csv(f"data/splits/random_{seed}/test.csv")

elif inference == "zero_shot_split":
    queried_edge_types = ['indication', 'contraindication']
    queried_node_types = ['disease|drug', 'disease|drug']
    edge_flags_val = [1, 2]
    edge_flags_test = [1, 2]
    train_txgnn = pd.read_csv(f"data/splits/complex_disease_{seed}/train.csv")
    val_txgnn = pd.read_csv(f"data/splits/complex_disease_{seed}/valid.csv")
    test_txgnn = pd.read_csv(f"data/splits/complex_disease_{seed}/test.csv")

# same splits restricted to the curated KG (revision_scripts/curated_kg_training/make_curated_splits.ipynb),
# trained and evaluated on the curated KG files
elif inference == "random_link_split_curated":
    nodes = pd.read_csv(os.path.join(data_dir, 'KG/nodes_preprocessed.csv'), sep= ',')
    edge = pd.read_csv(os.path.join(data_dir, "KG/edges_preprocessed.csv"))
    feat = load_features("KG/embeddings_preprocessedKG.pt")
    queried_edge_types = ['indication', 'contraindication', 'off-label use', 'drug_protein', 'drug_effect']
    queried_node_types = ['disease|drug', 'disease|drug', 'disease|drug', 'drug|gene/protein', 'drug|effect/phenotype']
    edge_flags_val = [1, 2, 3, 4, 5]
    edge_flags_test = [1, 2, 3, 4, 5]
    train_txgnn = pd.read_csv(f"data/splits_curated/random_{seed}/train.csv")
    val_txgnn = pd.read_csv(f"data/splits_curated/random_{seed}/valid.csv")
    test_txgnn = pd.read_csv(f"data/splits_curated/random_{seed}/test.csv")

elif inference == "zero_shot_split_curated":
    nodes = pd.read_csv(os.path.join(data_dir, 'KG/nodes_preprocessed.csv'), sep= ',')
    edge = pd.read_csv(os.path.join(data_dir, "KG/edges_preprocessed.csv"))
    feat = load_features("KG/embeddings_preprocessedKG.pt")
    queried_edge_types = ['indication', 'contraindication']
    queried_node_types = ['disease|drug', 'disease|drug']
    edge_flags_val = [1, 2]
    edge_flags_test = [1, 2]
    train_txgnn = pd.read_csv(f"data/splits_curated/complex_disease_{seed}/train.csv")
    val_txgnn = pd.read_csv(f"data/splits_curated/complex_disease_{seed}/valid.csv")
    test_txgnn = pd.read_csv(f"data/splits_curated/complex_disease_{seed}/test.csv")

elif inference == "rare_disease":
    queried_edge_types = ['indication', 'contraindication', 'off-label use']
    queried_node_types = ['disease|drug', 'disease|drug', 'disease|drug']
    edge_flags_val = [1, 2, 3]
    edge_flags_test = [1, 2, 3]
    train_txgnn = pd.read_csv(f"data/splits/rare_disease_{seed}/train.csv", low_memory=False)
    val_txgnn   = pd.read_csv(f"data/splits/rare_disease_{seed}/valid.csv", low_memory=False)
    test_txgnn  = pd.read_csv(f"data/splits/rare_disease_{seed}/test.csv",  low_memory=False)

else:
    area = inference
    queried_edge_types = ['indication', 'contraindication']
    queried_node_types = ['disease|drug', 'disease|drug']
    edge_flags_val = [1, 2]
    edge_flags_test = [1, 2]
    train_txgnn = pd.read_csv(f"data/splits/{area}_{seed}/train.csv").dropna()
    val_txgnn = pd.read_csv(f"data/splits/{area}_{seed}/valid.csv").dropna()
    test_txgnn = pd.read_csv(f"data/splits/{area}_{seed}/test.csv").dropna()

type2order = dict(zip(queried_edge_types, queried_node_types))
train_txgnn, val_txgnn, test_txgnn = prepare_txgnn_data(nodes, train_txgnn, val_txgnn, test_txgnn, type2order)

with open(f"{data_dir}/KG/relation_node_types.pkl", "rb") as f:
    relation_node_types = pickle.load(f)

if inference == "disease_area_split":
    all_ids_node2 = nodes.loc[nodes['node_type'].isin(['drug']),'node_index'].unique()
    all_ids_node2 = torch.tensor(sorted(all_ids_node2), dtype=torch.int64)

else:
    all_ids = {
        'drug': torch.tensor(
            nodes.loc[nodes['node_type'] == 'drug', 'node_index'].unique(), dtype=torch.int64
        ),
        'gene': torch.tensor(
            nodes.loc[nodes['node_type'] == 'gene/protein', 'node_index'].unique(), dtype=torch.int64
        ),
        'phenotype': torch.tensor(
            nodes.loc[nodes['node_type'] == 'effect/phenotype', 'node_index'].unique(), dtype=torch.int64
        )
    }


    node_type_to_z = edge.groupby('node_types')['z_index'].unique().to_dict()

    all_ids_node2 = {}
    for z in node_type_to_z.get('disease|drug', []):
        all_ids_node2[z] = all_ids['drug']

    for z in node_type_to_z.get('drug|gene/protein', []):
        all_ids_node2[z] = all_ids['gene']

    for z in node_type_to_z.get('drug|effect/phenotype', []):
        all_ids_node2[z] = all_ids['phenotype']


mask_token = edge['z_index'].max() +1
vocab_size = mask_token + 1

relation_type = list(edge['relation'].unique())
node_types = list(nodes['node_type'].unique())

mask = ['mask']
entity = node_types + relation_type + mask

relation_index = edge.loc[edge['relation'].isin(relation_type), ['relation', 'z_index']].drop_duplicates()
mask_row = pd.DataFrame([['mask', mask_token]], columns=['relation', 'z_index'])
relation_mask_index = pd.concat([relation_index, mask_row], ignore_index=True)

patience_counter = 0
data = sentence_generation(edge, nodes, queried_node_types, queried_edge_types, train_txgnn, val_txgnn, test_txgnn, relation_node_types, all_param, seed)

node2vec_walks = data['node2vec_walks']
val_data_edge_label = data['val_data_edge_label']
val_data_edge_label_index = data['val_data_edge_label_index_with_relation']
edge_type_flag_val = data['edge_type_flag_val']

test_data_edge_label = data['test_data_edge_label']
test_data_edge_label_index = data['test_data_edge_label_index_with_relation']
edge_type_flag_test = data['edge_type_flag_test']

log_name = f"netmedgpt_{inference}_seed{seed}{args.tag}"

model_save_path = f"{model_dir}/{log_name}.pt"
seq_len = (all_param['node2vec']['walk_length']*2)-1

dataset = TensorDataset(node2vec_walks)
dataloader = DataLoader(dataset, batch_size=best_hyperparam['batch_size'], shuffle=True, worker_init_fn=worker_init_fn)

model = TransformerModel(
    vocab_size,
    best_hyperparam['hidden_channels'],
    best_hyperparam['nhead'],
    best_hyperparam['N_encoder_layers'],
    (all_param['node2vec']['walk_length']*2)-1,
    device=device,
    feat = feat,
    nodes = nodes,
    entity = entity,
    relation_mask_index = relation_mask_index,
    pos_emb='fixed',
).to(device)

optimizer = optim.Adam(model.parameters(), lr=best_hyperparam['learning_rate'])
scaler = GradScaler()
warmup_steps = int(0.1 * Epoch * len(dataloader))
total_steps = Epoch * len(dataloader)
scheduler = LambdaLR(optimizer, lr_lambda=lambda step: lr_lambda(step, warmup_steps, total_steps))

criterion = nn.CrossEntropyLoss(ignore_index=vocab_size)

best_auprc = 0.0
best_model_state = None
for epoch in range(Epoch):
    model.train()
    epoch_loss = 0

    for batch in dataloader:
        optimizer.zero_grad()
        input_batch = batch[0].to(device)
        masked_input, mask = create_mask(input_batch, vocab_size, mask_token_id=mask_token)

        with autocast():
            output = model(masked_input)
            loss = criterion(output[mask], input_batch[mask])

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        batch_loss = loss.item()
        epoch_loss += batch_loss

    avg_loss = epoch_loss / len(dataloader)
    pred_val = sim(val_data_edge_label_index, model, batch_size=best_hyperparam['batch_size'], method='prob', device=device, mask_token=mask_token, seq_len=seq_len)
    pred_val = torch.tensor(pred_val, dtype=torch.float32)
    LP_result_val = link_pred_val(pred_val, val_data_edge_label, edge_type_flag_val, all_param, edge_type = edge_flags_val)
    f1_val, val_thresholds = f1_per_edge_type(pred_val, val_data_edge_label, edge_type_flag_val, edge_flags_val)
    hit_k_val, precision_k_val = node_level_eval(val_data_edge_label_index, val_data_edge_label, all_ids_node2, model, device=device, mask_token=mask_token, seq_len=seq_len)

    auprc = np.array(LP_result_val['auprc']).mean()
    print(auprc)

    if (auprc > best_auprc):
        best_auprc = auprc
        best_model_state = copy.deepcopy(model.state_dict())
        best_optimizer_state = copy.deepcopy(optimizer.state_dict())
        best_epoch = epoch + 1
        best_param = best_hyperparam
        loss = avg_loss
        patience_counter = 0
        pred_test = sim(test_data_edge_label_index, model, batch_size=best_hyperparam['batch_size'], method='prob', device=device, mask_token=mask_token, seq_len=seq_len)
        pred_test = torch.tensor(pred_test, dtype=torch.float32)
        LP_result_test = link_pred_val(pred_test, test_data_edge_label, edge_type_flag_test, all_param, edge_type=edge_flags_test)
        f1_test, _ = f1_per_edge_type(pred_test, test_data_edge_label, edge_type_flag_test, edge_flags_test, thresholds=val_thresholds)
        hit_k_test, precision_k_test = node_level_eval(test_data_edge_label_index, test_data_edge_label, all_ids_node2, model, device=device, mask_token=mask_token, seq_len=seq_len)
        best_LP_result_val, best_f1_val = LP_result_val, f1_val
        best_hit_k_val, best_precision_k_val = hit_k_val, precision_k_val
        print(f"epoch {epoch+1} | loss {avg_loss:.4f} | val AUPRC {auprc:.4f} | "
              f"test AUC {LP_result_test['auc'].mean():.4f} | test AUPRC {LP_result_test['auprc'].mean():.4f}")
        print(LP_result_test)

    else:
        patience_counter += 1
        print(f"epoch {epoch+1} | loss {avg_loss:.4f} | val AUPRC {auprc:.4f} | patience_counter is {patience_counter}")


    # pred_test = sim(test_data_edge_label_index, model, batch_size=best_hyperparam['batch_size'], method='prob', device=device, mask_token=mask_token, seq_len=seq_len)
    # pred_test = torch.tensor(pred_test, dtype=torch.float32)

    # LP_result_test = link_pred_val(pred_test, test_data_edge_label, edge_type_flag_test, all_param, edge_type=edge_flags_test)
    # f1_test, _ = f1_per_edge_type(pred_test, test_data_edge_label, edge_type_flag_test, edge_flags_test, thresholds=val_thresholds)
    # hit_k_test, precision_k_test = node_level_eval(test_data_edge_label_index, test_data_edge_label, all_ids_node2, model, device=device, mask_token=mask_token, seq_len=seq_len)

    if (patience_counter >= patience_limit):
            break

if best_model_state:
    ckpt = {
        "model_state": best_model_state,
        "optimizer_state": best_optimizer_state,
        "scaler_state": scaler.state_dict(),
        "best_epoch": best_epoch,
        "best_auprc": best_auprc,
        "hyperparams": best_hyperparam,
        "all_param": all_param,
        "seed": seed,
        "seq_len": seq_len,
        'loss': loss,
        "vocab_size": vocab_size,
    }
    torch.save(ckpt, model_save_path)

# Save final val result
columns = ['auc', 'auprc']
LP_result_val_df = pd.DataFrame(best_LP_result_val, columns=columns)
LP_result_val_df['f1'] = best_f1_val
LP_result_val_df.index = queried_edge_types
LP_result_val_df['seed'] = seed

hit_val = pd.DataFrame(best_hit_k_val, columns=['hit'])
precision_val = pd.DataFrame(best_precision_k_val, columns=['precision'])
hit_val.index = queried_edge_types
precision_val.index = queried_edge_types
hit_precision_val = pd.concat([hit_val, precision_val], axis=1)
hit_precision_val['seed'] = seed

# save final test result
LP_result_test_df = pd.DataFrame(LP_result_test, columns=columns)
LP_result_test_df['f1'] = f1_test
LP_result_test_df.index = queried_edge_types
LP_result_test_df['seed'] = seed

hit_test = pd.DataFrame(hit_k_test, columns=['hit'])
precision_test = pd.DataFrame(precision_k_test, columns=['precision'])
hit_test.index = queried_edge_types
precision_test.index = queried_edge_types

hit_precision_test = pd.concat([hit_test, precision_test], axis=1)
hit_precision_test['seed'] = seed

config_dir = os.path.join(result_dir, f"netmedgpt_{inference}_seed{seed}{args.tag}")

os.makedirs(config_dir, exist_ok=True)

LP_result_val_df.to_csv(os.path.join(config_dir, f"LP_val.csv"), index=True)
hit_precision_val.to_csv(os.path.join(config_dir, f"hit_precision_val.csv"), index=True)
LP_result_test_df.to_csv(os.path.join(config_dir, f"LP_test.csv"), index=True)
hit_precision_test.to_csv(os.path.join(config_dir, f"hit_precision_test.csv"), index=True)
