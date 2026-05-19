import torch
import numpy as np
import pandas as pd
from typing import Optional, List, Union
from anndata import AnnData
from tqdm import tqdm
from cobra_ai.module.utils import FastTensorDataLoader

try:
    from captum.attr import Saliency, InputXGradient, DeepLift, IntegratedGradients
except ImportError:
    raise ImportError("Install captum: pip install captum")


class OntoVAELayerWrapper(torch.nn.Module):
    """
    Wraps OntoVAE to output all neurons of a specific decoder layer.
    Accepts cat_list at init time so Captum only sees gene input.
    """
    def __init__(self, model, layer_index, cat_list):
        super().__init__()
        self.model = model
        self.layer_index = layer_index
        self.cat_list = cat_list

    def forward(self, x):
        activation = {}
        def hook(module, input, output):
            activation['target'] = output
        h = self.model.decoder.decoder[self.layer_index][0].register_forward_hook(hook)
        self.model.forward(x, self.cat_list)
        h.remove()
        return activation['target']  # (batch, n_neurons)


def compute_gene_to_neuron_attribution(
    model,
    adata: Optional[AnnData] = None,
    layer_index: int = 0,
    batch_size: int = 128,
    methods: Union[str, List[str]] = 'saliency',
    n_steps: int = 20,
    max_cells: Optional[int] = 500,
    target_neuron: Optional[int] = None,
):
    """
    Compute gene-to-neuron attribution for a single decoder layer.
    
    Uses Captum's target= parameter to avoid per-neuron model wrapping.
    Returns a long-format DataFrame with columns:
        layer_index | neuron | gene | importance_<method> ...
    """
    model.eval()
    device = model.device

    if adata is None:
        adata = model.adata

    available_methods = ['saliency', 'input_x_gradient', 'deeplift', 'integrated_gradients']
    if methods == 'all':
        methods_to_use = available_methods
    elif isinstance(methods, str):
        methods_to_use = [methods]
    else:
        methods_to_use = list(methods)

    gene_names = list(adata.uns['_ontovae']['genes'])
    n_genes = len(gene_names)

    # --- Subsample cells ---
    n_cells = adata.n_obs
    if max_cells is not None and n_cells > max_cells:
        print(f"Subsampling {max_cells}/{n_cells} cells for attribution.")
        idx = np.random.choice(n_cells, max_cells, replace=False)
        adata_sub = adata[idx]
    else:
        adata_sub = adata

    # --- Load data ---
    X = adata_sub.X
    if hasattr(X, 'toarray'):
        X_dense = X.toarray()
    else:
        X_dense = np.array(X)
    X_tensor = torch.FloatTensor(X_dense).to(device)

    covs = model._cov_tensor(adata_sub)
    # Full cat_list from the entire subsampled adata — batch dim handled per-batch below
    
    dataloader = FastTensorDataLoader(
        X_tensor.cpu(), covs,
        batch_size=batch_size,
        shuffle=False
    )

    # --- Determine n_neurons from a quick forward pass ---
    covs_device = covs[:1].to(device)
    cat_list_probe = torch.split(covs_device.T, 1)
    with torch.no_grad():
        probe_wrapper = OntoVAELayerWrapper(model, layer_index, cat_list_probe)
        n_neurons = probe_wrapper(X_tensor[:1]).shape[1]

    neurons_to_process = [target_neuron] if target_neuron is not None else list(range(n_neurons))
    print(f"Layer {layer_index}: {n_neurons} neurons, {n_genes} genes, {len(methods_to_use)} method(s)")

    # results_by_method[method] = list of (neuron_idx, mean_attr array of shape (n_genes,))
    results_by_method = {method: [] for method in methods_to_use}

    for neuron_idx in tqdm(neurons_to_process, desc=f"Layer {layer_index} neurons"):

        method_attributions = {method: [] for method in methods_to_use}

        for minibatch in dataloader:
            x_batch = minibatch[0].to(device)
            cat_list = torch.split(minibatch[1].T.to(device), 1)

            wrapper = OntoVAELayerWrapper(model, layer_index, cat_list)
            wrapper.eval()

            baseline = torch.zeros_like(x_batch)

            for method in methods_to_use:
                if method == 'saliency':
                    attr_fn = Saliency(wrapper)
                    attr = attr_fn.attribute(x_batch, target=neuron_idx, abs=False)

                elif method == 'input_x_gradient':
                    attr_fn = InputXGradient(wrapper)
                    attr = attr_fn.attribute(x_batch, target=neuron_idx)

                elif method == 'deeplift':
                    attr_fn = DeepLift(wrapper)
                    attr = attr_fn.attribute(x_batch, baselines=baseline, target=neuron_idx)

                elif method == 'integrated_gradients':
                    attr_fn = IntegratedGradients(wrapper)
                    attr = attr_fn.attribute(
                        x_batch, baselines=baseline,
                        target=neuron_idx, n_steps=n_steps
                    )

                method_attributions[method].append(attr.detach().cpu().numpy())

        # Concatenate batches and average over cells
        for method in methods_to_use:
            all_attr = np.concatenate(method_attributions[method], axis=0)  # (cells, genes)
            mean_attr = np.mean(np.abs(all_attr), axis=0)                   # (genes,)
            results_by_method[method].append({
                'neuron_idx': neuron_idx,
                'mean_attr': mean_attr
            })

        torch.cuda.empty_cache()

    # --- Build long-format DataFrame ---
    rows = []
    for gene_idx, gene_name in enumerate(gene_names):
        for neuron_idx in neurons_to_process:
            row = {
                'layer_index': layer_index,
                'neuron': neuron_idx,
                'gene': gene_name,
            }
            for method in methods_to_use:
                neuron_result = next(
                    r for r in results_by_method[method] if r['neuron_idx'] == neuron_idx
                )
                row[f'importance_{method}'] = neuron_result['mean_attr'][gene_idx]
            rows.append(row)

    return pd.DataFrame(rows)


def compute_gene_to_all_neurons_attribution(
    model,
    adata: Optional[AnnData] = None,
    batch_size: int = 128,
    methods: Union[str, List[str]] = 'saliency',
    n_steps: int = 20,
    max_cells: int = 500,
):
    """Compute attribution for all decoder layers, returns dict of DataFrames."""
    if adata is None:
        adata = model.adata

    n_decoder_layers = len(model.decoder.decoder) - 1
    results = {}

    for layer_idx in range(n_decoder_layers):
        print(f"\n=== Decoder layer {layer_idx} ===")
        results[layer_idx] = compute_gene_to_neuron_attribution(
            model=model,
            adata=adata,
            layer_index=layer_idx,
            batch_size=batch_size,
            methods=methods,
            n_steps=n_steps,
            max_cells=max_cells,
        )

    return results


def get_top_genes_per_neuron(attribution_df, top_k=20, save_path=None):
    """Extract top K genes per neuron per method. Returns long-format DataFrame."""
    method_cols = [c for c in attribution_df.columns if c.startswith("importance_")]
    methods = [c.replace("importance_", "") for c in method_cols]

    results = []
    for neuron in sorted(attribution_df["neuron"].unique()):
        df_n = attribution_df[attribution_df["neuron"] == neuron]
        for method in methods:
            col = f"importance_{method}"
            top_genes = df_n.nlargest(top_k, col)[["gene", col]]
            for _, row in top_genes.iterrows():
                results.append({
                    "neuron": neuron,
                    "method": method,
                    "gene": row["gene"],
                    "importance": row[col],
                })

    result_df = pd.DataFrame(results)
    if save_path:
        result_df.to_csv(save_path, index=False)
        print(f"Saved to: {save_path}")
    return result_df


def compute_attr_df_grouped(results, df_ontologie, pathway_map, layer_id, path_to_save):
    df = results[layer_id]
    df['neuron_group'] = df['neuron'] // 3

    importance_cols = [
        'importance_saliency',
        'importance_input_x_gradient',
        'importance_deeplift',
        'importance_integrated_gradients'
    ]

    df_grouped = df.groupby(['gene', 'neuron_group'])[importance_cols].mean().reset_index()
    df_grouped['pathway_name'] = df_grouped['neuron_group'].map(pathway_map[layer_id])
    df_grouped['depth'] = layer_id
    if path_to_save:
        os.makedirs(path_to_save, exist_ok=True)
        df_grouped.to_csv(path_to_save + f'attribution_grouped_df_layer_{layer_id}_{name_model}_{name_dataset}.csv')

    return df_grouped