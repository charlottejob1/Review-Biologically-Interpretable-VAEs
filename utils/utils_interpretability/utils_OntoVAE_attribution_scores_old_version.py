import torch
import torch.nn as nn
import torch.optim as optim
from anndata import AnnData
import captum
from captum.attr import LRP
from captum.attr import NeuronIntegratedGradients
import shap
from typing import Optional, Union, Tuple
from captum.attr import Saliency, IntegratedGradients, DeepLift, InputXGradient
from tqdm import tqdm
from matplotlib.patches import Patch
import pandas as pd 
import numpy as np
from scipy.stats import gaussian_kde
import sys
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
from anndata import AnnData
import scanpy as sc

from cobra_ai.module.utils import FastTensorDataLoader


# Attribution scores

def average_attr(array_attr, nb_neurons):
    return np.array(np.split(array_attr, array_attr.shape[1]/nb_neurons, axis=1)).mean(axis=2).T

def compute_gene_to_neuron_attribution(
    model,
    adata: Optional[AnnData] = None,
    layer_index: int = 0,
    batch_size: int = 128,
    aggregate_cells: bool = True,
    methods: str = 'all',
    n_steps: int = 50  # for integrated gradients
):
    """
    Compute attribution of each input gene to each neuron in a decoder layer using multiple methods.
    """
    
    model.eval()
    device = model.device
    
    # Use model's adata if not provided
    if adata is None:
        adata = model.adata
    
    # Validate layer index
    n_decoder_layers = len(model.decoder.decoder) - 1  # -1 for reconstruction layer
    if layer_index < 0 or layer_index >= n_decoder_layers:
        raise ValueError(
            f"layer_index must be between 0 and {n_decoder_layers-1}, got {layer_index}"
        )
    
    # Parse methods
    available_methods = ['saliency', 'input_x_gradient', 'deeplift', 'integrated_gradients']
    if methods == 'all':
        methods_to_use = available_methods
    elif isinstance(methods, str):
        if methods not in available_methods:
            raise ValueError(f"Unknown method: {methods}. Choose from {available_methods}")
        methods_to_use = [methods]
    else:
        methods_to_use = methods
        for m in methods_to_use:
            if m not in available_methods:
                raise ValueError(f"Unknown method: {m}. Choose from {available_methods}")
    
    # Get gene names
    gene_names = adata.uns['_ontovae']['genes']
    n_genes = len(gene_names)
    
    # Prepare data
    covs = model._cov_tensor(adata)
    from cobra_ai.module.utils import FastTensorDataLoader
    
    dataloader = FastTensorDataLoader(
        torch.tensor(adata.X.todense(), dtype=torch.float32),
        covs,
        batch_size=batch_size,
        shuffle=False
    )
    
    # Store results for each method
    method_results = {method: [] for method in methods_to_use}
    
    # Create a wrapper class to extract layer activations
    class LayerExtractor(torch.nn.Module):
        def __init__(self, model, layer_index, cat_list):
            super().__init__()
            self.model = model
            self.layer_index = layer_index
            self.cat_list = cat_list
            self.activation = None
            
        def forward(self, x):
            # Store activations
            activation = {}
            
            def get_activation_hook(name):
                def hook(module, input, output):
                    activation[name] = output
                return hook
            
            # Register hook
            hook = self.model.decoder.decoder[self.layer_index][0].register_forward_hook(
                get_activation_hook('target_layer')
            )
            
            # Forward pass
            _, _, _, _ = self.model.forward(x, self.cat_list)
            
            # Get activation
            self.activation = activation['target_layer']
            
            # Remove hook
            hook.remove()
            
            return self.activation
    
    # Process each batch
    for minibatch in dataloader:
        x_batch = minibatch[0].to(device)
        cat_list = torch.split(minibatch[1].T.to(device), 1)
        
        # Get number of neurons by doing a forward pass
        with torch.no_grad():
            wrapper = LayerExtractor(model, layer_index, cat_list)
            sample_output = wrapper(x_batch[:1])
            n_neurons = sample_output.shape[1]
        
        # Compute attributions for each neuron using each method
        batch_attributions = {method: [] for method in methods_to_use}
        
        for neuron_idx in range(n_neurons):
            # Create a wrapper that outputs only this neuron
            class NeuronWrapper(torch.nn.Module):
                def __init__(self, model, layer_index, cat_list, neuron_idx):
                    super().__init__()
                    self.model = model
                    self.layer_index = layer_index
                    self.cat_list = cat_list
                    self.neuron_idx = neuron_idx
                    
                def forward(self, x):
                    activation = {}
                    
                    def get_activation_hook(name):
                        def hook(module, input, output):
                            activation[name] = output
                        return hook
                    
                    hook = self.model.decoder.decoder[self.layer_index][0].register_forward_hook(
                        get_activation_hook('target_layer')
                    )
                    
                    _, _, _, _ = self.model.forward(x, self.cat_list)
                    
                    hook.remove()
                    
                    # Return only the target neuron's activation
                    return activation['target_layer'][:, self.neuron_idx:self.neuron_idx+1]
            
            neuron_model = NeuronWrapper(model, layer_index, cat_list, neuron_idx)
            neuron_model.eval()
            
            # Baseline for DeepLift and Integrated Gradients (zeros)
            baseline = torch.zeros_like(x_batch)
            
            # Compute attributions for each method
            for method in methods_to_use:
                if method == 'saliency':
                    attr_method = Saliency(neuron_model)
                    attr = attr_method.attribute(x_batch, abs=False)
                    
                elif method == 'input_x_gradient':
                    attr_method = InputXGradient(neuron_model)
                    attr = attr_method.attribute(x_batch)
                    
                elif method == 'deeplift':
                    attr_method = DeepLift(neuron_model)
                    attr = attr_method.attribute(x_batch, baselines=baseline)
                    
                elif method == 'integrated_gradients':
                    attr_method = IntegratedGradients(neuron_model)
                    attr = attr_method.attribute(x_batch, baselines=baseline, n_steps=n_steps)
                
                # Convert to numpy and store
                attr_np = attr.detach().cpu().numpy()
                batch_attributions[method].append(attr_np)
        
        # Stack attributions for all neurons
        # Shape: (n_neurons, batch_size, n_genes) -> (batch_size, n_genes, n_neurons)
        for method in methods_to_use:
            batch_attr = np.stack(batch_attributions[method], axis=0)
            batch_attr = np.transpose(batch_attr, (1, 2, 0))
            method_results[method].append(batch_attr)
    
    # Concatenate all batches and aggregate if needed
    final_attributions = {}
    for method in methods_to_use:
        attributions = np.vstack(method_results[method])  # (n_cells, n_genes, n_neurons)
        
        if aggregate_cells:
            attributions = attributions.mean(axis=0)  # (n_genes, n_neurons)
        
        final_attributions[method] = attributions
    
    result = {
        'attributions': final_attributions,
        'gene_names': gene_names,
        'layer_index': layer_index,
        'n_neurons': n_neurons,
        'n_genes': n_genes,
        'methods_used': methods_to_use
    }
    
    return result


def _compute_single_layer_attribution_worker(layer_idx, model_path, adata_path, batch_size, aggregate_cells, methods, n_steps, device_str):
    """
    Helper function for parallel computation of a single layer.
    Uses file paths instead of objects to avoid CUDA serialization issues.
    """
    device = 'cpu'

    raise NotImplementedError("This approach needs model serialization")


def _compute_single_layer_simple(args):
    """
    Simplified worker function that computes attribution for a single layer.
    Receives all necessary data as arguments to avoid serialization issues.
    """
    (layer_idx, X_data, covs_data, gene_names, masks, layer_dims, 
     batch_size, aggregate_cells, methods, n_steps, model_params) = args
    
    pass


def compute_gene_to_all_neurons_attribution(
    model,
    adata,
    batch_size: int = 128,
    aggregate_cells: bool = True,
    methods: str = 'all',
    n_steps: int = 50,
    parallel: bool = False,  # Changed default to False due to CUDA issues
    n_jobs: Optional[int] = None
):
    """
    Compute attribution of each gene to each neuron in ALL decoder layers using multiple methods.
    
    """
    
    n_decoder_layers = len(model.decoder.decoder) - 1  # -1 for reconstruction layer
    
    if adata is None:
        adata = model.adata
    
    # Check if using CUDA
    using_cuda = next(model.parameters()).is_cuda
    if parallel and using_cuda:
        print("WARNING: Parallel processing with CUDA can cause errors.")
        print("Switching to sequential processing. To use parallel processing,")
        print("move model to CPU first: model_cpu = model.cpu()")
        parallel = False
    
    # Determine number of jobs
    if n_jobs is None:
        n_jobs = os.cpu_count()
    elif n_jobs < 1:
        n_jobs = 1
    
    # Sequential processing (RECOMMENDED for GPU)
    if not parallel or n_jobs == 1:
        results = {}
        print(f"Computing {n_decoder_layers} layers sequentially...")
        for layer_idx in tqdm(range(n_decoder_layers), desc="Computing layers"):
            results[layer_idx] = compute_gene_to_neuron_attribution(
                model=model,
                adata=adata,
                layer_index=layer_idx,
                batch_size=batch_size,
                aggregate_cells=aggregate_cells,
                methods=methods,
                n_steps=n_steps
            )
        return results
    
    # Parallel processing (ONLY for CPU models)
    print(f"Computing {n_decoder_layers} layers in parallel using {n_jobs} workers...")
    print("NOTE: Model must be on CPU for parallel processing to work correctly.")
    
    # Ensure model is on CPU for multiprocessing
    original_device = model.device
    model = model.cpu()
    
    # Create a context with 'spawn' method
    ctx = get_context('spawn')
    
    # Function to compute single layer (needs to be picklable)
    def compute_layer(layer_idx):
        return compute_gene_to_neuron_attribution(
            model=model,
            adata=adata,
            layer_index=layer_idx,
            batch_size=batch_size,
            aggregate_cells=aggregate_cells,
            methods=methods,
            n_steps=n_steps
        )
    
    # Use ThreadPoolExecutor instead of ProcessPoolExecutor to avoid CUDA issues
    from concurrent.futures import ThreadPoolExecutor
    
    results = {}
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        # Submit all tasks
        futures = {executor.submit(compute_layer, i): i for i in range(n_decoder_layers)}
        
        # Collect results with progress bar
        from tqdm import tqdm
        for future in tqdm(futures, total=n_decoder_layers, desc="Computing layers"):
            layer_idx = futures[future]
            results[layer_idx] = future.result()
    
    # Move model back to original device if needed
    if str(original_device) != 'cpu':
        model.to(original_device)
    
    return results


def get_top_genes_per_neuron(
    attribution_result: dict,
    method: str = 'saliency',
    top_k: int = 10,
    use_abs: bool = True
):
    """
    Get the top contributing genes for each neuron using a specific attribution method.

    """
    
    if method not in attribution_result['attributions']:
        raise ValueError(
            f"Method '{method}' not found. Available methods: {list(attribution_result['attributions'].keys())}"
        )
    
    attributions = attribution_result['attributions'][method]  # (n_genes, n_neurons)
    gene_names = attribution_result['gene_names']
    n_neurons = attribution_result['n_neurons']
    
    top_genes_dict = {}
    
    for neuron_idx in range(n_neurons):
        neuron_attr = attributions[:, neuron_idx]
        
        if use_abs:
            # Sort by absolute value
            top_indices = np.argsort(np.abs(neuron_attr))[-top_k:][::-1]
        else:
            # Sort by actual value (highest first)
            top_indices = np.argsort(neuron_attr)[-top_k:][::-1]
        
        top_genes = [(gene_names[i], neuron_attr[i]) for i in top_indices]
        top_genes_dict[neuron_idx] = top_genes
    
    return top_genes_dict


def get_top_neurons_per_gene(
    attribution_result: dict,
    method: str = 'saliency',
    top_k: int = 10,
    use_abs: bool = True
):
    """
    Get the top neurons influenced by each gene using a specific attribution method.
    """
    
    if method not in attribution_result['attributions']:
        raise ValueError(
            f"Method '{method}' not found. Available methods: {list(attribution_result['attributions'].keys())}"
        )
    
    attributions = attribution_result['attributions'][method]  # (n_genes, n_neurons)
    gene_names = attribution_result['gene_names']
    n_genes = attribution_result['n_genes']
    
    top_neurons_dict = {}
    
    for gene_idx in range(n_genes):
        gene_attr = attributions[gene_idx, :]
        
        if use_abs:
            # Sort by absolute value
            top_indices = np.argsort(np.abs(gene_attr))[-top_k:][::-1]
        else:
            # Sort by actual value (highest first)
            top_indices = np.argsort(gene_attr)[-top_k:][::-1]
        
        top_neurons = [(int(i), gene_attr[i]) for i in top_indices]
        top_neurons_dict[gene_names[gene_idx]] = top_neurons
    
    return top_neurons_dict


def visualize_gene_neuron_heatmap(
    attribution_result: dict,
    method: str = 'saliency',
    top_genes: int = 50,
    figsize: tuple = (12, 10),
    save_path: Optional[str] = None
):
    """
    Create a heatmap visualization of gene-to-neuron attributions for a specific method.
    """
    
    attributions = attribution_result['attributions'][method]  # (n_genes, n_neurons)
    gene_names = attribution_result['gene_names']
    
    # Select top genes by total absolute attribution
    gene_importance = np.abs(attributions).sum(axis=1)
    top_gene_indices = np.argsort(gene_importance)[-top_genes:][::-1]
    
    # Subset data
    plot_data = attributions[top_gene_indices, :]
    plot_genes = [gene_names[i] for i in top_gene_indices]
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        plot_data,
        xticklabels=[f"N{i}" for i in range(attributions.shape[1])],
        yticklabels=plot_genes,
        cmap='RdBu_r',
        center=0,
        cbar_kws={'label': 'Attribution Score'},
        ax=ax
    )
    
    ax.set_xlabel('Neuron Index')
    ax.set_ylabel('Gene')
    ax.set_title(f'Gene-to-Neuron Attribution - {method.replace("_", " ").title()} (Layer {attribution_result["layer_index"]})')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return fig


def compare_attribution_methods(
    attribution_result: dict,
    gene_name: str,
    neuron_idx: Optional[int] = None,
    figsize: tuple = (10, 6)
):
    """
    Compare different attribution methods for a specific gene or neuron.
    """
    
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required for visualization")
        return
    
    gene_names = attribution_result['gene_names']
    if gene_name not in gene_names:
        raise ValueError(f"Gene '{gene_name}' not found in gene list")
    
    gene_idx = gene_names.index(gene_name)
    methods = attribution_result['methods_used']
    
    if neuron_idx is not None:
        # Compare specific neuron across methods
        scores = []
        for method in methods:
            attr = attribution_result['attributions'][method]
            scores.append(attr[gene_idx, neuron_idx])
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(methods, scores)
        ax.set_xlabel('Attribution Method')
        ax.set_ylabel('Attribution Score')
        ax.set_title(f'{gene_name} → Neuron {neuron_idx}')
        ax.set_xticklabels([m.replace('_', '\n') for m in methods], rotation=0)
        plt.tight_layout()
        plt.show()
        
    else:
        # Show top neurons for each method
        fig, axes = plt.subplots(1, len(methods), figsize=(5*len(methods), 6))
        if len(methods) == 1:
            axes = [axes]
        
        for idx, method in enumerate(methods):
            attr = attribution_result['attributions'][method]
            gene_attr = attr[gene_idx, :]
            
            # Get top 10 neurons
            top_10 = np.argsort(np.abs(gene_attr))[-10:][::-1]
            
            axes[idx].barh(range(10), gene_attr[top_10])
            axes[idx].set_yticks(range(10))
            axes[idx].set_yticklabels([f'N{i}' for i in top_10])
            axes[idx].set_xlabel('Attribution Score')
            axes[idx].set_title(method.replace('_', ' ').title())
            axes[idx].invert_yaxis()
        
        fig.suptitle(f'Top Neurons for {gene_name} (Different Methods)')
        plt.tight_layout()
        plt.show()
    
    return fig



## old code
import torch
import numpy as np
from typing import Optional, List, Union
from anndata import AnnData

try:
    from captum.attr import Saliency, InputXGradient, DeepLift, IntegratedGradients
except ImportError:
    raise ImportError("Install captum: pip install captum")


def compute_gene_to_neuron_attribution(
    model,
    adata: Optional[AnnData] = None,
    layer_index: int = 0,
    batch_size: int = 128,
    aggregate_cells: bool = True,
    methods: Union[str, List[str]] = 'all',
    n_steps: int = 50
):
    """Compute gene-to-neuron attribution for a single layer using multiple methods."""
    
    model.eval()
    device = model.device
    
    if adata is None:
        adata = model.adata
    
    # Parse methods
    available_methods = ['saliency', 'input_x_gradient', 'deeplift', 'integrated_gradients']
    if methods == 'all':
        methods_to_use = available_methods
    elif isinstance(methods, str):
        methods_to_use = [methods]
    else:
        methods_to_use = methods
    
    gene_names = adata.uns['_ontovae']['genes']
    n_genes = len(gene_names)
    
    # Prepare data
    covs = model._cov_tensor(adata)
    from cobra_ai.module.utils import FastTensorDataLoader
    
    dataloader = FastTensorDataLoader(
        torch.tensor(adata.X.todense(), dtype=torch.float32),
        covs,
        batch_size=batch_size,
        shuffle=False
    )
    
    method_results = {method: [] for method in methods_to_use}
    
    for minibatch in dataloader:
        x_batch = minibatch[0].to(device)
        cat_list = torch.split(minibatch[1].T.to(device), 1)
        
        # Get number of neurons
        with torch.no_grad():
            activation = {}
            def hook(module, input, output):
                activation['target'] = output
            h = model.decoder.decoder[layer_index][0].register_forward_hook(hook)
            model.forward(x_batch, cat_list)
            h.remove()
            n_neurons = activation['target'].shape[1]
        
        batch_attributions = {method: [] for method in methods_to_use}
        
        for neuron_idx in range(n_neurons):
            class NeuronWrapper(torch.nn.Module):
                def __init__(self, model, layer_index, cat_list, neuron_idx):
                    super().__init__()
                    self.model = model
                    self.layer_index = layer_index
                    self.cat_list = cat_list
                    self.neuron_idx = neuron_idx
                    
                def forward(self, x):
                    activation = {}
                    def hook(module, input, output):
                        activation['target'] = output
                    h = self.model.decoder.decoder[self.layer_index][0].register_forward_hook(hook)
                    self.model.forward(x, self.cat_list)
                    h.remove()
                    return activation['target'][:, self.neuron_idx:self.neuron_idx+1]
            
            neuron_model = NeuronWrapper(model, layer_index, cat_list, neuron_idx)
            neuron_model.eval()
            baseline = torch.zeros_like(x_batch)
            
            for method in methods_to_use:
                if method == 'saliency':
                    attr_method = Saliency(neuron_model)
                    attr = attr_method.attribute(x_batch, abs=False)
                elif method == 'input_x_gradient':
                    attr_method = InputXGradient(neuron_model)
                    attr = attr_method.attribute(x_batch)
                elif method == 'deeplift':
                    attr_method = DeepLift(neuron_model)
                    attr = attr_method.attribute(x_batch, baselines=baseline)
                elif method == 'integrated_gradients':
                    attr_method = IntegratedGradients(neuron_model)
                    attr = attr_method.attribute(x_batch, baselines=baseline, n_steps=n_steps)
                
                batch_attributions[method].append(attr.detach().cpu().numpy())
        
        for method in methods_to_use:
            batch_attr = np.stack(batch_attributions[method], axis=0)
            batch_attr = np.transpose(batch_attr, (1, 2, 0))
            method_results[method].append(batch_attr)
    
    final_attributions = {}
    for method in methods_to_use:
        attributions = np.vstack(method_results[method])
        if aggregate_cells:
            attributions = attributions.mean(axis=0)
        final_attributions[method] = attributions
    
    return {
        'attributions': final_attributions,
        'gene_names': gene_names,
        'layer_index': layer_index,
        'n_neurons': n_neurons,
        'n_genes': n_genes,
        'methods_used': methods_to_use
    }


def compute_gene_to_all_neurons_attribution(
    model,
    adata: Optional[AnnData] = None,
    batch_size: int = 128,
    aggregate_cells: bool = True,
    methods: Union[str, List[str]] = 'all',
    n_steps: int = 50
):
    """Compute attribution for all decoder layers sequentially."""
    
    if adata is None:
        adata = model.adata
    
    n_decoder_layers = len(model.decoder.decoder) - 1
    
    results = {}
    for layer_idx in range(n_decoder_layers):
        print(f"Computing gene-to-neuron attribution for decoder layer {layer_idx}...")
        results[layer_idx] = compute_gene_to_neuron_attribution(
            model=model,
            adata=adata,
            layer_index=layer_idx,
            batch_size=batch_size,
            aggregate_cells=aggregate_cells,
            methods=methods,
            n_steps=n_steps
        )
    
    return results

def compute_gene_to_all_neurons_attribution2(
    model,
    adata: Optional[AnnData] = None,
    batch_size: int = 128,
    aggregate_cells: bool = True,
    methods: Union[str, List[str]] = 'all',
    n_steps: int = 50,
    n_jobs: int = -1  # -1 = use all CPU cores
):
    """
    Compute attribution for all decoder layers in parallel (CPU only).
    """

    if adata is None:
        adata = model.adata

    n_decoder_layers = len(model.decoder.decoder) - 1

    def process_layer(layer_idx):
        print(f"Starting layer {layer_idx}")
        result = compute_gene_to_neuron_attribution(
            model=model,
            adata=adata,
            layer_index=layer_idx,
            batch_size=batch_size,
            aggregate_cells=aggregate_cells,
            methods=methods,
            n_steps=n_steps
        )
        print(f"Finished layer {layer_idx}")
        return layer_idx, result

    results_list = Parallel(n_jobs=n_jobs)(
        delayed(process_layer)(layer_idx)
        for layer_idx in tqdm(range(n_decoder_layers), desc="Computing layers")
    )

    results = {layer_idx: result for layer_idx, result in results_list}

    return results

from functools import reduce
def compute_attr_df(results, layer_id, methods, df_ontologie, pathway_map, path_to_save):
    list_df_methods = []
    for method_name in methods:
        layer_arr= results[layer_id][f'importance_{method_name}']
        layer_arr_avr = average_attr(layer_arr, 3)
        list_pathways = df_ontologie[df_ontologie['depth'] == layer_id]['Name'].tolist()
        df_attr = pd.DataFrame(layer_arr_avr)
        df_attr.index = list_genes_ontologie
        df_attr_melt = df_attr.reset_index().rename(columns={'index': 'gene'}).melt(
            id_vars='gene',     
            var_name='latent_neuron',  
            value_name=method_name
        )
        df_attr_melt['pathway_name'] = df_attr_melt['latent_neuron'].map(pathway_map)
        list_df_methods.append(df_attr_melt)
    #df_layer = pd.concat(list_df_methods, axis=1)
    df_layer = reduce(
        lambda left, right: pd.merge(
            left, right, 
            on=left.columns.intersection(right.columns).tolist(), 
            how='outer'
        ),
        list_df_methods
    )
    df_layer['depth'] = layer_id
    if path_to_save:
        os.makedirs(path_to_save, exist_ok=True)
        df_layer.to_csv(path_to_save + f'attribution_df_layer_{layer_id}_{name_model}_{name_dataset}.csv')
    return df_layer

def average_attr(array_attr, nb_neurons):
    return np.array(np.split(array_attr, array_attr.shape[1]/nb_neurons, axis=1)).mean(axis=2).T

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