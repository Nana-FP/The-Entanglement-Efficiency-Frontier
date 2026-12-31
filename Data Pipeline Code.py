"""
Data Processing Pipeline for Entanglement Efficiency Frontier Project
"""

import gzip
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

DATA_DIR = "/home/user/workspace/entanglement_efficiency_frontier/data"
RESULTS_DIR = "/home/user/workspace/entanglement_efficiency_frontier/data"

print("=" * 60)
print("Step 1: Loading sample lists")
print("=" * 60)

with open(f"{DATA_DIR}/dlbc_tumor_xena.txt") as f:
    dlbc_samples = [line.strip() for line in f if line.strip()]
print(f"DLBC tumor samples: {len(dlbc_samples)}")

with open(f"{DATA_DIR}/gtex_whole_blood_xena.txt") as f:
    wb_samples = [line.strip() for line in f if line.strip()]
print(f"GTEx whole blood samples: {len(wb_samples)}")

print("\n" + "=" * 60)
print("Step 2: Extracting DLBC tumor expression data from TCGA file")
print("=" * 60)


with gzip.open(f"{DATA_DIR}/tcga_RSEM_gene_tpm.gz", "rt") as f:
    header = f.readline().strip()
    all_tcga_samples = header.split('\t')[1:]  # skip gene ID column

# Find column indices for DLBC samples
dlbc_col_indices = [0]  # gene ID column
dlbc_col_names = ["gene_id"]
for i, s in enumerate(all_tcga_samples):
    if s in dlbc_samples:
        dlbc_col_indices.append(i + 1)  # +1 because gene_id is column 0
        dlbc_col_names.append(s)

print(f"Found {len(dlbc_col_indices) - 1} DLBC columns in TCGA file")

# Read only DLBC columns using pandas
print("Reading TCGA data (this may take a few minutes)...")
tcga_df = pd.read_csv(
    f"{DATA_DIR}/tcga_RSEM_gene_tpm.gz",
    sep='\t',
    usecols=dlbc_col_indices,
    names=dlbc_col_names,
    header=0,
    index_col=0
)
print(f"TCGA DLBC data: {tcga_df.shape[0]} genes x {tcga_df.shape[1]} samples")

print("\n" + "=" * 60)
print("Step 3: Extracting GTEx whole blood expression data")
print("=" * 60)

# Read header to find column indices
with gzip.open(f"{DATA_DIR}/gtex_RSEM_gene_tpm.gz", "rt") as f:
    header = f.readline().strip()
    all_gtex_samples = header.split('\t')[1:]

# Find column indices for whole blood samples
wb_col_indices = [0]  # gene ID column
wb_col_names = ["gene_id"]
for i, s in enumerate(all_gtex_samples):
    if s in wb_samples:
        wb_col_indices.append(i + 1)
        wb_col_names.append(s)

print(f"Found {len(wb_col_indices) - 1} whole blood columns in GTEx file")

# Read only whole blood columns
print("Reading GTEx data (this may take a few minutes)...")
gtex_df = pd.read_csv(
    f"{DATA_DIR}/gtex_RSEM_gene_tpm.gz",
    sep='\t',
    usecols=wb_col_indices,
    names=wb_col_names,
    header=0,
    index_col=0
)
print(f"GTEx whole blood data: {gtex_df.shape[0]} genes x {gtex_df.shape[1]} samples")

# merging
print("\n" + "=" * 60)
print("Step 4: Merging data and creating labels")
print("=" * 60)

# Align genes (intersection)
common_genes = tcga_df.index.intersection(gtex_df.index)
print(f"Common genes: {len(common_genes)}")

tcga_aligned = tcga_df.loc[common_genes]
gtex_aligned = gtex_df.loc[common_genes]

# Log2 transform (TPM + 1), handling any negative values
tcga_clean = tcga_aligned.clip(lower=0)
gtex_clean = gtex_aligned.clip(lower=0)
tcga_log2 = np.log2(tcga_clean + 1)
gtex_log2 = np.log2(gtex_clean + 1)

# Drop genes with NaN or inf values
tcga_log2 = tcga_log2.replace([np.inf, -np.inf], np.nan).dropna()
gtex_log2 = gtex_log2.replace([np.inf, -np.inf], np.nan).dropna()

# Create combined dataset
X = pd.concat([tcga_log2, gtex_log2], axis=1)
y = np.array([1] * tcga_log2.shape[1] + [0] * gtex_log2.shape[1])  # 1=tumor, 0=normal
print(f"Combined data: {X.shape[0]} genes x {X.shape[1]} samples")
print(f"Tumor samples: {sum(y == 1)}, Normal samples: {sum(y == 0)}")

print("\n" + "=" * 60)
print("Step 5: Differential expression analysis (Mann-Whitney U test)")
print("=" * 60)

tumor_data = X.iloc[:, y == 1]
normal_data = X.iloc[:, y == 0]

p_values = []
effect_sizes = []
gene_names = []

for i, gene in enumerate(X.index):
    t_vals = tumor_data.iloc[i].values
    n_vals = normal_data.iloc[i].values
    
    try:
        stat, p = stats.mannwhitneyu(t_vals, n_vals, alternative='two-sided')
        # Effect size: rank-biserial correlation
        n1, n2 = len(t_vals), len(n_vals)
        effect = (stat - n1 * n2 / 2) / (n1 * n2 / 2)  # rank-biserial
        
        p_values.append(p)
        effect_sizes.append(abs(effect))
        gene_names.append(gene)
    except:
        p_values.append(1.0)
        effect_sizes.append(0.0)
        gene_names.append(gene)

# Multiple testing correction (Benjamini-Hochberg)
from statsmodels.stats.multitest import multipletests
_, adj_p_values, _, _ = multipletests(p_values, method='fdr_bh')

# Create results dataframe
de_results = pd.DataFrame({
    'gene': gene_names,
    'p_value': p_values,
    'adj_p_value': adj_p_values,
    'effect_size': effect_sizes
})

# Use uncorrected p-values for gene selection (FDR too strict with small sample size)
sig_genes = de_results[de_results['p_value'] < 0.001].sort_values('effect_size', ascending=False)
print(f"Differentially expressed genes (p < 0.001): {len(sig_genes)}")
print(f"Genes with FDR < 0.05: {sum(de_results['adj_p_value'] < 0.05)}")

# If not enough genes, relax threshold
if len(sig_genes) < 50:
    sig_genes = de_results[de_results['p_value'] < 0.01].sort_values('effect_size', ascending=False)
    print(f"Relaxed to p < 0.01: {len(sig_genes)} genes")

if len(sig_genes) < 50:
    sig_genes = de_results.sort_values('p_value').head(100)
    print(f"Using top 100 genes by p-value: {len(sig_genes)} genes")

# Select top 50 genes by effect size for feature reduction
top_genes = sig_genes.head(50)['gene'].values
print(f"Selected top {len(top_genes)} genes for PCA")

# Extract expression data for top genes
X_top = X.loc[top_genes].T  # samples x genes
print(f"Top genes data: {X_top.shape}")

print("\n" + "=" * 60)
print("Step 6: PCA dimensionality reduction")
print("=" * 60)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_top)

# Apply PCA for different qubit counts
for n_components in [4, 6, 8]:
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    
    # Save processed data
    np.savez(
        f"{RESULTS_DIR}/processed_data_{n_components}q.npz",
        X=X_pca,
        y=y,
        explained_variance=pca.explained_variance_ratio_,
        gene_names=top_genes[:n_components]  # Just for reference
    )
    total_var = sum(pca.explained_variance_ratio_)
    print(f"PCA({n_components} components): {total_var*100:.1f}% variance explained, data shape: {X_pca.shape}")

# Save the full top-genes expression data
X_top.to_csv(f"{RESULTS_DIR}/top_genes_expression.csv")
np.save(f"{RESULTS_DIR}/labels.npy", y)

# Save DE results
de_results.to_csv(f"{RESULTS_DIR}/differential_expression_results.csv", index=False)

print("\n" + "=" * 60)
print("Data processing complete!")
print("=" * 60)
print(f"Output files in {RESULTS_DIR}/:")
print(f"  - processed_data_4q.npz (4 features, for 4-qubit circuits)")
print(f"  - processed_data_6q.npz (6 features, for 6-qubit circuits)")
print(f"  - processed_data_8q.npz (8 features, for 8-qubit circuits)")
print(f"  - top_genes_expression.csv (top 50 genes expression matrix)")
print(f"  - labels.npy (1=tumor, 0=normal)")
print(f"  - differential_expression_results.csv (full DE analysis)")
