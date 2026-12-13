import sys
import pandas as pd
import numpy as np
import random
import time

"""
NOTE: I was originally running 1000 permutations by accident, so I was 
having a LOT of trouble with the autograder. After a few hours of frustration,
I had to get Claude to help me optimize my code, which in hindsight was 
unneccessary as the code I wrote myself would have run the 100 permutations in
around 20 seconds. If the code below (and some of the methodology for the 
get_enrichment_score() function seems overcomplicated), that is why. Unfortunately 
I did not save a copy of the old code I wrote, so I am just submitting this.
"""

class GSEA():
    """
    Object to hold and run the Gene Set Enrichment Analysis algorithm.
    
    ===Attributes===
        gene_sets = dictionary where keys are gene set names, values are gene sets.
        expression_data = the gene expression data as a pandas dataframe.
        ispatient_one_hot = one hot encoding of diseased patients and control groups.
        gene_index_map = dictionary mapping a gene name to its index.
        total_num_genes = total number of genes in the dataset.
        n_samples = number of samples (patients).
        n_patients = number of diseased patients.
        num_gene_sets = the number of gene sets.
    """

    def __init__(self):
        """
        Initialize a GSEA class object.

        Inputs:
            None

        Returns:
            None
        """


        self.gene_sets = None
        self.expression_data = None
        self.ispatient_one_hot = None
        self.gene_index_map = None

        self.total_num_genes = None
        self.n_samples = None
        self.n_patients = None
        self.num_gene_sets = None

        return

    def load_data(self, expfile, sampfile, genesets):
        """
        Load in the three input files. Initialize the variables set to 
        None in the __init__() function.

        Inputs:
            expfile = Path to the gene expression dataset.
            sampfile = Path to the sample file indicating which observations 
            are diseased vs control.
            genesets = Path to the gene set file.
        
        Returns:
            None. Initializes all the attributes in the __init__() function.
        """

        gene_set_dict = {}

        with open(genesets, 'r') as f:
            for line in f:
                row_data = line.strip().split('\t')
                gene_set_dict[row_data[0]] = row_data[2:]

        self.gene_sets = gene_set_dict

        samples_df = pd.read_csv(
            sampfile, sep='\t', header=None, names=['sample', 'group']
        )

        # Store the ordering of the samples.
        sample_order = samples_df['sample'].tolist()

        expression_temp = pd.read_csv(expfile, sep='\t').set_index('SYMBOL')

        # Re-order columns based on ordering in sampfile
        expression_temp = expression_temp[sample_order]

        # Store original ordering of genes.
        self.gene_index_map = {gene: i for i, gene in enumerate(expression_temp.index)}

        self.total_num_genes = len(list(self.gene_index_map.keys()))

        # One-hot encoding of groups.
        self.ispatient_one_hot = samples_df['group'].to_numpy()

        # Number of samples, patients, and gene sets.
        self.n_samples = len(self.ispatient_one_hot)
        self.n_patients = sum(self.ispatient_one_hot)
        self.num_gene_sets = len(list(self.gene_sets.keys()))

        self.expression_data = expression_temp.to_numpy(dtype=float)
        
        return

    def get_gene_rank_order(self, one_hot_encoding=None) -> list:
        """
        Rank the genes based on their log_2 fold change between 
        endometriosis patients and healthy donors.

        Inputs:
            one_hot_encoding = optional parameter depicting the one hot
            encoding of the patients and controls.

        Returns:
            gene_rank_order = list of genes in their ranked order.
        """

        if one_hot_encoding is None:
            one_hot_encoding = self.ispatient_one_hot

        genes = list(self.gene_index_map.keys()) # type: ignore
        expression = self.expression_data

        N_patients = self.n_patients
        N_control = self.n_samples - N_patients # type: ignore

        # Make a one hot encoding for the control group.
        control_one_hot = 1 - one_hot_encoding # type: ignore

        # Compute within group means as normalized inner product with one hot encodings.
        patient_means = (
            expression @ one_hot_encoding / N_patients # type: ignore
        )

        control_means = (
            expression @ control_one_hot / N_control
        )

        logFC = patient_means - control_means

        # List of tuples associating each gene with its log fold change.
        genes_and_logFC = list(zip(genes, logFC))

        # Sort by log fold change.
        genes_ranked = sorted(
            genes_and_logFC,
            key=lambda item: item[1]
        )

        return [gene for gene, _ in reversed(genes_ranked)]

    def _enrichment_score_from_rank_positions(
            self,
            gene_indices,
            rank_positions,
            up_step,
            down_step,
            hit_numbers=None
    ) -> float:
        """
        Given a gene set and a specific set of rankings, compute the 
        enrichment score.

        Inputs:
            gene_indices = indices of genes in the gene set.
            rank_positions = rankings of genes in the gene set.
            up_step = score assigned to a upwards step.
            down_step = score assigned to a downwards step.
            hit_numbers = positions at which positive steps happen.
        
        Returns:
            best_score = the enrichment score.
        """
        G = len(gene_indices)

        # Find ranked positions of gene set's members
        hit_positions = np.sort(rank_positions[gene_indices])

        if hit_numbers is None:
            hit_numbers = np.arange(G, dtype=np.intp)

        # Before hit j, there have been hit_numbers[j] hits
        # and hit_positions[j] - hit_numbers[j] non-hits.
        misses_before_hit = hit_positions - hit_numbers

        # Compute the running sum immediately before and
        # immediately after each hit.
        score_before_hit = (
            hit_numbers * up_step
            - misses_before_hit * down_step
        )

        score_after_hit = (
            (hit_numbers + 1) * up_step
            - misses_before_hit * down_step
        )

        # Take the supremum (positive scores only!)
        best_score = float(np.max(score_after_hit))

        return best_score

    def get_enrichment_score(
            self, 
            geneset, 
            one_hot_encoding=None, 
            all_genes_ranked=None
    ) -> float:
        """
        Given a geneset, a one-hot encoding of the patient/control groups. and
        a ranking, compute the enrichment score.

        Inputs:
            geneset = the geneset
            one_hot_encoding = one-hot encoding of patient/control groups.
            all_genes_ranked = the entire set of genes, ranked from highest
            to lowest mean log fold change 

        Returns:
            The enrichment score, computed using the helper function
            _enrichment_score_from_rank_positions().
        """

        if one_hot_encoding is None:
            one_hot_encoding = self.ispatient_one_hot
        
        if all_genes_ranked is None:
            all_genes_ranked = self.get_gene_rank_order(one_hot_encoding)
        

        N = self.total_num_genes

        if isinstance(geneset, str):
            if geneset in self.gene_sets: # type: ignore
                geneset = self.gene_sets[geneset] # type: ignore
            else:
                geneset = [geneset]
        else:
            geneset = list(geneset)

        # Remove duplicates and convert gene symbols to indices.
        geneset = list(set(geneset))

        if geneset and isinstance(geneset[0], str):
            gene_indices = np.asarray(
                [
                    self.gene_index_map[gene] # type: ignore
                    for gene in geneset
                    if gene in self.gene_index_map # type: ignore
                ],
                dtype=np.intp
            )
        else:
            gene_indices = np.asarray(geneset, dtype=np.intp)
            gene_indices = gene_indices[
                (gene_indices >= 0) & (gene_indices < N) # type: ignore
            ]

        # Convert all_genes_ranked to an array containing
        # just the indices in ranked order
        ranked_indices = np.fromiter(
            (self.gene_index_map[gene] for gene in all_genes_ranked), # type: ignore
            dtype=np.intp,
            count=N # type: ignore
        ) # type: ignore

        # Create a lookup table for ranking of each gene.
        rank_positions = np.empty(N, dtype=np.intp) # type: ignore
        rank_positions[ranked_indices] = np.arange(N, dtype=np.intp)

        G = len(gene_indices)
        
        # Define step sizes.
        up_step = np.sqrt((N - G) / G) # type: ignore
        down_step = np.sqrt(G / (N - G)) # type: ignore

        return round(
                self._enrichment_score_from_rank_positions(
                gene_indices,
                rank_positions,
                up_step,
                down_step
            ),
            2
        )

    def _permute_one_hot(self) -> np.array: # type: ignore
        """
        Randomly permute the one-hot encoding of patients/control groups.
        Used in the permutation test.
        
        Inputs:
            None

        Returns:
            one_hot_encoding = the permuted one-hot encoding, a numpy array.
        """
        indices = random.sample(
            list(range(0, self.n_samples)),  # type: ignore
            self.n_patients # type: ignore
        )
        
        one_hot_encoding = np.zeros(self.n_samples, dtype=int) # type: ignore
        one_hot_encoding[indices] = 1

        return one_hot_encoding

    def get_sig_sets(self, p) -> list:
        """
        Perform a permutation test to determine which gene sets are
        significantly enriched.
        
        Inputs:
            p = the threshold p-value.
        
        Outputs:
            sig_sets = a list of gene sets (names) which are significantly enriched.
        """

        n_permutations = 100
        N = self.total_num_genes

        gene_set_names = list(self.gene_sets.keys()) # type: ignore
        gene_set_indices = [
            np.fromiter(
                {
                    self.gene_index_map[gene] # type: ignore
                    for gene in genes 
                    if gene in self.gene_index_map
                },
                dtype=np.intp
            )
            for genes in self.gene_sets.values() # type: ignore
        ]

        observed_ranking = self.get_gene_rank_order()

        # This is similar to the lookup table in get_enrichment_score()
        ranked_indices = np.fromiter(
            (self.gene_index_map[gene] for gene in observed_ranking), # type: ignore
            dtype=np.intp,
            count=N # type: ignore
        ) # type: ignore

        rank_positions = np.empty(N, dtype=np.intp) # type: ignore
        rank_numbers = np.arange(N, dtype=np.intp)
        rank_positions[ranked_indices] = rank_numbers

        # Precompute up and down step magnitudes.
        set_sizes = np.array(
            [len(genes) for genes in gene_set_indices],
            dtype=np.intp
        )

        up_steps = np.sqrt((N - set_sizes) / set_sizes) # type: ignore
        down_steps = np.sqrt(set_sizes / (N - set_sizes)) # type: ignore

        # Precompute the hit numbers for each gene set.
        hit_numbers = [
            np.arange(G, dtype=np.intp)
            for G in set_sizes
        ]

        # Now we can compute the observed enrichment scores.
        observed_ES = np.full(
            len(gene_set_indices),
            np.nan, dtype=float
            )

        for j in range(len(gene_set_indices)):
            observed_ES[j] = self._enrichment_score_from_rank_positions(
                gene_set_indices[j],
                rank_positions,
                up_steps[j],
                down_steps[j],
                hit_numbers[j]
            )

        num_higher_ES = np.zeros(len(gene_set_indices), dtype=np.int64)

        for i in range(n_permutations):

            # Permute the group labels.
            one_hot_permuted = self._permute_one_hot()

            # Rank the genes under this permutation.
            permuted_ranking = self.get_gene_rank_order(
                one_hot_encoding=one_hot_permuted
            )

            # Create the ranking lookup table for this permutation
            ranked_indices = np.fromiter(
                (self.gene_index_map[gene] for gene in permuted_ranking), # type: ignore
                dtype=np.intp,
                count=N # type: ignore
            ) # type: ignore

            rank_positions[ranked_indices] = rank_numbers

            for j in range(len(gene_set_indices)):
                # Compute ES for this permutation
                perm_ES = self._enrichment_score_from_rank_positions(
                    gene_set_indices[j],
                    rank_positions,
                    up_steps[j],
                    down_steps[j],
                    hit_numbers[j]
                )

                if perm_ES >= observed_ES[j]:
                    num_higher_ES[j] += 1

        raw_p_values = num_higher_ES / n_permutations

        corrected_p_values = np.minimum(
            raw_p_values * len(gene_set_indices),
            1.0
            )
        
        sig_sets = [
            name
            for name, corrected_p in zip(
                gene_set_names,
                corrected_p_values
            )
            if corrected_p < p
        ]

        return sig_sets

def main():
    """
    Run the gsea.py file on a specified set of command line inputs.
    """
    exp_file = sys.argv[1]
    samp_file = sys.argv[2]
    kegg_file = sys.argv[3]

    gsea = GSEA()

    gsea.load_data(expfile=exp_file, sampfile=samp_file, genesets=kegg_file)
    result = gsea.get_sig_sets(0.1)

if __name__ == "__main__":
    main()