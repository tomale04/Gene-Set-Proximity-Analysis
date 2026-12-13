import numpy as np, pandas as pd, networkx as nx
import node2vec as n2v # type: ignore
from gensim.models import Word2Vec # type: ignore
import os
from sklearn.metrics.pairwise import cosine_distances
import sys
import time


class PPI():
    """
    A protein protein interaction network.
    
    ===Attributes===
    interaction_data = the input data depicting whihc proteins interact.
    proteins = a list of all the proteins present in the protein interaction dataset.
    disease_genes = a list of known disease genes.
    ppi_graph = the protein-protein interaction network.
    """
    def __init__(self):
        """
        Initialize a PPI class object.

        Inputs:
            None

        Returns:
            None
        """

        self.interaction_data = None
        self.proteins = None
        self.disease_genes = None
        self.ppi_graph = None

        return

    def load_data(self, diseaseGeneFile, interactionNetworkFile):
        """
        Use the interactionNetworkFile to initialize self.interaction_data and self.proteins.
        Use diseaseGeneFile to initialize self.disease_genes.

        Inputs:
            interactionNetworkFile = Path to the interaction network dataset which contains a
            list of pairs proteins which interact with eachother.
            diseaseGeneFile = Path to the disease gene dataset which contains a list of known 
            disease genes.

        Returns:
            None. Initializes self.interaction_data, self.proteins, and self.disease_genes.
        """

        self.interaction_data = pd.read_table(
            interactionNetworkFile,
            header=None,
            sep=r'\s+',
            names=['protein1', 'protein2', 'weights'])

        self.proteins = tuple(pd.unique(
            self.interaction_data[['protein1', 'protein2']].values.ravel())
            )

        disease_genes_df = pd.read_table(diseaseGeneFile, 
                              header=None,
                              sep=r'\s+',
                              names=['genes'])
        
        self.disease_genes = disease_genes_df['genes'].to_list()

        return

    def create_ppi_graph(self):
        """
        Create the networkx graph object which represents the protein-protein
        interaction network.

        Inputs:
            None
        
        Returns:
            None. Initializes self.ppi_graph as a NetworkX graph.
        """

        self.ppi_graph = nx.Graph()

        self.ppi_graph.add_nodes_from(self.proteins) # type: ignore

        edges = self.interaction_data[ # type: ignore
            ['protein1', 'protein2']
        ].itertuples(index=False, name=None)

        self.ppi_graph.add_edges_from(edges)

        return
    
    def calculate_embedding(self):
        """
        Calculate the embeddings of each of the nodes in the PPI network.

        Inputs:
            None
        
        Returns: 
            self.proteins = a list of the nodes in the graph.
            embeddings = a list of node embeddings, in the order of the nodes
            in the graph.
        Note: the output parameters should be converted to lists before being returned.
        """

        # Make the graph.
        self.create_ppi_graph()

        if os.path.exists("node2vec_pretrained"):

            model = Word2Vec.load("node2vec_pretrained")

            print("loaded pretrained model successfuly")

        else:

            node2vec = n2v.Node2Vec(
                graph = self.ppi_graph,
                dimensions = 64,
                walk_length=30,
                num_walks=100,
                workers=1,
                seed=42
            )

            model = node2vec.fit(
                window=3,
                min_count=1,
                batch_words=4
            )

            model.save("node2vec_pretrained")

        embeddings = np.array([model.wv[protein] for protein in self.proteins]) # type: ignore

        return list(self.proteins), embeddings.tolist() # type: ignore

    def get_close_genes(self, gene_nodes, gene_embeddings, threshold):
        """
        Produce a set of genes which are predicted similar to the given set of known disease genes.

        Input:
            gene_nodes = list of known disease genes.
            gene_embeddings = list of gene_embeddings.
            threshold = a similarity threshold representing the maximum distance between
            two similar nodes.

        Returns:
            close_genes = a set of similar genes, including the list of known disease
            genes.
        """

        gene_nodes = np.asarray(gene_nodes)
        gene_embeddings = np.asarray(gene_embeddings)

        disease_indices = [
            i for i, gene in enumerate(gene_nodes)
            if gene in self.disease_genes
        ]

        # Check the case that no genes are predicted.
        if len(disease_indices) == 0:
            return set(self.disease_genes) # type: ignore

        # Compute distances of node embeddings with nodes in the gene set.
        disease_embeddings = gene_embeddings[disease_indices]
        distances = cosine_distances(disease_embeddings, gene_embeddings)

        # Select the close genes.
        closeness_condition = np.any(distances <= threshold, axis=0)
        close_genes = set(gene_nodes[closeness_condition])

        # Add the known disease genes.
        close_genes.update(self.disease_genes) # type: ignore

        return close_genes


def main():
    """
    Run the ppi.py file on a specified set of command line inputs.
    Write the output to the data/ folder.
    """
    disease_file = sys.argv[1]
    interaction_file = sys.argv[2]
    t = 0.05

    ppi = PPI()

    ppi.load_data(
        diseaseGeneFile=disease_file,
        interactionNetworkFile=interaction_file
    )

    gene_nodes, gene_embeddings = ppi.calculate_embedding()

    close_genes = ppi.get_close_genes(
        gene_nodes=gene_nodes,
        gene_embeddings=gene_embeddings,
        threshold=t)

    with open("data/predicted_genes.gmt", "w") as f:
        f.write(
            "\t".join(
                ["pathway_name", "description"] +
                sorted(close_genes)
            ) + "\n"
        )

if __name__ == "__main__":
    main()