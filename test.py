# unit tests here
import unittest
import ppi_local
import gsea
import tempfile
import os
import numpy as np

interactionNetworkFile_path = 'data/interaction_network_filtered.txt'
diseaseGeneFile_path = 'data/disease_gene_list.txt'

PPI_test = ppi_local.PPI()

class TestPPI(unittest.TestCase):
    """
    A few unit tests for the PPI class.
    """

    def test_proteins_and_genes(self):
        """
        Tests that PPI.proteins and PPI.disease_genes are initialized correctly.
        """
        try:
            PPI_test.load_data(interactionNetworkFile=interactionNetworkFile_path,
                   diseaseGeneFile=diseaseGeneFile_path)
            proteins = PPI_test.proteins
            genes = PPI_test.disease_genes

            self.assertEqual(type(proteins), tuple)
            self.assertEqual(type(genes), list)
            self.assertEqual(proteins[:3], tuple(['MAPK14', 'MAPK1', 'TIMP1'])) # type: ignore

            TRUE_genes = ['MAPK14', 'ADRB2',
                          'CTNNB1', 'NFKB1',
                          'AKT1', 'TP53',
                          'MAPK3', 'MAPK1']

            self.assertEqual(genes, TRUE_genes)

        except AssertionError as e:
            print(f"Protein and genes test FAILED: {e}")
            raise

    def test_interaction_graph(self):
        """
        Tests that the PPI.ppi_graph is initialized correctly.
        """

        PPI_test.load_data(
            interactionNetworkFile=interactionNetworkFile_path,
            diseaseGeneFile=diseaseGeneFile_path
        )

        PPI_test.create_ppi_graph()

        # Check a few example edges that should be there.
        self.assertIn(('MAPK14', 'MAPK14'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertIn(('MAPK14', 'TGFB1'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertIn(('AKT1', 'SND1'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertIn(('MAPK3', 'PLCD1'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertIn(('KIF25', 'ARFGAP2'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertIn(('ARF3', 'VAMP3'), PPI_test.ppi_graph.edges) # type: ignore

        # Check a few edges that should NOT be present.
        self.assertNotIn(('MAPK14', 'EXOC1'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertNotIn(('MAPK14', 'RPS5'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertNotIn(('MAPK14', 'TUBB2A'), PPI_test.ppi_graph.edges) # type: ignore
        self.assertNotIn(('MAPK14', 'COPA'), PPI_test.ppi_graph.edges) # type: ignore

class TestGSEA(unittest.TestCase):
    """
    A few unit tests for the GSEA class.
    """

    def setUp(self):
        """
        Create a small artificial dataset for testing.
        """

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        # Expression data (columns deliberately out of order).
        self.expfile = os.path.join(self.temp_dir.name, 'expression.txt')

        with open(self.expfile, 'w') as f:
            f.write(
                'SYMBOL\tS3\tS1\tS4\tS2\n'
                'A\t1\t10\t1\t10\n'
                'B\t2\t8\t2\t8\n'
                'C\t8\t2\t8\t2\n'
                'D\t10\t1\t10\t1\n'
            )

        # Sample information.
        self.sampfile = os.path.join(self.temp_dir.name, 'samples.txt')

        with open(self.sampfile, 'w') as f:
            f.write(
                'S1\t1\n'
                'S2\t1\n'
                'S3\t0\n'
                'S4\t0\n'
            )

        # Gene sets (GMT format).
        self.genesets = os.path.join(self.temp_dir.name, 'genesets.txt')

        with open(self.genesets, 'w') as f:
            f.write(
                'TOP\tdescription\tA\tB\n'
                'BOTTOM\tdescription\tC\tD\n'
                'MIXED\tdescription\tA\tD\n'
            )

        self.gsea = gsea.GSEA()

        self.gsea.load_data(
            expfile=self.expfile,
            sampfile=self.sampfile,
            genesets=self.genesets
        )

    def test_initialization(self):
        """
        Tests that GSEA attributes are initialized correctly.
        """

        obj = gsea.GSEA()

        self.assertIsNone(obj.gene_sets)
        self.assertIsNone(obj.expression_data)
        self.assertIsNone(obj.ispatient_one_hot)
        self.assertIsNone(obj.gene_index_map)

        self.assertIsNone(obj.total_num_genes)
        self.assertIsNone(obj.n_samples)
        self.assertIsNone(obj.n_patients)
        self.assertIsNone(obj.num_gene_sets)

    def test_load_data(self):
        """
        Tests that the input files are loaded correctly.
        """

        self.assertEqual(self.gsea.total_num_genes, 4)
        self.assertEqual(self.gsea.n_samples, 4)
        self.assertEqual(self.gsea.n_patients, 2)
        self.assertEqual(self.gsea.num_gene_sets, 3)

        self.assertEqual(
            self.gsea.gene_sets['TOP'], # type: ignore
            ['A', 'B']
        )

        self.assertEqual(
            self.gsea.gene_sets['BOTTOM'], # type: ignore
            ['C', 'D']
        )

        self.assertEqual(
            self.gsea.gene_index_map,
            {'A': 0, 'B': 1, 'C': 2, 'D': 3}
        )

        np.testing.assert_array_equal(
            self.gsea.ispatient_one_hot,
            np.array([1, 1, 0, 0])
        )

        # Check that expression columns were reordered correctly.
        expected_expression = np.array([
            [10, 10, 1, 1],
            [8, 8, 2, 2],
            [2, 2, 8, 8],
            [1, 1, 10, 10]
        ])

        np.testing.assert_array_equal(
            self.gsea.expression_data,
            expected_expression
        )

    def test_gene_ranking(self):
        """
        Tests that genes are ranked according to their log fold changes.
        """

        ranking = self.gsea.get_gene_rank_order()

        # A and B have higher patient expression.
        # C and D have higher control expression.
        self.assertEqual(ranking, ['A', 'B', 'C', 'D'])

    def test_enrichment_score(self):
        """
        Tests the enrichment score against a simple example.

        The genes A and B occupy the first two positions in the ranking.
        Their enrichment score should therefore be 2.
        """

        ES = self.gsea.get_enrichment_score('TOP')

        self.assertEqual(ES, 2.0)

    def test_enrichment_score_bottom(self):
        """
        Tests the enrichment score for genes at the bottom of the ranking.
        """

        ES = self.gsea.get_enrichment_score('BOTTOM')

        self.assertEqual(ES, 0.0)

    def test_permute_one_hot(self):
        """
        Tests that permuting the sample labels preserves the
        number of patients and controls.
        """

        permuted = self.gsea._permute_one_hot()

        self.assertEqual(len(permuted), self.gsea.n_samples)
        self.assertEqual(sum(permuted), self.gsea.n_patients)

        self.assertTrue(np.all(np.isin(permuted, [0, 1])))

    def test_get_sig_sets(self):
        """
        Tests that get_sig_sets returns a list containing valid
        gene set names.
        """

        result = self.gsea.get_sig_sets(0.05)

        self.assertIsInstance(result, list)

        for gene_set in result:
            self.assertIn(gene_set, self.gsea.gene_sets) # type: ignore

if __name__ == "__main__":
    unittest.main()