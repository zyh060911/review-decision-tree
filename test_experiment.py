import unittest
from collections import Counter
from decision_tree import gini,fit_tree,tree_predict
from experiment import evaluate

class DecisionTreeTests(unittest.TestCase):
    def test_gini_known_values(self):
        self.assertEqual(gini(['pos','pos']),0)
        self.assertEqual(gini(['pos','neg']),0.5)

    def test_perfect_split_and_path(self):
        rows=[(Counter({'好':1}),'pos'),(Counter({'坏':1}),'neg')]
        tree=fit_tree(rows,['好','坏'],1)
        self.assertEqual(tree_predict(tree,Counter({'好':1})),('pos',[('好','yes')]))
        self.assertEqual(tree_predict(tree,Counter({'坏':1}))[0],'neg')

    def test_zero_depth_and_tie(self):
        tree=fit_tree([(Counter(),'pos'),(Counter(),'neg')],[],0)
        self.assertNotIn('word',tree)
        self.assertEqual(tree['label'],'neg')

    def test_metric_known_confusion(self):
        rows=[{'words':[],'label':x} for x in ['neg','neg','pos','pos']]
        score=evaluate({'label':'pos'},rows)
        self.assertEqual(score['confusion_matrix'],[[0,2],[0,2]])
        self.assertAlmostEqual(score['accuracy'],0.5)
        self.assertAlmostEqual(score['macro_f1'],1/3)

if __name__=='__main__': unittest.main()
