import unittest

from datasets import Dataset, DatasetDict

from tasksource import eval_only
from tasksource.preprocess import Classification, Preprocessing

DEPTH_PROBES = ['musr', 'agieval_lsat_ar', 'agieval_lsat_lr', 'agieval_logiqa_en', 'knowlogic',
                *(f'bbh_{c}' for c in eval_only.BBH_DEPTH), 'divlogiceval__polished', 'divlogiceval__unpolished',
                'proverqa__easy', 'proverqa__medium', 'proverqa__hard', 'clutrr_gen', 'gsm_infinite_medium',
                'synthworlds__real', 'synthworlds__synthetic']


class ProvenanceTest(unittest.TestCase):
    def test_provenance_is_metadata_not_a_column(self):
        # String fields are column renames; provenance must not try to rename a column called 'llm'.
        rows = Dataset.from_dict({'premise': ['a', 'b'], 'hypothesis': ['c', 'd'], 'label': [0, 1]})
        task = Classification('premise', 'hypothesis', 'label', provenance='llm')
        out = task(DatasetDict(train=rows, validation=rows, test=rows))
        self.assertEqual(sorted(out['train'].column_names), ['labels', 'sentence1', 'sentence2'])
        self.assertEqual(task.provenance, 'llm')

    def test_depth_probes_record_how_their_text_was_written(self):
        for name in DEPTH_PROBES:
            task = getattr(eval_only, name)
            self.assertIsInstance(task, Preprocessing, name)
            self.assertIn(task.provenance, {'human', 'templated', 'llm'}, name)
            self.assertFalse(task.complete_splits, name)
        provenance = {getattr(eval_only, n).provenance for n in DEPTH_PROBES}
        self.assertEqual(provenance, {'human', 'templated', 'llm'})

    def test_menu_removed_from_agieval_and_bbh(self):
        agieval = eval_only._agieval_rows({'test': [{
            'query': 'Passage.Q: Which? Answer Choices: (A)one (B)two\nA: Among A through B, the answer is',
            'choices': ['(A)one', '(B)two'], 'gold': [1]}]})['train'][0]
        self.assertEqual((agieval['inputs'], agieval['choices_list'], agieval['labels']),
                         ('Passage.\nWhich?', ['one', 'two'], 1))
        bbh = eval_only._bbh_rows({'test': [{'input': 'Story.\nOptions:\n(A) Ann is first\n(B) Bob is first',
                                             'target': '(B)'}]}, 'logical_deduction_three_objects')['train'][0]
        self.assertEqual((bbh['inputs'], bbh['choices_list'], bbh['labels']),
                         ('Story.', ['Ann is first', 'Bob is first'], 1))


if __name__ == '__main__':
    unittest.main()
