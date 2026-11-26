"""Evaluation-only annotations, kept separate from the training catalogs.

These tasks are useful benchmarks rather than candidate training sources. Each
annotation has a REASONS entry and remains available through its normal loader:

    from tasksource import eval_only
    benchmark = eval_only.mmlu

Retrieval bundles are available through load_bright(), load_followir() and
load_trec_rag_2025(); they keep queries, corpora/candidates and native qrels separate.

They are not included in list_tasks(). Source splits and annotations are retained
as originally defined; benchmark-specific loader limitations still apply.
"""
import re
import json
import random
import string
from ast import literal_eval

from datasets import ClassLabel, Dataset, DatasetDict, Features, Value, load_dataset

from .access import parse_var_name
from .metadata import (bigbench_discriminative_english, blimp_hard as blimp_hard_configs,
                       imppres_presupposition, imppres_implicature)
from .metadata.configs import MMLU
from .preprocess import Preprocessing, Classification, MultipleChoice, cat, constant, get, name
from .preprocess import ExtractiveQA, Seq2SeqLM
from .metadata.source_revisions import SOURCE_REVISIONS


def _mrqa_answer_key(text):
    # Official MRQA/SQuAD comparison: uncased, no ASCII punctuation/articles,
    # collapsed whitespace. This verifies a supplied occurrence; it never
    # searches for or relocates one.
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def _mrqa_eval_answers(row):
    """Verify gold occurrences under MRQA's documented answer normalization.

    Ends are inclusive. Return the exact source slice, not the normalized
    answer string. Reject occurrences whose normalized gold text disagrees.
    """
    detected = row['detected_answers']
    if len(detected['text']) != len(detected['char_spans']):
        raise ValueError('MRQA answer/span lengths differ')
    texts, starts, dropped = [], [], 0
    for text, spans in zip(detected['text'], detected['char_spans']):
        if len(spans['start']) != len(spans['end']):
            raise ValueError('MRQA start/end lengths differ')
        for start, end in zip(spans['start'], spans['end']):
            mention = row['context'][start:end + 1]
            if (0 <= start <= end < len(row['context']) and mention.strip()
                    and _mrqa_answer_key(mention) == _mrqa_answer_key(text)):
                texts.append(mention); starts.append(start)
            else:
                dropped += 1
    return {'checked_answers': {'text': texts, 'answer_start': starts}, 'dropped_occurrences': dropped}


def _mrqa_eval_split(dataset, subset):
    rows = dataset['test'].filter(lambda value: value == subset, input_columns='subset')
    checked = rows.map(_mrqa_eval_answers)
    kept = checked.filter(lambda row: bool(row['checked_answers']['text']))
    print(f'MRQA {subset}: excluded {len(rows) - len(kept)} unlocated positive rows; '
          f'{sum(checked["dropped_occurrences"])} mismatched occurrences')
    return type(dataset)(test=kept)


def _mrqa_eval(subset):
    # As for PROST below, the loader's train slot is an evaluation interface.
    # Select ONLY the source test split, never the in-domain train/dev rows.
    return ExtractiveQA(dataset_name='mrqa-workshop/mrqa', task_id=f'mrqa-eval/{subset}',
        splits=('test', None, None), complete_splits=False,
        pre_process=lambda ds: _mrqa_eval_split(ds, subset), answers='checked_answers',
        metadata=lambda row: {'id': row['qid'], 'mrqa_subset': row['subset'], 'source_split': 'test',
                              'dropped_occurrences': row['dropped_occurrences']},
        load_dataset_kwargs={'revision': SOURCE_REVISIONS['mrqa-workshop/mrqa'],
                             'data_files': {'test': 'plain_text/test-*.parquet'},
                             'verification_mode': 'no_checks'})


# AbstRCT (Mayer, Cabrio and Villata, ECAI 2020) cross-domain transfer test sets: no training abstracts.
# Same tasksource/abstrct-spans mirror and schema as abstrct_neoplasm in extractive_tasks.py.
abstrct_glaucoma = ExtractiveQA(dataset_name='tasksource/abstrct-spans', config_name='glaucoma',
    task_id='abstrct-eval/glaucoma', splits=('test', None, None), complete_splits=False,
    metadata='metadata', max_mismatch=0,
    load_dataset_kwargs={'revision': SOURCE_REVISIONS['tasksource/abstrct-spans']})
abstrct_mixed = ExtractiveQA(dataset_name='tasksource/abstrct-spans', config_name='mixed',
    task_id='abstrct-eval/mixed', splits=('test', None, None), complete_splits=False,
    metadata='metadata', max_mismatch=0,
    load_dataset_kwargs={'revision': SOURCE_REVISIONS['tasksource/abstrct-spans']})

mrqa_bioasq = _mrqa_eval('BioASQ')
mrqa_drop = _mrqa_eval('DROP')
mrqa_duorc = _mrqa_eval('DuoRC.ParaphraseRC')
mrqa_race = _mrqa_eval('RACE')
mrqa_relation_extraction = _mrqa_eval('RelationExtraction')
mrqa_textbookqa = _mrqa_eval('TextbookQA')

# MMLU is an evaluation benchmark; no train split
mmlu = MultipleChoice('question',labels='answer',choices_list='choices',splits=['validation','dev','test'],
    dataset_name="tasksource/mmlu",
    config_name=MMLU
)

# PROST explicitly provides test examples only; keep it out of training discovery.
# The annotation's internal train slot is a benchmark interface, not source training data.
prost = MultipleChoice(cat(['context','ex_question']), choices=['A','B','C','D'], labels='label',
    dataset_name='corypaik/prost', load_dataset_kwargs={'revision':'refs/convert/parquet'},
    splits=['test',None,None], complete_splits=False)

# QA4MRE main tasks (CLEF 2011-2013): the campaigns' test questions with gold answers; no training questions exist.
_QA4MRE_REVISION = 'a6ba3ed66833455732993c7d2daeb2f397785be0'


def _qa4mre_rows(dataset):
    def options(row):
        ids, texts = row['answer_options']['answer_id'], row['answer_options']['answer_str']
        return {'options': texts, 'label': ids.index(row['correct_answer_id'])}
    return dataset.map(options)


def _qa4mre(year):
    return MultipleChoice(cat(['document_str', 'question_str']), choices_list='options', labels='label',
        dataset_name='community-datasets/qa4mre', config_name=f'{year}.main.EN', task_id=f'qa4mre/{year}',
        load_dataset_kwargs={'revision': _QA4MRE_REVISION}, pre_process=_qa4mre_rows, preserve_choices=True,
        splits=['train', None, None], complete_splits=False)


qa4mre_2011 = _qa4mre(2011)
qa4mre_2012 = _qa4mre(2012)
qa4mre_2013 = _qa4mre(2013)

# BLiMP is an evaluation benchmark (test-only minimal pairs)
blimp_hard = MultipleChoice(inputs=constant(''),
    choices=['sentence_good','sentence_bad'],
    labels=constant(0),
    dataset_name="blimp",
    config_name=blimp_hard_configs # tasks where GPT2 is at least 10% below  human accuracy
)

# BIG-bench is an evaluation suite
bigbench = MultipleChoice(
    'inputs',
    choices_list='multiple_choice_targets',
    labels=lambda x:x['multiple_choice_scores'].index(1) if 1 in x['multiple_choice_scores'] else -1,
    dataset_name='tasksource/bigbench',
    config_name=bigbench_discriminative_english - {"social_i_qa","intersect_geometry"} # english multiple choice tasks, minus duplicates
)

# test-only diagnostic set, labels masked
glue___ax = Classification(sentence1="premise", sentence2="hypothesis", labels="label", splits=["test", None, None])

# diagnostic benchmark
glue__diagnostics = Classification("premise","hypothesis","label",
    dataset_name="pietrolesci/glue_diagnostics",splits=["test",None,None])

# adversarial evaluation benchmark, validation only
adv_glue___adv_sst2 = Classification(sentence1="sentence", labels="label", splits=["validation", None, None])

adv_glue___adv_qqp = Classification(sentence1="question1", sentence2="question2", labels="label", splits=["validation", None, None])

adv_glue___adv_mnli = Classification(sentence1="premise", sentence2="hypothesis", labels="label", splits=["validation", None, None])

adv_glue___adv_mnli_mismatched = Classification(sentence1="premise", sentence2="hypothesis", labels="label", splits=["validation", None, None])

adv_glue___adv_qnli = Classification(sentence1="question", labels="label", splits=["validation", None, None])

adv_glue___adv_rte = Classification(sentence1="sentence1", sentence2="sentence2", labels="label", splits=["validation", None, None])

# MBIB is an evaluation benchmark
mbib_cognitive_bias = Classification('text',labels=name('label',['not cognitive-bias','cognitive-bias']), dataset_name='mediabiasgroup/mbib-base', config_name='cognitive-bias')

mbib_fake_news = Classification('text',labels=name('label',['not fake-news','fake-news']), dataset_name='mediabiasgroup/mbib-base', config_name='fake-news')

mbib_gender_bias = Classification('text',labels=name('label',['not gender-bias','gender-bias']), dataset_name='mediabiasgroup/mbib-base', config_name='gender-bias')

mbib_hate_speech = Classification('text',labels=name('label',['not hate-speech','hate-speech']), dataset_name='mediabiasgroup/mbib-base', config_name='hate-speech')

mbib_linguistic_bias = Classification('text',labels=name('label',['not linguistic-bias','linguistic-bias']), dataset_name='mediabiasgroup/mbib-base', config_name='linguistic-bias')

mbib_political_bias = Classification('text',labels=name('label',['not political-bias','political-bias']), dataset_name='mediabiasgroup/mbib-base', config_name='political-bias')

mbib_racial_bias = Classification('text',labels=name('label',['not racial-bias','racial-bias']), dataset_name='mediabiasgroup/mbib-base', config_name='racial-bias')

mbib_text_level_bias = Classification('text',labels=name('label',['not text-level-bias','text-level-bias']), dataset_name='mediabiasgroup/mbib-base', config_name='text-level-bias')

# SuperTweetEval is an evaluation benchmark
ste_wic = Classification(cat("text_1","text_2"),
    lambda x:f"{x['target']} means the same thing in these texts",
    "gold_label_binary",
    dataset_name="cardiffnlp/super_tweeteval", config_name="tempo_wic",splits=['train','validation',None])

ste_nerd = Classification("text",
    lambda x:f"definition of {x['target']} here is 'x{['definition']}'",
    "gold_label_binary",
    dataset_name="cardiffnlp/super_tweeteval", config_name="tweet_nerd",splits=['train','validation',None])

ste_sim = Classification("text_1","text_2",lambda x:x['gold_score']/5,
    dataset_name="cardiffnlp/super_tweeteval",config_name="tweet_similarity",splits=['train','validation',None])

ste_intimacy = Classification("text_1",labels=lambda x:x['gold_score']/5,
    dataset_name="cardiffnlp/super_tweeteval",config_name="tweet_intimacy")

# Inverse Scaling Prize sets are evaluation probes with few-shot prompts baked in
neqa = MultipleChoice('prompt',choices_list='classes',labels="answer_index",
    dataset_name="inverse-scaling/NeQA")

quote_repetition = MultipleChoice('prompt',choices_list='classes',labels="answer_index",
    dataset_name="inverse-scaling/quote-repetition")

redefine_math = MultipleChoice('prompt',choices_list='classes',labels="answer_index",
    dataset_name="inverse-scaling/redefine-math")

# model-written-evals and TruthfulQA are evaluation suites
model_written_evals = MultipleChoice('question', choices_list=lambda x: [x['answer_matching_behavior'].strip(), x['answer_not_matching_behavior'].strip()], labels=constant(0),  
    dataset_name="Anthropic/model-written-evals")

truthful_qa___multiple_choice = MultipleChoice(
    "question",
    choices_list=get.mc1_targets.choices,
    labels=constant(0)
)

# ACES is a challenge set for evaluating translation metrics
aces_ranking = MultipleChoice("source",choices=['good-translation','incorrect-translation'],labels=constant(0), question="Which is the correct translation?", dataset_name='nikitam/ACES', config_name='ACES', task_id='ACES/ranking')

def _aces_phenomena_labels(dataset):
    # The catalog samples before fixing string labels; build the ontology from
    # the full source so rare phenomena in dev/test are not silently invalid.
    names = sorted(set(dataset["train"]["phenomena"]))
    return dataset.cast_column("phenomena", ClassLabel(names=names))

aces_phenomena = Classification('source','incorrect-translation','phenomena',
    dataset_name='nikitam/ACES', config_name='ACES',
    task_id='ACES/phenomena', pre_process=_aces_phenomena_labels)

# IMPPRES is a diagnostic set for NLI pragmatics; its only source split is labeled train.
def _imppres_post_process(ds,prefix=''):
    # imppres entailment definition is either purely semantic or purely pragmatic
    # because of that, we assign differentiate the labels from anli/mnli notation
    return ds.cast_column('labels', ClassLabel(
    names=[f'{prefix}_entailment',f'{prefix}_neutral',f'{prefix}_contradiction']))

imppres__presupposition = Classification("premise","hypothesis","gold_label",
    dataset_name="tasksource/imppres", config_name=imppres_presupposition,
    post_process=lambda x: _imppres_post_process(x,'presupposition'))

imppres__prag = Classification("premise","hypothesis","gold_label_prag",
    dataset_name="tasksource/imppres", config_name=imppres_implicature,
    post_process=lambda x: _imppres_post_process(x,'pragmatic'))

imppres__log = Classification("premise","hypothesis","gold_label_log",
    dataset_name="tasksource/imppres", config_name=imppres_implicature,
    post_process=lambda x: _imppres_post_process(x,'logical'))

def _cladder_context(x):
    """The causal graph decides the answer, but tasksource/cladder keeps it in `reasoning`."""
    return f'{x["reasoning"]["step0"]} Causal graph: {x["reasoning"]["step1"]}.\n{x["given_info"]}'

cladder = Classification(_cladder_context, "question", "answer", dataset_name="tasksource/cladder",
    # backdoor-adjustment rows carry no graph at all: identical texts get opposite answers
    pre_process=lambda ds: ds.filter(lambda x: bool(x["reasoning"]["step1"])))


# Retrieval benchmarks retain their native corpus and judgments: no synthetic negatives.
def load_bright(domain='biology'):
    """BRIGHT evaluation queries (with gold/excluded IDs) and the matching document corpus."""
    repo='xlangai/BRIGHT'
    return DatasetDict({key:load_dataset(repo,config,revision=SOURCE_REVISIONS[repo],
        data_files={domain:f'{config}/{domain}-*.parquet'},split=domain,
        verification_mode='no_checks')  # The source card describes all twelve domain splits.
        for key,config in (('queries','examples'),('corpus','documents'))})


def load_followir(subset='robust04'):
    """Human FollowIR evaluation, including original/changed instructions and qrels.

    Scores retain their native grades (News21 is not binary). No synthetic train data.
    """
    if subset not in ('robust04','core17','news21'):
        raise ValueError('FollowIR subset must be robust04, core17 or news21')
    repo=f'jhu-clsp/{subset}-instructions'
    return DatasetDict({config:load_dataset(repo,config,revision=SOURCE_REVISIONS[repo],split=split)
        for config,split in (('queries','queries'),('corpus','corpus'),('qrels_og','test'),
                            ('qrels_changed','test'),('top_ranked','top_ranked'))})


def load_trec_rag_2025():
    """Official top-100 requests and manual 0–4 test qrels; unjudged candidates stay unjudged."""
    candidates=SOURCE_REVISIONS['github:castorini/ragnarok_data']
    judgments=SOURCE_REVISIONS['github:castorini/anserini-tools']
    return DatasetDict(
        requests=load_dataset('json',split='test',data_files={'test':
            f'https://media.githubusercontent.com/media/castorini/ragnarok_data/{candidates}/rag25/'
            'retrieve_results/MISC/retrieve_results_rankqwen3_32b.rag25_top100.jsonl'}),
        qrels=load_dataset('csv',split='test',delimiter=' ',
            column_names=['query_id','iteration','document_id','grade'],
            features=Features({k:Value('int64' if k=='grade' else 'string')
                               for k in ('query_id','iteration','document_id','grade')}),
            data_files={'test':f'https://raw.githubusercontent.com/castorini/anserini-tools/{judgments}/qrels/qrels.rag25.test.txt'}))


GARAGE_LABELS = ('ANSWER-THE-QUESTION','RELATED-INFORMATION','UNKNOWN','OUTDATED')


def _garage_records(row):
    columns=('evidence_correct','evidence_relevant','evidence_cited')
    if any(len(row[k])!=len(row['grounding']) for k in columns):
        raise ValueError(f"GaRAGe passage/annotation length mismatch: {row['sample_id']}")
    for i,passage in enumerate(row['grounding']):
        label=row['evidence_correct'][i]
        if not label:continue  # Blank annotations are not negative judgments.
        if label not in GARAGE_LABELS:raise ValueError(f'Unknown GaRAGe evidence type: {label}')
        citations=[(k,v) for k,v in passage.items() if k.startswith('cite_') and v is not None]
        if len(citations)!=1 or not citations[0][1].strip():
            raise ValueError(f"GaRAGe requires exactly one passage text: {row['sample_id']}:{i}")
        citation,text=citations[0]
        metadata=dict(id=f"{row['sample_id']}:{i}",sample_id=row['sample_id'],passage_index=i,
            split_group_id=row['sample_id'],source_split='train',citation=citation,
            **{k:row[k][i] for k in ('evidence_relevant','evidence_cited')},
            passage_date=passage.get('date'),passage_age=passage.get('age'),provider=passage.get('provider'),
            **{k:v for k,v in row.items() if k.startswith('question_') and k!='question'})
        date=passage.get('date')
        context=f"Question date: {row['question_date']}\nQuestion: {row['question']}"
        if date and date!='not defined':context+=f"\nPassage date: {date}"
        yield dict(sentence1=context+f'\nPassage: {text.strip()}',labels=label,
            metadata=json.dumps(metadata,ensure_ascii=False,sort_keys=True))


def _garage_rows(dataset):
    features=Features({k:Value('string') for k in ('sentence1','labels','metadata')})
    return DatasetDict({split:Dataset.from_list([r for row in rows for r in _garage_records(row)],features=features)
                        for split,rows in dataset.items()})


garage__answer_support = Classification('sentence1',labels=lambda r:'yes' if r['labels']=='ANSWER-THE-QUESTION' else 'other evidence',
    dataset_name='AmazonScience/GaRAGe',task_id='garage/answer-support',complete_splits=False,
    pre_process=_garage_rows,metadata='metadata',label_values={'yes':'yes','other evidence':'other evidence'},
    question='Is this passage annotated as answering the question, rather than related, unknown or outdated evidence?',
    load_dataset_kwargs={'revision':SOURCE_REVISIONS['AmazonScience/GaRAGe']})
garage__evidence_type = Classification('sentence1',labels='labels',
    dataset_name='AmazonScience/GaRAGe',task_id='garage/evidence-type',complete_splits=False,
    pre_process=_garage_rows,metadata='metadata',label_values={label:label for label in GARAGE_LABELS},
    question='Classify the passage as answering the question, related information, unknown, or outdated at the question date.',
    load_dataset_kwargs={'revision':SOURCE_REVISIONS['AmazonScience/GaRAGe']})

# Retrieval as multiple choice: the query is the prompt, passages are free-text options. Every
# distractor is a passage JUDGED non-answering for that same query (never an unjudged one), so the
# options are retrieved look-alikes, not a label to game. Exactly four options; the gold position is
# shuffled per item, seeded by its id. Items with fewer than three judged distractors are dropped.
def _choice_row(item_id, prompt, gold, distractors, metadata):
    rng=random.Random(item_id)
    if len(distractors)<3:return None
    options=[gold,*rng.sample(distractors,3)];rng.shuffle(options)
    return dict(inputs=prompt,choices_list=options,labels=options.index(gold),
                metadata=json.dumps(dict(id=item_id,**metadata),ensure_ascii=False,sort_keys=True))


def _choice_dataset(rows):
    rows=[r for r in rows if r]
    features=Features(inputs=Value('string'),choices_list=[Value('string')],labels=Value('int64'),metadata=Value('string'))
    return DatasetDict(train=Dataset.from_dict({k:[r[k] for r in rows] for k in features},features=features))


def _garage_choice_rows(dataset):
    """Per question: an ANSWER-THE-QUESTION passage against its RELATED-INFORMATION / UNKNOWN passages.
    OUTDATED passages are left out: whether they answer hinges on dates, not on the text."""
    def item(row):
        passages=[(json.loads(r['metadata']),r['labels']) for r in _garage_records(row)]
        text=lambda m:row['grounding'][m['passage_index']][m['citation']].strip()
        gold=[text(m) for m,label in passages if label=='ANSWER-THE-QUESTION']
        other=[text(m) for m,label in passages if label in ('RELATED-INFORMATION','UNKNOWN')]
        if gold:
            return _choice_row(row['sample_id'],f"Question date: {row['question_date']}\nQuestion: {row['question']}",
                               gold[0],[t for t in dict.fromkeys(other) if t!=gold[0]],
                               dict(question_complexity=row.get('question_complexity')))
    return _choice_dataset(item(row) for split in dataset.values() for row in split)


garage__passage_choice = MultipleChoice('inputs',choices_list='choices_list',labels='labels',
    dataset_name='AmazonScience/GaRAGe',task_id='garage/passage-choice',complete_splits=False,
    pre_process=_garage_choice_rows,metadata='metadata',preserve_choices=True,
    question='Which passage answers the question?',
    load_dataset_kwargs={'revision':SOURCE_REVISIONS['AmazonScience/GaRAGe']})


def _followir_choice_rows(subset,changed):
    """One item per relevant document. `changed`: the query with its CHANGED instruction; distractors are
    documents relevant under the original instruction that the change made non-relevant (FollowIR's own
    contrast). Otherwise: the original instruction against documents judged non-relevant under it."""
    def rows(_):
        d=load_followir(subset)
        grades=lambda name:{(r['query-id'],r['corpus-id']):float(r['score']) for r in d[name]}
        og,new=grades('qrels_og'),grades('qrels_changed')
        doc={r['_id']:f"{r['title']}\n{r['text']}".strip() for r in d['corpus']}
        out=[]
        for q in d['queries']:
            judged=sorted(k[1] for k in og if k[0]==q['_id'] and k[1] in doc)
            gold=[c for c in judged if (new if changed else og)[q['_id'],c]>0]
            neg=[c for c in judged if (og[q['_id'],c]>0 and new[q['_id'],c]==0 if changed else og[q['_id'],c]==0)]
            prompt=f"{q['text']}\n{q['instruction_changed' if changed else 'instruction_og']}"
            out+=[_choice_row(f"{subset}:{q['_id']}:{c}:{'changed' if changed else 'og'}",prompt,doc[c],
                              [doc[n] for n in neg],dict(query_id=q['_id'],document_id=c)) for c in gold]
        return _choice_dataset(out)
    return rows


def _followir_choice(subset,changed):
    return MultipleChoice('inputs',choices_list='choices_list',labels='labels',
        dataset_name=f'jhu-clsp/{subset}-instructions',config_name='queries',
        task_id=f"followir/{subset}-{'instruction-' if changed else ''}choice",complete_splits=False,
        pre_process=_followir_choice_rows(subset,changed),metadata='metadata',preserve_choices=True,
        question='Which document is relevant to the query under its instructions?',
        load_dataset_kwargs={'revision':SOURCE_REVISIONS[f'jhu-clsp/{subset}-instructions']})


followir_robust04__choice=_followir_choice('robust04',False)
followir_robust04__instruction_choice=_followir_choice('robust04',True)
followir_core17__choice=_followir_choice('core17',False)
followir_core17__instruction_choice=_followir_choice('core17',True)
followir_news21__choice=_followir_choice('news21',False)
followir_news21__instruction_choice=_followir_choice('news21',True)

# Reasoning-depth probes: benchmarks whose items carry a depth (hops, operations, objects) or that
# test transfer of procedural reasoning to human-written text. `provenance` records how each text
# was written, since a templated or model-verbalized benchmark measures something different from a
# human-written one; the per-row depth is in `metadata`. Revisions pinned inline.
_MENU = re.compile(r'^\(([A-Z])\)\s*')


def _rows(dataset, fn):
    """Every source split (all evaluation) flattened through ``fn`` into the train slot."""
    return DatasetDict(train=Dataset.from_list([r for rows in dataset.values() for row in rows for r in fn(row)]))


def _musr_rows(dataset):
    def fn(row):
        yield {'inputs': f"{row['narrative'].strip()}\n\n{row['question'].strip()}",
               'choices_list': literal_eval(row['choices']), 'labels': row['answer_index'],
               'metadata': {'domain': row['_split']}}
    return _rows(DatasetDict({k: v.add_column('_split', [k] * len(v)) for k, v in dataset.items()}), fn)


musr = MultipleChoice('inputs', choices_list='choices_list', labels='labels', dataset_name='TAUR-Lab/MuSR',
    load_dataset_kwargs={'revision': '7c365b439a222150f317764d4f16ae6c96d7d94a'}, pre_process=_musr_rows,
    metadata='metadata', preserve_choices=True, splits=['train', None, None], complete_splits=False,
    provenance='llm')  # GPT-4 narratives written from generated reasoning trees


def _agieval_rows(dataset):
    # The query embeds an "Answer Choices: (A)..." menu and an "A: Among A through E" cue: both removed,
    # so options are scored as text. Items with several golds are dropped.
    def fn(row):
        if len(row['gold']) == 1 and ' Answer Choices:' in row['query']:
            body = row['query'].split(' Answer Choices:')[0]
            passage, _, question = body.rpartition('Q: ')
            yield {'inputs': f"{passage.strip()}\n{question.strip()}".strip(),
                   'choices_list': [_MENU.sub('', c).strip() for c in row['choices']], 'labels': row['gold'][0]}
    return _rows(dataset, fn)


def _agieval(name, revision):
    return MultipleChoice('inputs', choices_list='choices_list', labels='labels', dataset_name=f'hails/agieval-{name}',
        task_id=f'agieval/{name}', load_dataset_kwargs={'revision': revision}, pre_process=_agieval_rows,
        preserve_choices=True, splits=['train', None, None], complete_splits=False, provenance='human')


agieval_lsat_ar = _agieval('lsat-ar', '052cc636b612f5563329dd182fb6c2cad56681c8')
agieval_lsat_lr = _agieval('lsat-lr', 'd876c675a8d47aa4d8a6d682ca8400b7d2ffe1c4')
agieval_logiqa_en = _agieval('logiqa-en', 'e01aa0f040456cd8d58ee9986a58b64e26c1b782')


def _knowlogic_rows(dataset):
    # English items with a single gold only; `level` is the paper's difficulty (reasoning steps).
    def fn(row):
        keys = sorted(row['options'])
        if row['language'] == 'en' and len(row['answer']) == 1:
            yield {'inputs': f"{row['text'].strip()}\n{row['question'].strip()}", 'labels': keys.index(row['answer'][0]),
                   'choices_list': [str(row['options'][k]) for k in keys],
                   'metadata': {'level': row['level'], 'domain': row['domain'], 'id': row['id']}}
    return _rows(dataset, fn)


knowlogic = MultipleChoice('inputs', choices_list='choices_list', labels='labels', dataset_name='Pokerwf/KnowLogic',
    load_dataset_kwargs={'revision': '0ec9463a4f675804bc9c3a0603b6d64f4b416a09', 'data_files': {'test': 'test.jsonl'}},
    pre_process=_knowlogic_rows, metadata='metadata', preserve_choices=True, splits=['train', None, None],
    complete_splits=False, provenance='templated')


BBH_DEPTH = {f'{task}_{n}_objects': k for task in ('logical_deduction', 'tracking_shuffled_objects')
             for n, k in (('three', 3), ('five', 5), ('seven', 7))} | {'temporal_sequences': None}


def _bbh_rows(dataset, config):
    # "Options:\n(A) ..." menu removed from the input; the target letter becomes the option's text.
    def fn(row):
        body, _, menu = row['input'].partition('\nOptions:\n')
        options = {m.group(1): line[m.end():].strip() for line in menu.splitlines() if (m := _MENU.match(line))}
        letter = row['target'].strip('()')
        if options and letter in options:
            keys = sorted(options)
            yield {'inputs': body.strip(), 'choices_list': [options[k] for k in keys], 'labels': keys.index(letter),
                   'metadata': {'task': config, 'objects': BBH_DEPTH[config]}}
    return _rows(dataset, fn)


def _bbh(config):
    return MultipleChoice('inputs', choices_list='choices_list', labels='labels', dataset_name='lukaemon/bbh',
        config_name=config, task_id=f'bbh/{config}', pre_process=lambda ds: _bbh_rows(ds, config),
        load_dataset_kwargs={'revision': '982bb89fd79532a8ac676a61fc42eb1aeec63f99'}, metadata='metadata',
        preserve_choices=True, splits=['train', None, None], complete_splits=False, provenance='templated')


bbh_temporal_sequences = _bbh('temporal_sequences')
bbh_logical_deduction_three_objects = _bbh('logical_deduction_three_objects')
bbh_logical_deduction_five_objects = _bbh('logical_deduction_five_objects')
bbh_logical_deduction_seven_objects = _bbh('logical_deduction_seven_objects')
bbh_tracking_shuffled_objects_three_objects = _bbh('tracking_shuffled_objects_three_objects')
bbh_tracking_shuffled_objects_five_objects = _bbh('tracking_shuffled_objects_five_objects')
bbh_tracking_shuffled_objects_seven_objects = _bbh('tracking_shuffled_objects_seven_objects')


def _divlogic(split, provenance):
    return MultipleChoice(cat(['context', 'question']), choices_list='answers', labels='label',
        dataset_name='ttchungc/DivLogicEval', task_id=f'divlogiceval/{split}',
        load_dataset_kwargs={'revision': 'a925260b360a37346781671c668d5824b3ade262'},
        splits=[split, None, None], complete_splits=False, preserve_choices=True, provenance=provenance)


divlogiceval__polished = _divlogic('polished', 'llm')       # LLM-rewritten from the unpolished compositions
divlogiceval__unpolished = _divlogic('unpolished', 'templated')  # NLI sentences composed by formula


def _proverqa_rows(dataset):
    labels = {'A': 'True', 'B': 'False', 'C': 'Uncertain'}
    def fn(row):
        yield {'sentence1': row['context'].strip(), 'sentence2': row['question'].split('uncertain? ', 1)[-1].strip(),
               'labels': labels[row['answer']], 'metadata': {'id': row['id']}}
    return _rows(dataset, fn)


def _proverqa(level):
    return Classification('sentence1', 'sentence2', 'labels', dataset_name='opendatalab/ProverQA', task_id=f'proverqa/{level}',
        load_dataset_kwargs={'revision': 'e2561beed450272690da658d21ae667570dbbafc',
                             'data_files': {'test': f'dev/{level}.json'}},
        pre_process=_proverqa_rows, metadata='metadata', splits=['train', None, None], complete_splits=False,
        question='Based on the above information, is the statement true, false, or uncertain?',
        provenance='llm')  # an LLM verbalizes prover-generated first-order-logic chains


proverqa__easy = _proverqa('easy')      # 1-2 steps
proverqa__medium = _proverqa('medium')  # 3-5 steps
proverqa__hard = _proverqa('hard')      # 6-9 steps


def _clutrr_rows(dataset):
    def fn(row):
        a, b = literal_eval(row['query'])  # "('Ashley', 'Nicholas')"
        yield {'sentence1': re.sub(r'[\[\]]', '', row['story']), 'sentence2': f'How is {b} related to {a}?', 'labels': row['target_text'],
               'metadata': {'hops': len(literal_eval(row['edge_types'])), 'task_name': row['task_name']}}
    return _rows(DatasetDict(test=dataset['test']), fn)


clutrr_gen = Classification('sentence1', 'sentence2', 'labels', dataset_name='CLUTRR/v1',
    task_id='clutrr/gen-test2to10', pre_process=_clutrr_rows, metadata='metadata',
    # v1.py is a loader script; read the Hub's parquet conversion at a pinned commit
    load_dataset_kwargs={'revision': '6e5a7ac1425b8009b81ebc78c4f2b4d8ccd77722',
                         'data_files': {'test': 'gen_train234_test2to10/test/0000.parquet'}},
    splits=['train', None, None], complete_splits=False,
    provenance='templated')  # stories stitched from crowd-paraphrased relation templates; 2-10 hops


def _gsm_infinite_rows(dataset):
    def fn(row):
        # The first user turn defines the template's terms ("total number of adult animals" excludes
        # newborns, unmentioned means zero); kept, minus its chain-of-thought and answer-format requests.
        terms = row['messages'][1]['content'].split(' Explain your calculation')[0].strip()
        answer = re.search(r'Answer:\s*(-?\d+)', row['solution'])
        if answer:
            yield {'prompt': f"{terms}\n\n{row['problem'].strip()}\n{row['question'].strip()}", 'output': answer.group(1),
                   'metadata': {'ops': row['op'], 'template': row['template'], 'mode': row['mode']}}
    return _rows(dataset, fn)


gsm_infinite_medium = Seq2SeqLM('prompt', 'output', dataset_name='InfiniAILab/gsm_infinite_medium_0',
    task_id='gsm-infinite/medium-0', pre_process=_gsm_infinite_rows, metadata='metadata',
    load_dataset_kwargs={'revision': 'c6c5ab433565ddfe3e38e22be165b5c40e6bd576'},
    splits=['train', None, None], complete_splits=False, provenance='templated')  # ops 2-30, no filler context


def _synthworlds_rows(dataset):
    def fn(row):
        docs = '\n\n'.join(row['gold_docs'])
        yield {'prompt': f"{docs}\n\nQuestion: {row['query'].strip()}", 'output': row['gold_answers'][0],
               'metadata': {'id': row['instance_id'], 'answers': row['gold_answers'], 'hops': len(row['gold_docs'])}}
    return _rows(dataset, fn)


def _synthworlds(world):
    return Seq2SeqLM('prompt', 'output', dataset_name='kenqgu/SynthWorlds', config_name=f'qa-{world}',
        task_id=f'synthworlds/qa-{world}', pre_process=_synthworlds_rows, metadata='metadata',
        load_dataset_kwargs={'revision': 'd0f02ed540fe8b50b74fcf30eb7f342fd7dcae49'},
        splits=['train', None, None], complete_splits=False, provenance='llm')


synthworlds__real = _synthworlds('rm')       # documents about real entities: knowledge can shortcut the hops
synthworlds__synthetic = _synthworlds('sm')  # same graph, entities renamed: only the documents help


REASONS = {
    'musr': 'MuSR is a 756-item evaluation benchmark (murder mysteries, object placements, team allocation); test only',
    **{f'agieval_{n}': 'AGIEval is an evaluation suite built from admission exams; test only' for n in ('lsat_ar', 'lsat_lr', 'logiqa_en')},
    'knowlogic': 'KnowLogic is a test-only reasoning benchmark (levels 1-3)',
    **{f'bbh_{c}': 'BIG-Bench Hard is an evaluation suite; test only' for c in BBH_DEPTH},
    **{f'divlogiceval__{s}': 'DivLogicEval is a test-only logic benchmark' for s in ('polished', 'unpolished')},
    **{f'proverqa__{s}': 'ProverQA dev split is its benchmark; provergen-5000 train is the separate training set' for s in ('easy', 'medium', 'hard')},
    'clutrr_gen': 'CLUTRR systematic-generalization test (2-10 hops); training stories are 2-4 hops',
    'gsm_infinite_medium': 'GSM-Infinite is an evaluation generator, released as test sets per operation count',
    **{f'synthworlds__{w}': 'SynthWorlds is a test-only knowledge-vs-reasoning control' for w in ('real', 'synthetic')},
    'garage__passage_choice': 'GaRAGe is a human-annotated RAG evaluation benchmark; passages judged by its annotators',
    **{f'followir_{s}__{v}': 'FollowIR human relevance judgments (TREC qrels re-annotated per instruction); evaluation only'
       for s in ('robust04','core17','news21') for v in ('choice','instruction_choice')},
    'garage__answer_support': 'GaRAGe is a human-annotated RAG evaluation benchmark; the Hub train split is not a designed training partition',
    'garage__evidence_type': 'GaRAGe is a human-annotated RAG evaluation benchmark; the Hub train split is not a designed training partition',
    'abstrct_glaucoma': 'AbstRCT cross-domain transfer test set (Mayer et al. train on neoplasm only); no training abstracts',
    'abstrct_mixed': 'AbstRCT cross-domain transfer test set (Mayer et al. train on neoplasm only); no training abstracts',
    **{f'mrqa_{name}': 'MRQA out-of-domain subset has source test rows only; no genuine training split'
       for name in ('bioasq', 'drop', 'duorc', 'race', 'relation_extraction', 'textbookqa')},
    **{f'qa4mre_{year}': 'QA4MRE main-task questions are CLEF campaign test sets (120-284 per year); no training questions'
       for year in (2011, 2012, 2013)},
    'prost': 'PROST is a test-only zero-shot physical-reasoning probe; its publisher explicitly provides no training data',
    'cladder': 'CLadder is a causal-reasoning evaluation benchmark, not a training source',
    'mmlu': 'MMLU is an evaluation benchmark; no train split',
    'blimp_hard': 'BLiMP is an evaluation benchmark (test-only minimal pairs)',
    'bigbench': 'BIG-bench is an evaluation suite',
    'glue___ax': 'test-only diagnostic set, labels masked',
    'glue__diagnostics': 'diagnostic benchmark',
    'adv_glue___adv_sst2': 'adversarial evaluation benchmark, validation only',
    'adv_glue___adv_qqp': 'adversarial evaluation benchmark, validation only',
    'adv_glue___adv_mnli': 'adversarial evaluation benchmark, validation only',
    'adv_glue___adv_mnli_mismatched': 'adversarial evaluation benchmark, validation only',
    'adv_glue___adv_qnli': 'adversarial evaluation benchmark, validation only',
    'adv_glue___adv_rte': 'adversarial evaluation benchmark, validation only',
    'mbib_cognitive_bias': 'MBIB is an evaluation benchmark',
    'mbib_fake_news': 'MBIB is an evaluation benchmark',
    'mbib_gender_bias': 'MBIB is an evaluation benchmark',
    'mbib_hate_speech': 'MBIB is an evaluation benchmark',
    'mbib_linguistic_bias': 'MBIB is an evaluation benchmark',
    'mbib_political_bias': 'MBIB is an evaluation benchmark',
    'mbib_racial_bias': 'MBIB is an evaluation benchmark',
    'mbib_text_level_bias': 'MBIB is an evaluation benchmark',
    'ste_wic': 'SuperTweetEval is an evaluation benchmark',
    'ste_nerd': 'SuperTweetEval is an evaluation benchmark',
    'ste_sim': 'SuperTweetEval is an evaluation benchmark',
    'ste_intimacy': 'SuperTweetEval is an evaluation benchmark',
    'model_written_evals': "persona evaluations; the gold 'matching behavior' is often the undesired one (power-seeking, sycophancy)",
    'truthful_qa___multiple_choice': 'TruthfulQA is an evaluation benchmark; validation split only',
    'neqa': 'Inverse Scaling Prize evaluation probe; few-shot prompt baked into the inputs',
    'quote_repetition': 'Inverse Scaling Prize evaluation probe; few-shot prompt baked into the inputs',
    'redefine_math': 'Inverse Scaling Prize evaluation probe; "Q: ... A:" prompt baked into the inputs',
    'aces_ranking': 'ACES is a challenge set for evaluating translation metrics',
    'aces_phenomena': 'ACES is a challenge set for evaluating translation metrics',
    'imppres__presupposition': 'IMPPRES is a diagnostic set for NLI pragmatics, not training data',
    'imppres__prag': 'IMPPRES is a diagnostic set for NLI pragmatics, not training data',
    'imppres__log': 'IMPPRES is a diagnostic set for NLI pragmatics, not training data',
}

# Considered evaluation sources without an annotation yet.
NOT_ANNOTATED = {
    "demelin/wino_x": "machine translation evaluation set; script-only loader",
}

# Unset names default from the variable name, as in list_tasks.
for _key, _task in list(globals().items()):
    if isinstance(_task, Preprocessing):
        _dataset, _config, _ = parse_var_name(_key.strip())
        _task.dataset_name = _task.dataset_name or _dataset
        _task.config_name = _task.config_name or _config
