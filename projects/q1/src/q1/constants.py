"""字段顺序、领域名录和原实现的固定实验设定。顺序属于数据接口，不可随意交换。"""
QUALITY = [
    'fineweb_edu',
    'fluency_en',
    'modernbert_cleanliness',
    'modernbert_readability',
    'modernbert_reasoning',
    'modernbert_professionalism',
    'dsir_books',
    'dsir_wiki',
    'dsir_math',
    'qurater',
    'ad_en',
    'rps_doc_word_count',
    'rps_doc_num_sentences',
    'rps_doc_unigram_entropy',
    'rps_doc_frac_unique_words',
    'rps_doc_frac_no_alph_words',
    'rps_doc_frac_chars_top_2gram',
    'rps_doc_frac_chars_top_3gram',
    'rps_lines_uppercase_letter_fraction',
    'rps_lines_ending_with_terminal_punctution_mark',
    'rps_lines_numerical_chars_fraction',
    'rps_doc_mean_word_length',
]
LISTS = [
    'fineweb_edu',
    'fluency_en',
    'modernbert_cleanliness',
    'modernbert_readability',
    'modernbert_reasoning',
    'modernbert_professionalism',
    'qurater',
    'ad_en',
]
SCALARS = [x for x in QUALITY if x not in LISTS]
GROUPS = {
    'K': ['fineweb_edu', 'modernbert_reasoning', 'modernbert_professionalism', 'qurater'],
    'R': ['fluency_en', 'modernbert_readability'],
    'C': ['modernbert_cleanliness', 'ad_en', 'rps_doc_frac_chars_top_2gram', 'rps_doc_frac_chars_top_3gram'],
    'S': [
        'rps_doc_word_count',
        'rps_doc_num_sentences',
        'rps_doc_unigram_entropy',
        'rps_doc_frac_unique_words',
        'rps_doc_frac_no_alph_words',
        'rps_lines_uppercase_letter_fraction',
        'rps_lines_numerical_chars_fraction',
        'rps_lines_ending_with_terminal_punctution_mark',
        'rps_doc_mean_word_length',
    ],
    'A': ['dsir_books', 'dsir_wiki', 'dsir_math'],
}
GROUP_NAMES = {
    'K': 'knowledge_education',
    'R': 'readability',
    'C': 'cleanliness',
    'S': 'structure',
    'A': 'target_adaptation',
}
DOMAINS = ['arxiv', 'book', 'c4', 'commoncrawl', 'github', 'stackexchange', 'wikipedia']
MIX_NAMES = [
    'arxiv',
    'freelaw',
    'nih_exporter',
    'pubmed_central',
    'wikipedia_en',
    'dm_mathematics',
    'github',
    'philpapers',
    'stackexchange',
    'enron_emails',
    'gutenberg_pg_19',
    'pile_cc',
    'ubuntu_irc',
    'europarl',
    'hackernews',
    'pubmed_abstracts',
    'uspto_backgrounds',
]
PAIR_FILES = [
    ('train_mixture_1m.csv', 'train_pile_loss_1m.csv', 'train', '1m', True),
    ('test_mixture_1m.csv', 'test_pile_loss_1m.csv', 'test', '1m', True),
    ('test_mixture_60m.csv', 'test_pile_loss_60m.csv', 'test', '60m', True),
    ('test_mixture_1B.csv', 'test_pile_loss_1B.csv', 'test', '1B', True),
    ('est_mixture_10b.csv', 'est_pile_loss_10b.csv', 'est', '10b', False),
    ('est_mixture_70b.csv', 'est_pile_loss_70b.csv', 'est', '70b', False),
]
DEFAULT_SEED = 20260923
