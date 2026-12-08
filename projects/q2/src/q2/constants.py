"""原项目规定的文件映射和公开运行参数；不从文件名猜测附件身份。"""
B_FILES = {
    'B1':'pythia_training_log_existing.csv', 'B2':'cerebras_training_log.csv',
    'B4':'scaling_baseline.csv', 'B5':'published_scaling_data.csv',
    'B6':'supplementary_NQ_experiment.csv', 'B7':'supplementary_NQ_experiment_expanded.csv',
    'B8':'supplementary_NQ_experiment_large.csv', 'B9':'supplementary_large_models.csv',
    'B10':'supplementary_large_baseline.csv', 'B11':'open_model_family_metadata.csv',
    'B12':'pythia_checkpoint_index.csv',
}
Q1_FILES = [
    'models/q2_named_interface.json',
    'models/fixed_hyperparameter_model_bootstrap300.npz',
    'tables/quality_domains.csv','tables/mapping_assumptions.csv',
    'tables/quality_reference_refit_resample20.csv',
    'intermediate/paired_train_1m.parquet','final_report.md','audit/q2_interface_inventory.md',
]
Q1_CORE = [Q1_FILES[i] for i in [0,2,3,5]]
