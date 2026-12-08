"""C7 原始表及 Q1/Q2 冻结输入审计，保留原数据契约与来源限制。"""
import json
import numpy as np
import pandas as pd
from .common import C7,INPUTS,OUT,Q1,Q2,ROOT,environment,save_json,sha256,snapshot_inputs,display_path,resolve_historical_path,ALLOW_INPUT_VERSION_CHANGE
from .preflight import OPTIONAL_Q1_IMPORTS
from .source_documents import extract_documents

def run():
    snapshot_inputs("before")
    environment()
    extraction=extract_documents()
    c=pd.read_csv(C7)
    expected_cols=["model_name","n_layers","n_heads","d_model","vocab_size","max_position_embeddings","training_data_TB"]
    issues=[]
    def check(cond,name,evidence,impact):
        if not cond:issues.append(dict(issue=name,evidence=evidence,impact=impact))
    check(c.shape==(45,7),"C7_shape",str(c.shape),"context scenarios paused")
    check(c.columns.tolist()==expected_cols,"C7_columns",str(c.columns.tolist()),"context scenarios paused")
    check(not c.isna().any().any() and c.model_name.is_unique,"C7_missing_or_duplicate",str(c.isna().sum().to_dict()),"context scenarios paused")
    counts={int(k):int(v) for k,v in c.max_position_embeddings.value_counts().sort_index().items()}
    check(counts=={2048:18,4096:8,8192:7,32768:11,131072:1},"C7_context_values",str(counts),"context design paused")
    check((c.max_position_embeddings>0).all() and (c.max_position_embeddings%1==0).all(),"C7_context_positive_int","invalid context","context design paused")
    pythia=c[c.model_name.str.contains("EleutherAI/pythia",regex=False)]
    check(len(pythia)==8 and pythia.max_position_embeddings.eq(2048).all(),"C7_Pythia_reference",str(pythia.max_position_embeddings.tolist()),"primary context paused")
    pd.DataFrame([dict(field=x,dtype=str(c[x].dtype),missing=int(c[x].isna().sum()),distinct=int(c[x].nunique())) for x in c.columns]).to_csv(OUT/"audit"/"C7_schema_audit.csv",index=False)
    row_audit=c.copy()
    row_audit.insert(0,"source_row_1based",np.arange(1,len(c)+1))
    row_audit["all_seven_fields_present"]=~c.isna().any(axis=1)
    row_audit["model_name_unique"]=~c.model_name.duplicated(keep=False)
    row_audit["context_is_actual_C7_level"]=c.max_position_embeddings.isin([2048,4096,8192,32768,131072])
    row_audit["main_2048_context_feasible"]=c.max_position_embeddings>=2048
    row_audit["attention_over_training_at_reported_context"]=.0002*c.max_position_embeddings/6
    row_audit["reported_context_above_theoretical_30000"]=c.max_position_embeddings>30000
    row_audit.to_csv(OUT/"audit"/"C7_row_audit.csv",index=False)
    pd.DataFrame([dict(Lctx=k,n_C7_models=v,attn_over_train=.0002*k/6,attn_share_of_train_plus_attn=(.0002*k)/(6+.0002*k),
                       above_critical=k>30000,source="C7_reported_configuration") for k,v in counts.items()]).to_csv(OUT/"tables"/"C7_context_scenarios.csv",index=False)
    pd.DataFrame([dict(eta=e,critical_Lctx=(6/e if e else np.nan),status="finite" if e else "infinite_no_attention",observed_in_C7=False) for e in [0,.0001,.0002,.0004]]).to_csv(OUT/"tables"/"attention_critical.csv",index=False)
    q2=json.loads((Q2/"models/q3_named_interface.json").read_text(encoding="utf8"))
    q1=json.loads((Q1/"models/q2_named_interface.json").read_text(encoding="utf8"))
    q2q1=json.loads((Q2/"audit/q1_import_manifest.json").read_text(encoding="utf8"))
    expected_q1="71cf814032cab3621367d6b7d1440d8d367e53f19c8f9b27b95c7deaaf81b0bc"
    expected_pair="929bd250fbdbd2b1c1f1cdb41df418c642185a3d0766ba44b0e5157a7c7870aa"
    check(ALLOW_INPUT_VERSION_CHANGE or sha256(Q1/"models/q2_named_interface.json")==expected_q1,"Q1_interface_hash",sha256(Q1/"models/q2_named_interface.json"),"bridge paused")
    check(sha256(Q1/"intermediate/paired_train_1m.parquet")==expected_pair,"Q1_recipe_hash",sha256(Q1/"intermediate/paired_train_1m.parquet"),"hull solver paused")
    optional_imports={(Q1/name).resolve() for name in OPTIONAL_Q1_IMPORTS}
    nonnumerical_imports=[]
    for item in q2q1:
        p=resolve_historical_path(item["path"])
        if p in optional_imports:
            nonnumerical_imports.append(dict(path=display_path(p),exists=p.is_file(),
                                             matches_import_hash=p.is_file() and sha256(p)==item["sha256"]))
            continue
        versioned_q1_interface=ALLOW_INPUT_VERSION_CHANGE and p==(Q1/"models/q2_named_interface.json").resolve()
        check(p.is_file() and (versioned_q1_interface or sha256(p)==item["sha256"]),
              "Q2_Q1_import_identity",item["path"],"Q1 bridge paused")
    check(q2["version"]=="Q2-v1.0" and q2["N_scale"]==1e9 and q2["D_scale"]==1e11,"Q2_scales",str([q2.get("version"),q2.get("N_scale"),q2.get("D_scale")]),"optimization paused")
    expected_support={"B1_N_params_B_range":[.070542,11.965825],"B1_D_tokens_B_range":[.134,299.893],
                      "B6_N_params_B_range":[.07,11.97],"B6_D_tokens_B_range":[10.,600.],"B6_Q_B_range":[.1,1.]}
    for field,expected in expected_support.items():
        actual=q2.get("support",{}).get(field)
        check(actual is not None and len(actual)==2 and np.allclose(actual,expected),
              "Q2_support_"+field,str(actual),"support controls paused")
    for flag in ["quality_bridge_identified","transport_lambda_identified","joint_observational_validation"]:
        check(q2[flag] is False,flag,str(q2[flag]),"interface interpretation paused")
    check(q2["human_validation"]=="pending","human_validation",str(q2["human_validation"]),"status correction required")
    check(q2["Q1_model"]["input_domains"]==q1["input_domains"] and q2["Q1_model"]["targets"]==q1["targets"],"Q1_names","mismatch","bridge paused")
    check(np.allclose(q2["Q1_model"]["pref"],q1["pref"],atol=1e-12),"Q1_pref","mismatch","bridge paused")
    check(np.allclose([q1["tau"],q1["lambda"],q1["kappa"]],
                      [q2["Q1_model"]["Q1_tau"],q2["Q1_model"]["Q1_ridge_lambda"],q2["Q1_model"]["Q1_interaction_kappa"]],
                      rtol=0,atol=1e-12),"Q1_fit_constants","tau/lambda/kappa mismatch","bridge paused")
    pref=np.asarray(q1["pref"],float)
    beta=np.asarray(q1["beta"],float)
    a=np.asarray(q1["a"],float)
    gamma=np.asarray(q1["gamma"],float)
    check(beta.shape==(17,13) and a.shape==(17,13) and gamma.shape==(17,17,13),
          "Q1_coefficient_shape",str([beta.shape,a.shape,gamma.shape]),"bridge paused")
    if beta.shape==(17,13) and a.shape==(17,13) and gamma.shape==(17,17,13):
        fref=float(pref@beta.mean(axis=1)+np.log1p(pref/q1["tau"])@a.mean(axis=1)
                   +pref@np.triu(gamma.mean(axis=2),1)@pref)
        check(np.isclose(fref,q2["Q1_model"]["F_A_pref"],rtol=1e-12,atol=1e-12),
              "Q1_F_A_pref",str([fref,q2["Q1_model"]["F_A_pref"]]),"bridge paused")
    for key,filename in [("baseline_parameters","baseline_parameters.json"),("quality_parameters","quality_parameters.json")]:
        check(sha256(Q2/"models"/filename)==q2["output_hashes"][key],"Q2_model_hash",filename,"parameter import paused")
    sample=np.load(Q2/"models/bootstrap_parameters.npz")
    rep=pd.read_csv(Q2/"tables/bootstrap_replicates.csv")
    q1sample=np.load(Q1/"models/fixed_hyperparameter_model_bootstrap300.npz")
    check(sample["baseline_parameters"].shape==(300,5) and sample["quality_kappa"].shape==(300,) and len(rep)==300 and rep.replicate.is_unique,"Q2_bootstrap_shape",str([(k,sample[k].shape) for k in sample.files]),"uncertainty paused")
    check(np.array_equal(sample["replicate"],np.sort(rep.replicate.to_numpy())) and rep.replicate.between(0,299).all(),"bootstrap_replicate_alignment",str(rep.replicate.describe().to_dict()),"uncertainty paused")
    q1_draw_shapes=(q1sample["beta"].shape==(300,17,13) and q1sample["a"].shape==(300,17,13)
                    and q1sample["gamma"].shape==(300,17,17,13))
    check(q1_draw_shapes,"Q1_bootstrap_shape",str([q1sample[k].shape for k in ["beta","a","gamma"]]),"uncertainty paused")
    if q1_draw_shapes and sample["F_ref"].shape==(300,) and sample["replicate"].shape==(300,) and set(sample["replicate"].tolist())==set(range(300)):
        fref_draws=(np.einsum("i,ri->r",pref,q1sample["beta"].mean(axis=2))
                    +np.einsum("i,ri->r",np.log1p(pref/q1["tau"]),q1sample["a"].mean(axis=2))
                    +np.einsum("i,rij,j->r",pref,np.triu(q1sample["gamma"].mean(axis=3),1),pref))
        q2_fref=sample["F_ref"][np.argsort(sample["replicate"])]
        check(np.allclose(fref_draws,q2_fref,rtol=1e-12,atol=1e-12),"Q1_Q2_bootstrap_F_ref",
              str(float(np.max(np.abs(fref_draws-q2_fref)))),"uncertainty paused")
    paired=pd.read_parquet(Q1/"intermediate/paired_train_1m.parquet")
    check(len(paired)==512 and all(f"p_{n}" in paired for n in q1["input_domains"]),"Q1_recipes",str(paired.shape),"hull solver paused")
    mapping=pd.read_csv(Q1/"tables/mapping_assumptions.csv")
    check(len(mapping)==17 and mapping.mixture_domain.is_unique and set(mapping.mixture_domain)==set(q1["input_domains"]),"Q1_mapping",str(mapping.mixture_domain.tolist()),"quality scenarios paused")
    ref=pd.read_csv(Q1/"tables/quality_reference_refit_resample20.csv")
    check(len(ref)==20 and ref.replicate.is_unique,"Q1_reference_refit",str(ref.shape),"reference sensitivity paused")
    checks=dict(document_extraction=extraction,C7_shape=list(c.shape),C7_context_counts=counts,Q1_interface_sha256=sha256(Q1/"models/q2_named_interface.json"),
                paired_train_sha256=sha256(Q1/"intermediate/paired_train_1m.parquet"),Q2_version=q2["version"],Q1_version=q1["version"],
                Q1_names_match=True,Q2_bootstrap_count=len(rep),Q1_refit_count=len(ref),human_validation="pending",
                nonnumerical_Q2_Q1_imports=nonnumerical_imports,issues=issues)
    save_json(OUT/"audit"/"imported_interface_checks.json",checks)
    pd.DataFrame([
        dict(source="C7",path=display_path(C7),role="observed architecture context metadata",read_raw=True,used_in_fit=False),
        dict(source="Q1",path=display_path(Q1),role="frozen coefficients/quality/map/512 recipes",read_raw=False,used_in_fit=False),
        dict(source="Q2",path=display_path(Q2),role="frozen parameters/bootstrap/interface",read_raw=False,used_in_fit=False),
        dict(source="A/B raw",path="not read",role="prohibited in Q3",read_raw=False,used_in_fit=False),
        dict(source="other C files",path="not read",role="Q4 out of scope",read_raw=False,used_in_fit=False),
    ]).to_csv(OUT/"audit"/"data_use_ledger.csv",index=False)
    (OUT/"audit"/"data_discrepancies.md").write_text("# Q3 discrepancies\n\n"+("\n".join(f"- {x['issue']}: {x['evidence']}. Impact: {x['impact']}" for x in issues) if issues else "No unexpected core input discrepancy.\n"),encoding="utf8")
    if issues:raise RuntimeError(f"Q3 input discrepancies; see audit/data_discrepancies.md: {issues}")
    snapshot_inputs("after")
    return checks
