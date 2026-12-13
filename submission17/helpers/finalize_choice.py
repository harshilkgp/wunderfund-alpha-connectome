"""Promote by the previously frozen selection ranking after deployment checks."""
from pathlib import Path
import json,hashlib,zipfile,shutil,os,datetime
ROOT=Path(__file__).resolve().parents[2]
FOLDERS=dict(submission15='v15_combined',submission16='v16_conditional',submission17='v17_metric_readout',submission18='v18_monotonic',submission19='v19_complementary',submission20='v20_distilled')


def main():
    ranking=json.loads((ROOT/'runs/v16_v17_selection_ranking.json').read_text())['ranking'];outcomes={};eligible=[]
    for row in ranking:
        version=row['version'];folder=ROOT/'runs'/FOLDERS[version];path=folder/'final_outcome.json'
        assert path.exists(),f'Finish {version} first'
        outcome=json.loads(path.read_text());outcomes[version]=outcome
        if not (outcome.get('quality_gate_passed') and outcome.get('local_runtime_screen_passed')):continue
        archive=Path(outcome['archive']);assert archive.is_relative_to(ROOT) and archive.exists()
        digest=hashlib.sha256(archive.read_bytes()).hexdigest();assert digest==outcome['sha256']
        with zipfile.ZipFile(archive) as z:assert z.testzip() is None
        assert outcome['standalone_verification']['max_error']==0
        eligible.append((row,outcome))
    assert eligible;row,outcome=eligible[0];version=row['version'];archive=Path(outcome['archive']);digest=outcome['sha256'];folder=ROOT/'runs'/FOLDERS[version]
    alias=ROOT/'submission7.zip'
    if not alias.exists() or hashlib.sha256(alias.read_bytes()).hexdigest()!=digest:
        tmp=ROOT/'submission7.tmp.zip';shutil.copy2(archive,tmp);assert hashlib.sha256(tmp.read_bytes()).hexdigest()==digest;os.replace(tmp,alias)
    assert (ROOT/'submission14_0.65510.zip').exists()
    report=json.loads((folder/'audit_report.json').read_text());public_path=ROOT/'runs/public_results.json';public=json.loads(public_path.read_text())
    best=public['known_public_best'];known=public.get('scored_candidates',{}).get(version,{}).get('public_score')
    public['current_submission7_zip']=dict(version=version,sha256=digest,public_score=known,local_audit=report['official']['weighted_pearson'],local_every20=report['every20']['weighted_pearson'],known_public_baseline=best['score'],known_public_baseline_archive=best['archive'],requested_public_score_verified=bool(known is not None and known>=.67))
    for candidate,value in outcomes.items():
        if value.get('quality_gate_passed') and value.get('local_runtime_screen_passed') and candidate not in public.get('scored_candidates',{}):
            audit=json.loads((ROOT/'runs'/FOLDERS[candidate]/'audit_report.json').read_text())
            public.setdefault('unscored_candidates',{})[candidate]=dict(archive=Path(value['archive']).name,sha256=value['sha256'],public_score=None,local_audit=audit['official']['weighted_pearson'],quality_gate_passed=True,local_runtime_screen_passed=True)
    public['latest_experiments']={v:dict(quality_gate_passed=o.get('quality_gate_passed',False),local_runtime_screen_passed=o.get('local_runtime_screen_passed'),outcome_file=f'runs/{FOLDERS[v]}/final_outcome.json') for v,o in outcomes.items() if v!='submission15'}
    public['archive_note']=f'Public best {best["version"]} scored{best["score"]:.5f}. submission7.zip contains {version}; public score is '+('unknown.' if known is None else str(known))+ ' The0.67public target remains unverified unless explicitly reported.'
    public['artifact_updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();tmp=public_path.with_suffix('.tmp.json');tmp.write_text(json.dumps(public,indent=2));os.replace(tmp,public_path)
    result=dict(selected_version=version,archive=archive.name,selected_alias=alias.name,sha256=digest,bytes=archive.stat().st_size,selection_ranking=ranking,ranking_uses_audit_scores=False,official_local_audit=report['official']['weighted_pearson'],every20_local_audit=report['every20']['weighted_pearson'],public_score=known,known_public_best=best,requested_public_score=.67,requested_score_verified=bool(known is not None and known>=.67))
    (ROOT/'runs/v16_v17_final_choice.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
