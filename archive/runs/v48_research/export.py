"""Build one reviewable payload; create no ZIP during experimentation."""
from common import *
from forest import Base
from runs.v43_47_batch.common import heaps
import zipfile,ast,lightgbm as lgb
from numba import njit

STAGE=ROOT/'submission48'


@njit
def tree_sums(x,features,thresholds,leaves):
    out=np.zeros((len(x),2),np.float64)
    for row in range(len(x)):
        for k in range(2):
            for t in range(features.shape[1]):
                node=0
                for _ in range(3):
                    j=np.int32(features[k,t,node])
                    node=2*node+1+np.int32(x[row,j]>thresholds[k,t,node])
                out[row,k]+=leaves[k,t,node-7]
    return out


def export():
    audit=json.loads((RUN/'audit_report.json').read_text())
    selected=json.loads((RUN/'frozen_selection.json').read_text())
    use_new=bool(audit['quality_gate_passed'] and not selected.get('use_confirmed_reference',False))
    decision=dict(use_new_model=use_new,reason='Frozen quality gate passed' if use_new else 'Retain the best confirmed model; new frozen candidate did not establish improvement',
        only_archive='submission48.zip',public_score=None)
    write(RUN/'deployment_decision.json',decision)
    archive=ROOT/'submission42.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==PARENT_SHA
    if not (RUN/'prior_archives.json').exists():
        write(RUN/'prior_archives.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.zip')})
    STAGE.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        files=[name for name in z.namelist() if name.endswith(('.py','.npz'))]
        for name in files:(STAGE/name).write_bytes(z.read(name))
    if use_new:
        base=Base(selected['base']);option=selected['correction']['option']
        with np.load(STAGE/'neural_weights.npz') as z:weights={k:z[k].copy() for k in z.files}
        state=base.net.state_dict()
        mapping={'project':'project.weight','bproject':'project.bias','out':'out.weight','bout':'out.bias',
            'skip':'skip.weight','bskip':'skip.bias'}
        for dest,source in mapping.items():
            value=state[source].detach().numpy().astype(np.float32)
            if dest in ('project','skip'):
                value=np.pad(value,((0,0),(0,6)))
            weights[dest]=np.ascontiguousarray(value)
        if base.root_forest:
            ff=weights['forest_features'].copy();ft=weights['forest_thresholds'].copy()
            fl=weights['forest_leaves'].astype(np.float64)*.125;root_count=32
        else:
            ff=np.zeros((2,0,7),np.float32);ft=ff.copy();fl=np.zeros((2,0,8),np.float64);root_count=0
        if option['trees']:
            model_dir=RUN/'root_control' if option.get('basis')=='root' else RUN
            models=[lgb.Booster(model_file=str(model_dir/f"forest_{option['family']}_target{k}.txt")) for k in (0,1)]
            ef,et,el,_=heaps(models,option['trees'],option['blend'])
            ff=np.concatenate((ff,ef),axis=1);ft=np.concatenate((ft,et),axis=1);fl=np.concatenate((fl,el),axis=1)
        used=sorted({int(v-132 if v<244 else v-244) for v in ff.ravel() if v>=132})
        assert all(0<=i<112 for i in used)
        positions={j:i for i,j in enumerate(used)}
        for where in np.ndindex(ff.shape):
            v=int(ff[where])
            if v>=244:ff[where]=132+len(used)+positions[v-244]
            elif v>=132:ff[where]=132+positions[v-132]
        if option['trees']:
            fitting=np.load(model_dir/'forest_fit_features.npy',mmap_mode='r')
            ix=np.linspace(0,len(fitting)-1,512,dtype=np.int64)
            full=np.array(fitting[ix]);fitting._mmap.close()
            if option['family']=='innovation':
                source=np.load(RUN/'innovation_fit.npy',mmap_mode='r')
                iq=np.array(source[ix]);source._mmap.close()
                full=np.column_stack((full,iq,abs(iq)))
            compact=np.column_stack((full[:,:132],full[:,132+np.array(used,np.int64)],full[:,244+np.array(used,np.int64)])) if used else full[:,:132].copy()
            expected=np.zeros((len(full),2),np.float64)
            if base.root_forest:
                expected+=.125*np.column_stack([m.predict(full[:,:128].astype(np.float32)/1024,num_iteration=32,num_threads=1)
                    for m in base.root.models])
            expected+=option['blend']*np.column_stack([m.predict(full.astype(np.float32)/1024,num_iteration=option['trees'],num_threads=1) for m in models])
            actual=tree_sums(compact,ff,ft,fl)
            error=float(abs(actual-expected).max());assert error<1e-10,error
            write(RUN/'compaction_verification.json',dict(rows=len(full),independent_lightgbm_max_error=error,
                gathered_innovation_coordinates=used,logical_split_features_preserved=True))
        with np.load(STAGE/'spectral_weights.npz') as z:input_std=z['std'][used].astype(np.float32)
        weights.update(forest_features=ff,forest_thresholds=ft,forest_leaves=fl,forest_blend=np.ones(2,np.float32),
            root_trees=np.full(2,root_count,np.float32),innovation_indices=np.array(used,np.float32),innovation_std=input_std)
        np.savez_compressed(STAGE/'neural_weights.npz',**weights)
        (STAGE/'solution.py').write_text((RUN/'solution_template.py').read_text(),encoding='utf-8')
        p=STAGE/'parent23.py'
        p.write_text(p.read_text().replace('weights[2]=np.asfortranarray(weights[2])','weights[2]=np.ascontiguousarray(weights[2])'),encoding='utf-8')
        p=STAGE/'parent14.py'
        p.write_text(p.read_text().replace('for i in (0,2,4,5,7,9):','for i in (0,4,5,7):'),encoding='utf-8')
        metadata=dict(candidate='submission48',approach='Broader fitting, compact neural readout and conditional shallow trees',
            parent_archive='submission42.zip',parent_sha256=PARENT_SHA,parent_confirmed_public_score=.65572,
            selection=selected,audit=audit,training_cache=json.loads((CACHE/'complete.json').read_text()),
            total_shallow_trees_per_target=ff.shape[1],new_innovation_coordinates=used,
            teacher_deployed=False,external_data=False,inference_targets_or_mask=False,public_score=None,
            runtime_layout='Same learned coefficients; zero input padding; contiguous small matrices, as previously verified in43-47',
            limitation='Validation historically reused; public/private gains and actual Linux runtime unmeasured')
    else:
        metadata=dict(candidate='submission48',approach='Unchanged best confirmed submission42 inference payload',
            parent_sha256=PARENT_SHA,parent_confirmed_public_score=.65572,new_candidate_audit=audit,
            reason=decision['reason'],public_score=.65572,public_score_refers_to='Exact same code/weights previously submitted as42')
    write(STAGE/'MODEL.json',metadata)
    (STAGE/'ATTRIBUTION.md').write_text('Only supplied competition data used. The inherited GRU, causal CNN and state-space encoder are retained. State-space background: Gu et al., NeurIPS2022, https://arxiv.org/abs/2206.11893. Training-only regression distillation follows the general idea of Hinton et al., https://arxiv.org/abs/1503.02531. A teacher, if used, is trained on supplied fitting data only and is not needed at inference. One-event innovations use the current and preceding input only. Activation tables are generated from mathematics, not external data.\n',encoding='utf-8')
    for name in files:
        if name.endswith('.py'):ast.parse((STAGE/name).read_text(),feature_version=(3,11))
    manifest=dict(files=files,hashes={name:hashlib.sha256((STAGE/name).read_bytes()).hexdigest() for name in files},
        decision=decision,python311_syntax='passed')
    write(RUN/'runtime_manifest.json',manifest)
    event('one_payload_exported',use_new_model=use_new,files=len(files),stage=str(STAGE))


if __name__=='__main__':
    setup(2);export()
