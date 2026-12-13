"""Verify predictions and trainable CNN gradients against full-context fitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission29.helpers.core import *
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    records=json.loads((BASE/'cache_plan.json').read_text())['records']
    records=[records[0],next(r for r in records if r['source']=='valid')]
    items=[read(r) for r in records];net=Adapter();net.eval()
    # Nonzero norm bias checks zero history handling at rows below dilation.
    with torch.no_grad():net.block.norm.bias.add_(.013)
    h=torch.stack([d['h5'] for d in items]);state=h.new_zeros((len(items),48,net.block.dilation))
    full,_=net.block(h,state);full=net.norm(full);gathered=torch.cat([full[i,d['rows']] for i,d in enumerate(items)])
    current=torch.cat([d['cnn_current'] for d in items]);pred=net.head(gathered)+net.skip(current)
    expected=net.decoder.pieces(torch.cat([d['n'] for d in items]),torch.cat([d['current'] for d in items]),
        torch.cat([d['hidden'] for d in items]),net.new_base(torch.cat([d['base9'] for d in items]),pred,torch.cat([d['cnn_old'] for d in items])))
    sparse=net.pieces(items);errors=[float((a-b).abs().max().detach()) for a,b in zip(expected,sparse)]
    assert max(errors)<4e-6,errors
    torch.manual_seed(290701);projection=[torch.randn_like(expected[i]) for i in (0,3,4)]
    full_loss=sum((expected[i]*p).sum() for i,p in zip((0,3,4),projection));full_loss.backward()
    names={k:v for k,v in net.named_parameters() if v.requires_grad};reference={k:v.grad.clone() for k,v in names.items()}
    net.zero_grad(set_to_none=True);sparse=net.pieces(items);sum((sparse[i]*p).sum() for i,p in zip((0,3,4),projection)).backward()
    max_relative=0.;max_absolute=0.
    for k,v in names.items():
        error=(v.grad-reference[k]).abs();max_absolute=max(max_absolute,float(error.max()))
        rel=float(error.max())/max(float(reference[k].abs().max()),1e-6);max_relative=max(max_relative,rel)
        torch.testing.assert_close(v.grad,reference[k],atol=5e-5,rtol=2e-4,msg=k)
    report=dict(sequences=len(items),rows=sum(len(d['rows']) for d in items),piece_max_errors=errors,
        max_parameter_gradient_error=max_absolute,max_relative_to_parameter_max=max_relative,zero_history_checked=True,
        full_context_delayed_rows=True,selection_labels_used=False)
    (RUN/'sparse_parity.json').write_text(json.dumps(report,indent=2));event('cnn_sparse_training_parity',**report)


if __name__=='__main__':main()
