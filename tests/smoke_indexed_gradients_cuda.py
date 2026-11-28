"""Full executor loss/backward/AdamW parity for fused native KV accumulation."""
import os,json,sys
from pathlib import Path
from copy import deepcopy
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import torch
from n0_twam.models.mot import WanMoTTransformer3DModel
from test_ikv_training import training_input, original_loss

torch.set_num_threads(1);torch.manual_seed(123)
a=WanMoTTransformer3DModel(patch_size=(1,2,2),num_attention_heads=1,attention_head_dim=32,in_channels=2,out_channels=2,action_dim=3,text_dim=8,freq_dim=4,ffn_dim=32,num_layers=2,rope_max_seq_len=32,attn_mode="torch",use_local_tactile=False).to(device="cuda",dtype=torch.bfloat16).train()
b=deepcopy(a)
a.mot.gradient_checkpointing=b.mot.gradient_checkpointing=True
raw=training_input("cuda")
raw["latent_dict"]["dense_dino_features"]=torch.ones(1,3,4,2,device="cuda")
raw["ikv_training"]=dict(capacity=20,retention=dict(version=2,video_capacity=8,action_capacity=4,tactile_capacity=8,query_weight=0.,action_query_weight=0.,tactile_query_weight=0.),execution="masked",sample_capacity=False,compact_attention=True,compact_max_packed_keys=512)
# A fixed causal scorer trace with two-frame visual/tactile retention. Every
# branch uses the same trace, capacities, full-trajectory targets and noise.
trace=[]
for frame in range(3):
    first=max(0,frame-1)*4;last=(frame+1)*4
    ids=torch.cat((torch.arange(first,last),torch.arange(12+first,12+last)))
    trace.append((ids,ids))
raw["ikv_training"]["scorer_trajectory"]=trace
losses=[]
for mode,model in (("0",a),("1",b)):
    os.environ["IKV_FUSED_KV_GRADIENTS"]=mode
    output=model(deepcopy(raw),train_mode=True)
    loss=original_loss().compute_loss(raw,output)["total_loss"]
    loss.backward();losses.append(loss.detach())
torch.testing.assert_close(losses[0],losses[1],rtol=0,atol=0)
count=0;diff=denom=0.
for (name,x),(_,y) in zip(a.named_parameters(),b.named_parameters()):
    if x.grad is None:
        assert y.grad is None;continue
    assert torch.isfinite(y.grad).all(),name
    torch.testing.assert_close(x.grad,y.grad,rtol=.003,atol=1e-6,msg=lambda m:name+":"+m)
    diff+=float((x.grad.float()-y.grad.float()).square().sum())
    denom+=float(x.grad.float().square().sum());count+=1
for model in (a,b):
    torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True,foreach=False).step()
max_parameter_error=0.
for x,y in zip(a.parameters(),b.parameters()):
    torch.testing.assert_close(x,y,rtol=.001,atol=1e-6)
    max_parameter_error=max(max_parameter_error,float((x-y).detach().abs().max()))
print(json.dumps(dict(status="passed",loss=float(losses[0]),gradient_relative_l2=(diff/max(denom,1e-30))**.5,parameter_gradients_checked=count,max_parameter_error=max_parameter_error)),flush=True)
