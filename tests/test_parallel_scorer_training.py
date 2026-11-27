"""Episode feature reuse and exact optimizer-boundary resume."""
import json,sys
from pathlib import Path
import numpy as np
import pytest
import torch
from training.parallel_scorer.episode_cache import episode_packet
from training.parallel_scorer.model import ScorerConfig

def test_episode_cache_exact_bfloat_prefix_and_revision(tmp_path):
    values=torch.randn(384,12).bfloat16()
    mm=np.memmap(tmp_path/"features.bf16",mode="w+",dtype=np.uint16,shape=(384,12))
    mm[:]=values.view(torch.uint16).numpy();mm.flush();del mm
    torch.save(torch.randn(3,10),tmp_path/"text.pt")
    (tmp_path/"COMPLETE.json").write_text(json.dumps(dict(episode_id="a",task="pick",
        frames=2,fps=25.,vision_dim=12,text_dim=10,encoder_revision="r")))
    record=dict(episode_id="a",task="pick",fps=25.,query_frame=0,
                episode_features=str(tmp_path),target=json.dumps(dict(default_score=50,blocks=[])))
    packet=episode_packet(record,"r")
    torch.testing.assert_close(packet["features"],values[:192],rtol=0,atol=0)
    assert packet["features"].shape==(192,12) and packet["times"].max()==0
    assert packet["targets"].eq(50).all()
    with pytest.raises(ValueError,match="Stale"):episode_packet(record,"wrong")
    with pytest.raises(ValueError,match="prefix"):episode_packet(dict(record,query_frame=2),"r")

def test_exact_resumption_matches_uninterrupted(monkeypatch,tmp_path):
    from training.parallel_scorer import train
    torch.manual_seed(19)
    rows=[]
    for j in range(4):
        packet=dict(features=torch.randn(7,12),text=torch.randn(3,10),
            times=torch.arange(7).float(),xy=torch.rand(7,2),modalities=torch.arange(7)%2,
            sensors=torch.zeros(7,dtype=torch.long),query_time=6.,
            ids=[str(i) for i in range(7)],encoder_revision="test",
            targets=torch.linspace(0,100,7))
        path=tmp_path/f"packet{j}.pt";torch.save(packet,path)
        rows.append(dict(id=str(j),episode_id=str(j),feature_path=str(path)))
    trainfile=tmp_path/"train.jsonl";valfile=tmp_path/"val.jsonl"
    trainfile.write_text("".join(json.dumps(r)+"\n" for r in rows[:3]))
    valfile.write_text(json.dumps(rows[-1])+"\n")
    def preset(name,**kw):
        return ScorerConfig(**dict(kw,width=16,layers=2,heads=2,checkpoint_layers=False))
    monkeypatch.setattr(train.ScorerConfig,"preset",preset)
    def run(output,steps,resume=False):
        argv=["train","--manifest",str(trainfile),"--validation",str(valfile),
          "--output",str(tmp_path/output),"--device","cpu","--revision","test",
          "--epochs","1","--accumulate","1","--checkpoint-steps","1",
          "--cpu-threads","2","--max-updates",str(steps)]
        if resume:argv.append("--resume")
        monkeypatch.setattr(sys,"argv",argv);train.main()
    run("whole",3);run("split",1);run("split",3,True)
    a=torch.load(tmp_path/"whole/last-state.pt",weights_only=True)
    b=torch.load(tmp_path/"split/last-state.pt",weights_only=True)
    assert a["updates"] == b["updates"] == 3
    assert (a["epoch"], a["cursor"]) == (b["epoch"], b["cursor"]) == (1, 0)
    for k in a["model"]:torch.testing.assert_close(a["model"][k],b["model"][k],rtol=0,atol=0)
    for key,state in a["optimizer"]["state"].items():
        for k,v in state.items():torch.testing.assert_close(v,b["optimizer"]["state"][key][k],rtol=0,atol=0)
    # Resuming a completed epoch preserves the completed run.
    run("split",4,True)
    assert (tmp_path/"split/COMPLETE.json").exists()


def test_linear_patch_projection_matches_float32_conv_and_gradients():
    from copy import deepcopy
    from types import SimpleNamespace
    from training.qwen_scorer.vision_patch_linear import enable_linear_patch_embed
    from torch import nn
    class Patch(nn.Module):
        def __init__(self):
            super().__init__();self.proj=nn.Conv3d(3,16,kernel_size=(2,4,4),stride=(2,4,4))
        def forward(self,x):return self.proj(x.reshape(-1,3,2,4,4)).reshape(-1,16)
    a=Patch();b=deepcopy(a);enable_linear_patch_embed(SimpleNamespace(patch_embed=b))
    x=torch.randn(32,96);y=a(x);z=b(x)
    torch.testing.assert_close(y,z,atol=1e-6,rtol=1e-5)
    y.square().sum().backward();z.square().sum().backward()
    for v,w in zip(a.parameters(),b.parameters()):torch.testing.assert_close(v.grad,w.grad,atol=1e-5,rtol=1e-5)

@pytest.mark.parametrize("name,width,heads,count", [("p067m",64,1,66752),("p26m",128,2,264576),("p59m",192,3,593472)])
def test_submillion_scorers(name,width,heads,count):
    from training.parallel_scorer.model import ParallelScorer
    c=ScorerConfig.preset(name,vision_dim=12,text_dim=10,checkpoint_layers=False)
    m=ParallelScorer(c)
    assert (c.width,c.heads,c.layers)==(width,heads,1)
    assert m.counts()["interaction"]==count
    y=m(torch.randn(9,12),torch.randn(3,10),torch.arange(9).float(),torch.rand(9,2),torch.zeros(9,dtype=torch.long),torch.zeros(9,dtype=torch.long),8.)
    y.square().mean().backward()
    assert torch.isfinite(y).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_native_tactile_area_mapping_backpropagates_to_four_cells():
    from training.parallel_scorer.train_rl import native_domain
    packet=dict(features=torch.zeros(6,2),modalities=torch.tensor([0,0,1,1,1,1]))
    record=dict(query_frame=0,target_raw_frame=1,alignment_provenance='verified',
        video_candidate_map=[0,-1],tactile_candidate_map=[[2,3,4,5],[-1]*4])
    prepared=dict(latent_dict=dict(targets=torch.zeros(1,1,2,1,1)),
        action_dict=dict(tactile_global_targets=torch.zeros(1,1,1,2,1,1)))
    index,modes,_=native_domain(packet,record,prepared,(1,1,1))
    logits=torch.arange(6,dtype=torch.float32,requires_grad=True)
    native=logits[index].mean(-1)
    assert native.tolist()==[0.,3.5]
    native[modes==1].sum().backward()
    torch.testing.assert_close(logits.grad,torch.tensor([0.,0.,.25,.25,.25,.25]))


def test_distributed_sensitivity_gradient_matches_global_objective():
    from training.parallel_scorer.rl import SensitivityWeights
    rewards=[[0.,1.,2.,3.],[0.,.1,.2,.3],[2.,2.,2.,2.],[0.,2.,4.,6.]]
    weights,_,_=SensitivityWeights().weights(rewards)
    x=torch.tensor(2.,requires_grad=True)
    losses=torch.tensor([1.,4.,2.,3.])*x*x
    global_gradient=torch.autograd.grad((weights*losses).sum()+.01*losses.mean(),x,retain_graph=True)[0]
    local=[]
    for rank in range(2):
        sl=slice(rank*2,(rank+1)*2)
        objective=2*(weights[sl]*losses[sl]).sum()+.01*losses[sl].mean()
        local.append(torch.autograd.grad(objective,x,retain_graph=True)[0])
    torch.testing.assert_close(torch.stack(local).mean(),global_gradient)


def test_sft_regression_matches_paper_for_tied_labels():
    from training.parallel_scorer.data import regression_loss

    logits = torch.tensor([0., 0., 10.], requires_grad=True)
    targets = torch.tensor([100., 100., 0.])
    supervised = torch.tensor([True, True, False])
    loss = regression_loss(logits, targets, supervised)
    torch.testing.assert_close(loss, torch.tensor(.125))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([-.0625, -.0625, 0.]))


def test_fifo_calibration_averages_tasks_and_draws(tmp_path):
    from types import SimpleNamespace
    from training.parallel_scorer.train_rl import calibrate_reward

    packet = dict(features=torch.zeros(3, 8), text=torch.zeros(1, 8),
                  modalities=torch.zeros(3, dtype=torch.long), times=torch.tensor([0., 1., 2.]),
                  xy=torch.zeros(3, 2), sensors=torch.zeros(3, dtype=torch.long),
                  ids=["a", "b", "c"], query_time=2., encoder_revision="test")
    packet_file = tmp_path / "features.pt"
    torch.save(packet, packet_file)
    rows = []
    for number in (1, 3):
        batch = tmp_path / f"{number}.pt"
        torch.save({"value": number}, batch)
        rows.append(dict(id=str(number), task=str(number), feature_path=str(packet_file),
                         n0_batch=str(batch), fps=1.0, query_frame=2, target_raw_frame=3,
                         alignment_provenance=True, video_candidate_map=[0, 1, 2, -1]))

    class Reward:
        trainer = SimpleNamespace(patch_size=(1, 1, 1))

        def prepare(self, raw, seed, time):
            return dict(**raw, ikv_training={}, latent_dict={"targets": torch.zeros(1, 1, 4, 1, 1)}, action_dict={})

        def evaluate(self, prepared, video, budgets, tactile):
            assert video.tolist() == [0., 1., 1., 0.]
            return None, dict(video=prepared["value"], action=4., tactile=0.), None

    cfg = dict(calibration_queries_per_task=1, calibration_draws=2, budget_choices=[[2, 0, 0]])
    result = calibrate_reward(Reward(), rows, "test", cfg)
    assert result == dict(reward_scales=[2., 4., 1e-6], query_ids=["1", "3"], draws_per_query=2)


def test_stage3_checkpoint_accepts_online_backend_with_training_budgets(tmp_path):
    from types import SimpleNamespace
    from server_test_helpers import TWAMServer

    capacities = dict(video_capacity=8, action_capacity=4, tactile_capacity=4)
    live = dict(**capacities, score_backend="parallel", history_storage="cpu_archive",
                query_weight=0, action_query_weight=0, tactile_query_weight=0,
                sys2_task="pick", sys2_endpoint="http://localhost:8097")
    (tmp_path / "train_meta.json").write_text(json.dumps(dict(
        kv_retention=capacities, ikv_train_capacity=16, use_ikv_training=True,
        parallel_scorer_sha256="abc", kv_semantic_provenance="stage1")))
    server = TWAMServer.__new__(TWAMServer)
    server.job_config = SimpleNamespace(wan22_pretrained_model_name_or_path=str(tmp_path),
                                       kv_retention=live, ikv_train_capacity=16,
                                       use_ikv_training=True, kv_cache_policy="global")
    server._check_train_serve_consistency()
    assert server._expected_scorer_sha256 == "abc"
    live.update(video_capacity=7, tactile_capacity=5)
    with pytest.raises(RuntimeError, match="video_capacity"):
        server._check_train_serve_consistency()


def test_stage3_step_updates_executor_with_frozen_scorer():
    from test_global_kv_retention import tiny_model
    from test_ikv_training import training_input, original_loss
    from training.executor_guided import guided_loss
    from training.parallel_scorer.model import ParallelScorer, ScorerConfig

    data = training_input()
    budgets = [5, 4, 5]
    data["ikv_training"] = dict(capacity=sum(budgets), execution="masked",
        sample_capacity=False, retention=dict(version=2, video_capacity=5,
        action_capacity=4, tactile_capacity=5, persistence_weight=0.,
        query_weight=0., action_query_weight=0., tactile_query_weight=0.))
    executor = tiny_model(False).to(torch.bfloat16).train()
    trainer = original_loss()
    trainer.device = torch.device("cpu")
    scorer = ParallelScorer(ScorerConfig(vision_dim=8, text_dim=8, width=32,
                                         layers=1, heads=1)).eval().requires_grad_(False)
    packet = dict(features=torch.randn(16, 8), text=torch.randn(2, 8),
                  times=torch.arange(2).float().repeat_interleave(4).repeat(2),
                  modalities=torch.arange(2).repeat_interleave(8),
                  sensors=torch.arange(2).repeat_interleave(8),
                  xy=torch.rand(16, 2), query_time=1.)
    record = dict(fps=1.0, target_raw_frame=2, query_frame=1, alignment_provenance=True,
                  video_candidate_map=list(range(8)) + [-1]*4,
                  tactile_candidate_map=list(range(8, 16)) + [-1]*4)
    before = {name: param.detach().clone() for name, param in executor.named_parameters()}
    frozen = {name: param.detach().clone() for name, param in scorer.named_parameters()}
    optimizer = torch.optim.SGD(executor.parameters(), lr=0.1)
    losses = guided_loss(trainer, executor, scorer, packet, record, data, budgets)
    losses["total_loss"].backward()
    optimizer.step()
    assert torch.isfinite(losses["total_loss"])
    assert any(not torch.equal(param, before[name]) for name, param in executor.named_parameters())
    assert all(param.grad is None and torch.equal(param, frozen[name])
               for name, param in scorer.named_parameters())


def test_native_slot_rejects_mixed_historical_frames():
    import pytest
    from training.parallel_scorer.train_rl import partition_observation_slots

    packet = {"times": torch.tensor([0., 1.]), "query_time": 2.}
    with pytest.raises(ValueError, match="different times"):
        partition_observation_slots(packet, torch.tensor([[0, 0, 1, 1]]),
                                    torch.tensor([1]), [0, 1])


def test_expert_prefix_keeps_full_task_reference():
    from training.parallel_scorer.prepare_neosim_rl import prefix_batch

    batch = {
        "task_reference_dino": torch.arange(384),
        "text_emb": torch.zeros(64, 8),
        "dino_features": torch.zeros(11, 64, 384),
        "latents": torch.zeros(4, 11, 8, 8),
        "tactile_global_latent": torch.zeros(2, 4, 11, 8, 8),
        "tactile_cond_drop": torch.tensor(False),
    }
    clipped = prefix_batch(batch, 5)
    torch.testing.assert_close(clipped["task_reference_dino"][0], batch["task_reference_dino"])
    assert clipped["text_emb"].shape == (1, 64, 8)
    assert clipped["dino_features"].shape == (1, 5, 64, 384)
    assert clipped["latents"].shape == (1, 4, 5, 8, 8)
    assert clipped["tactile_global_latent"].shape == (1, 2, 4, 5, 8, 8)
