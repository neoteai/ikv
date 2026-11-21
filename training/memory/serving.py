"""Opt-in native N0-TWAM serving hooks for a bound frozen Memory scorer.

These hooks change cache retention only. Native observation encoding, model
forward, attention arithmetic, action transforms and denoising stay upstream.
"""
from .scorer_client import ScorerClient
from .serving_policy import FrozenMemoryRetention


def validate_config(cfg):
    if cfg.frame_chunk_size!=2 or cfg.action_per_frame!=12:
        raise ValueError("Serving must match native two-frame / twelve-action training")
    if cfg.height!=256 or cfg.width!=256 or len(cfg.obs_cam_keys)!=3:
        raise ValueError("Memory checkpoint requires three 256x256 cameras")
    if list(getattr(cfg,"tactile_keys",[])) or getattr(cfg,"env_type","none")!="none":
        raise ValueError("Memory is RGB-only with width-concatenated native cameras")
    if cfg.memory_scorer_sha256 is None:
        raise ValueError("An explicit frozen scorer binding is required")


def frozen_policy(server,device):
    scorer = server.memory_scorer
    return FrozenMemoryRetention(device, scorer.score_cells, observed_prefix=lambda: scorer.next_frame)


def install(Server):
    """Install before construction on a dedicated Memory server class."""
    original_reset=Server._reset
    original_encode=Server._encode_obs
    original_infer=Server.infer
    def reset(self,prompt=None):
        validate_config(self.job_config)
        if not hasattr(self,"memory_scorer"):
            self.memory_scorer=ScorerClient(self.job_config.memory_scorer_endpoint,
                self.job_config.memory_scorer_sha256)
        self.memory_scorer.reset(prompt)
        original_reset(self,prompt)
        self.memory_failed=False
        caches=self.transformer.mot.shared_attn
        cache=caches[0].attn_caches[self.cache_name]
        if len(cache["mask"])!=4096:raise ValueError("Memory requires exactly 4096 native KV slots")
        self.transformer.mot.retention_policies[self.cache_name]=frozen_policy(self,cache["mask"].device)
    def encode(self,obs):
        result=original_encode(self,obs)
        if result is None:return result
        images=obs["obs"] if isinstance(obs["obs"],list) else [obs["obs"]]
        count=int(result.shape[2])
        cold=self.memory_scorer.next_frame==0
        anchors=[0]+list(range(4,len(images),4)) if cold else list(range(3,len(images),4))
        if len(anchors)!=count or len(images)!=(1+4*(count-1) if cold else 4*count):
            raise ValueError("Native streaming VAE anchors differ from training")
        if getattr(self.job_config,"memory_audit",False):
            self.memory_encoded_audit=(self.memory_scorer.next_frame,result.detach().cpu().clone())
        self.memory_scorer.append(images,self.job_config.obs_cam_keys,anchors)
        return result
    def infer(self,obs):
        if getattr(self,"memory_failed",False) and not obs.get("reset"):
            raise RuntimeError("Previous Memory request failed; reset the episode before continuing")
        try:return original_infer(self,obs)
        except BaseException:
            self.memory_failed=True
            raise
    Server._reset=reset;Server._encode_obs=encode;Server.infer=infer
