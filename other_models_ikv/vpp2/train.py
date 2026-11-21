"""Train the VPP2 executor on prepared IKV samples."""
import argparse

from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Complete VPP2 training YAML")
    parser.add_argument("overrides", nargs="*", help="Optional key=value overrides")
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    if cfg.train_mode not in ("video_only", "joint") or cfg.checkpoint_mode != "full":
        parser.error("Choose video_only or joint training with full checkpoints")
    if cfg.batch_size != 1:
        parser.error("IKV requires batch_size=1 per device; use gradient accumulation")
    from vpp2.runtime import run_training
    run_training(cfg)


if __name__ == "__main__":
    main()
