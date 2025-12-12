import argparse
from configs.run_configs.config_unimodal import DefaultArgs
from configs.run_configs.config_contrastive import ContrastiveArgs
from configs.run_configs.config_jepa import JepaArgs
from configs.run_configs.config_adaptation_jepa import AdaptationJepaArgs
from configs.run_configs.config_adaptation_l2 import AdaptationL2Args
from configs.run_configs.config_multilevel_jepa import MultilevelJepaArgs

class ConfigFactory:
    """Factory class that selects the correct subclass based on --config."""
    
    @staticmethod
    def from_cli():
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, default="default",
                            choices=["default", "contrastive", "jepa", "adaptation_jepa", "adaptation_l2", "multilevel_jepa"],
                            help="Choose experiment configuration type.")
        args, unknown = parser.parse_known_args()

        # Map string to subclass
        mapping = {
            "default": DefaultArgs,
            "contrastive": ContrastiveArgs,
            "jepa": JepaArgs, 
            "adaptation_jepa": AdaptationJepaArgs, 
            "adaptation_l2": AdaptationL2Args,
            "multilevel_jepa": MultilevelJepaArgs
        }

        cls = mapping.get(args.config)
        if cls is None:
            raise ValueError(f"Unknown config type: {args.config}")

        # Let subclass parse its own CLI args if needed
        obj = cls()

        # Re-parse the remaining CLI args for overrides
        override_parser = argparse.ArgumentParser()
        for k, v in obj.__dict__.items():
            if isinstance(v, (dict, list)):
                continue
            override_parser.add_argument(f"--{k}", type=type(v) if v is not None else str, default=None)
        overrides = override_parser.parse_args(unknown)
        for k, v in vars(overrides).items():
            if v is not None:
                obj.__dict__[k] = v

        # check if jointly and detached are in the args
        print("Jointly:", obj.jointly)
        print("Detached:", obj.detached)

        jointly = 'joint' if obj.jointly else 'freezed'
        detached = 'detached' if obj.detached else 'attached'
        obj.train_full_run_name = f"{obj.run_name}_{obj.dataset_name}_{obj.domain}_{obj.modality}_{jointly}_{detached}"
        return obj
