# src/main.py
import sys
import os

from configs.config_factory import ConfigFactory
from train.trainers.trainer_unimodal import Trainer as UnimodalTrainer
from test.evaluator import Evaluator  as Evaluator


def main():
    config = ConfigFactory.from_cli()
    args = config
    args.print_args()

    os.makedirs(os.path.join(args.checkpoint_dir, args.train_full_run_name), exist_ok=True)
    args.serialize_args(os.path.join(args.checkpoint_dir, args.train_full_run_name, 'config.json'))

    if args.mode == 'train':
        if args.train_type == 'unimodal':
            trainer = UnimodalTrainer(args)
        else:
            raise ValueError(f"Unknown train type: {args.train_type}")
        trainer.train()

    evaluator = Evaluator(args)
    evaluator.evaluate()


if __name__ == '__main__':
    main()
