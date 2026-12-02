import os
import torch
import random
import argparse
import numpy as np
from config.config import cfg


def configure_random_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_flow_matching', action='store_true', default=None)
    parser.add_argument('--aero_checkpoint', default=None)
    parser.add_argument('--flow_cache_dir', default=cfg['flow']['cache_dir'])
    parser.add_argument('--flow_run_dir', default='outputs/flow_fm_smoke')
    parser.add_argument('--flow_epochs', type=int, default=3)
    parser.add_argument('--flow_max_steps', type=int, default=10)
    parser.add_argument('--flow_batch_size', type=int, default=2)
    parser.add_argument("--pretrained", type=int, default=0, help="use pre-trained model?")
    parser.add_argument("--trial", type=int, default=2, help="trial of pre-trained model")
    parser.add_argument("--epoch", type=int, default=100, help="epoch of pre-trained model")
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU ID to use')
    parser.add_argument('--robust', default=True, action='store_true')
    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--generalization_adjustment', default="0.0")
    parser.add_argument('--robust_step_size', default=0.01, type=float)
    parser.add_argument('--use_normalized_loss', default=False, action='store_true')
    parser.add_argument('--btl', default=True, action='store_true')
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--minimum_variational_weight', type=float, default=0)
    parser.add_argument("--max_samples_train", type=int, default=90000, help="maximum training samples")
    parser.add_argument("--max_samples_valid", type=int, default=9000, help="maximum validation samples")
    parser.add_argument("--num_experts", type=int, default=2, help="number of experts in Mixture of Experts")
    parser.add_argument("--learning_rate", type=float, default=1.5e-5, help="learning rate")
    parser.add_argument("--wandb_project", default="AERO", help="Weights & Biases project name")
    parser.add_argument("--wandb_entity", default=None, help="Weights & Biases team/entity (optional)")
    parser.add_argument("--wandb_run_name", default=None, help="Weights & Biases run name (optional)")
    parser.add_argument(
        "--wandb_mode",
        choices=("online", "offline", "disabled"),
        default="online",
        help="W&B logging mode; use offline on a machine without network access",
    )
    return parser

# python train_yopo.py --num_experts 2 --learning_rate 1.5e-5 

if __name__ == "__main__":
    args = parser().parse_args()
    configure_random_seed(0)    # set random seed
    enabled = cfg['use_flow_matching'] if args.use_flow_matching is None else args.use_flow_matching
    if enabled:
        from policy.flow_trainer import run_flow_training
        run_flow_training(args)
        raise SystemExit(0)
    from policy.yopo_trainer import YopoTrainer

    # save the configuration and other files
    log_dir = os.path.dirname(os.path.abspath(__file__)) + "/saved"
    os.makedirs(log_dir, exist_ok=True)
    checkpoint_path = log_dir + "/YopoDROMoE_{}/epoch{}.pth".format(args.trial, args.epoch) if args.pretrained else ""
    epochs = args.epoch
    gpu_id = args.gpu_id
    robust = args.robust
    alpha = args.alpha
    generalization_adjustment = args.generalization_adjustment
    robust_step_size = args.robust_step_size
    use_normalized_loss = args.use_normalized_loss
    btl = args.btl
    gamma = args.gamma
    minimum_variational_weight = args.minimum_variational_weight
    max_samples_train = args.max_samples_train
    max_samples_valid = args.max_samples_valid
    num_experts = args.num_experts
    learn_rate = args.learning_rate
    print("epochs:", epochs)
    
    print("learning_rate:", learn_rate)
    print("use_normalized_loss:", use_normalized_loss)

    trainer = YopoTrainer(
        robust=robust,
        alpha=alpha,
        generalization_adjustment=generalization_adjustment,
        robust_step_size=robust_step_size,
        use_normalized_loss=use_normalized_loss,
        btl=btl,
        gamma=gamma,
        minimum_variational_weight=minimum_variational_weight,
        learning_rate=learn_rate,
        batch_size=16,
        loss_weight=[1.0, 1.0],
        run_dir=log_dir,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name,
        wandb_mode=args.wandb_mode,
        wandb_config={
            **vars(args),
            "seed": 0,
            "batch_size": 16,
            "loss_weight": [1.0, 1.0],
        },
        checkpoint_path=checkpoint_path,
        save_on_exit=True,
        max_samples_train=max_samples_train,
        max_samples_valid=max_samples_valid,
        num_experts=num_experts,
        gpu_id=gpu_id
    )

    trainer.train(epoch=epochs)

    print("Run AERO Finish!")
