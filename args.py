import argparse
import os
import torch


def build_parser():
    p = argparse.ArgumentParser(
        description="CoupledVerifier — fingerprint liveness/spoof detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- experiment identity ---
    p.add_argument("--dataset", dest="dataset_name",
                   choices=["pretrain", "wvu_new", "wvu_old"],
                   help="Dataset to use")
    p.add_argument("--w_name",
                   help="Weight name, e.g. gr_F1_D3_A1  "
                        "(encodes: pretrain-type _ F<fingers> _ D<loss-cfg> _ A<arch>)")
    p.add_argument("--pretrain_type", choices=["gr", "g", "bin"],
                   help="Pretraining source: groll (gr), g, or binary (bin)")
    p.add_argument("--num_fingers", dest="num_join_fingers",
                   type=int, choices=[1, 2, 3, 4],
                   help="Number of fingers to fuse (1–4)")
    p.add_argument("--fnums", nargs="+",
                   help="Finger-number IDs for multi-finger runs, e.g. --fnums 2 3")
    p.add_argument("--margin", type=int,
                   help="Contrastive-loss margin (e.g. 60 for pretrain, 65 for wvu_old)")

    # --- fine-tuning ---
    p.add_argument("--finetune", dest="is_finetune",
                   action="store_true", default=None,
                   help="Enable fine-tuning mode")
    p.add_argument("--partial_finetune",
                   action="store_true", default=None,
                   help="Fine-tune only the last layer")
    p.add_argument("--load_pretrain_weights",
                   action="store_true", default=None,
                   help="Initialise from pretrained weights before fine-tuning")
    p.add_argument("--conversion_type",
                   choices=["PvsO", "OvsVFP", "OvsV", "VFPvsV"],
                   help="Cross-domain conversion type used when --finetune is set")
    p.add_argument("--save_w_name",
                   help="Subdirectory name under which fine-tuned weights are saved")

    # --- mode ---
    p.add_argument("--train", dest="is_train",
                   action="store_true", default=None,
                   help="Run in training mode (default in config)")
    p.add_argument("--test", dest="is_train",
                   action="store_false",
                   help="Run in evaluation/test mode")
    p.add_argument("--load_model", dest="is_load_model",
                   action="store_true", default=None,
                   help="Load existing checkpoint(s) before running")
    p.add_argument("--all_pairs", dest="is_all_pairs",
                   action="store_true", default=None,
                   help="Evaluate all standard finger-pair combinations")
    p.add_argument("--combined_w_name",
                   help="Weight-set name used for score-fusion loading")

    # --- test options ---
    p.add_argument("--no_augment", dest="is_test_augment",
                   action="store_false", default=None,
                   help="Disable test-time augmentation")
    p.add_argument("--no_ensemble", dest="is_ensemble",
                   action="store_false", default=None,
                   help="Disable ensemble fusion over saved checkpoints")
    p.add_argument("--num_test_aug", type=int,
                   help="Number of test-time augmentations")

    # --- training hyper-parameters ---
    p.add_argument("--epochs", dest="num_epochs", type=int,
                   help="Number of training epochs")
    p.add_argument("--batch_size", type=int,
                   help="Batch size")
    p.add_argument("--lr", dest="learning_rate", type=float,
                   help="Learning rate for Adam")

    # --- hardware ---
    p.add_argument("--device",
                   help="PyTorch device string, e.g. cuda:0 or cpu")
    p.add_argument("--no_multi_gpu", dest="multi_gpus",
                   action="store_false", default=None,
                   help="Disable DataParallel multi-GPU training")

    return p


def apply_overrides(cfg, args):
    """
    Override cfg (the config module) with any CLI values the user supplied,
    then re-derive all downstream path and flag variables so the config stays
    internally consistent.  Only fields explicitly passed on the command line
    are changed; everything else keeps its config.py default.
    """
    _override_fields(cfg, args)
    _reconfigure(cfg, args)


def _override_fields(cfg, args):
    if args.dataset_name is not None:
        cfg.dataset_name = args.dataset_name
    if args.w_name is not None:
        cfg.w_name = args.w_name
    if args.pretrain_type is not None:
        cfg.pretrain_type = args.pretrain_type
    if args.num_join_fingers is not None:
        cfg.num_join_fingers = args.num_join_fingers
    if args.fnums is not None:
        cfg.fnums = [args.fnums]
    if args.margin is not None:
        cfg.margin = args.margin
    if args.is_finetune is not None:
        cfg.is_finetune = args.is_finetune
    if args.partial_finetune is not None:
        cfg.partial_finetune = args.partial_finetune
    if args.load_pretrain_weights is not None:
        cfg.load_pretrain_weights = args.load_pretrain_weights
    if args.conversion_type is not None:
        cfg.conversion_type = args.conversion_type
    if args.save_w_name is not None:
        cfg.save_w_name = args.save_w_name
    if args.is_train is not None:
        cfg.is_train = args.is_train
    if args.is_load_model is not None:
        cfg.is_load_model = args.is_load_model
    if args.is_all_pairs is not None:
        cfg.is_all_pairs = args.is_all_pairs
    if args.combined_w_name is not None:
        cfg.combined_w_name = args.combined_w_name
    if args.is_test_augment is not None:
        cfg.is_test_augment = args.is_test_augment
    if args.is_ensemble is not None:
        cfg.is_ensemble = args.is_ensemble
    if args.num_test_aug is not None:
        cfg.num_test_aug = args.num_test_aug
    if args.num_epochs is not None:
        cfg.num_epochs = args.num_epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.multi_gpus is not None:
        cfg.multi_gpus = args.multi_gpus
    if args.device is not None:
        cfg.device = torch.device(args.device)


def _reconfigure(cfg, args=None):
    """Re-derive every computed field after primary fields have been updated."""
    cfg.photo_type = "v" if cfg.dataset_name == "wvu_new" else ""
    cfg.img_dim = cfg.num_join_fingers
    cfg.is_save_model = cfg.is_train

    # is_test_augment is forced off during training; in test mode it defaults on
    # unless the user explicitly passed --no_augment.
    user_set_augment = args is not None and args.is_test_augment is not None
    if not user_set_augment:
        cfg.is_test_augment = not cfg.is_train

    if not cfg.is_test_augment:
        cfg.num_test_aug = 1
    elif args is None or args.num_test_aug is None:
        # config.py collapses num_test_aug to 1 at import time when is_train=True;
        # restore the original default (config.py line 28) now that augment is on.
        cfg.num_test_aug = 2

    # dataset split names
    if cfg.dataset_name == "wvu_old":
        cfg.train_dataset = "amar_clean_all_as_train"
        cfg.test_dataset = "amar_clean_r60_as_test"
    elif cfg.dataset_name == "wvu_new":
        cfg.train_dataset = "bin_finetune"
        cfg.test_dataset = "wvu_new_combine"
    elif cfg.dataset_name == "pretrain":
        if cfg.pretrain_type == "bin":
            cfg.train_dataset = "bin_pretrain"
        elif cfg.pretrain_type == "gr":
            cfg.train_dataset = "groll_pretrain"
        elif cfg.pretrain_type == "g":
            cfg.train_dataset = "g_pretrain"
        cfg.test_dataset = "wvu_new_combine"

    # data paths
    cfg.train_photo_dir = os.path.join(cfg.datasets_dir, cfg.train_dataset, "photo")
    cfg.train_print_dir = os.path.join(cfg.datasets_dir, cfg.train_dataset, "print")
    cfg.test_photo_dir  = os.path.join(cfg.datasets_dir, cfg.test_dataset,  "photo")
    cfg.test_print_dir  = os.path.join(cfg.datasets_dir, cfg.test_dataset,  "print")

    # checkpoint dirs
    cfg.dataset_cp_dir  = os.path.join(cfg.root_dir, "checkpoints", cfg.dataset_name)
    cfg.saved_img_dir   = os.path.join(cfg.dataset_cp_dir, "images")
    cfg.saved_data_dir  = os.path.join(cfg.dataset_cp_dir, "data")
    cfg.new_weights_dir = os.path.join(cfg.root_dir, "checkpoints", "wvu_new", cfg.photo_type)

    # weight dirs
    if cfg.dataset_name == "wvu_old":
        cfg.w_dir = os.path.join(cfg.old_weights_dir, cfg.w_name)
        cfg.combined_w_dir = os.path.join(cfg.old_weights_dir, cfg.combined_w_name)
    elif cfg.dataset_name == "wvu_new":
        cfg.w_dir = os.path.join(cfg.new_weights_dir, cfg.w_name)
        cfg.combined_w_dir = os.path.join(cfg.new_weights_dir, cfg.combined_w_name)
    elif cfg.dataset_name == "pretrain":
        cfg.w_dir = os.path.join(cfg.pretrain_weights_dir, cfg.w_name)

    # model file paths
    try:
        arch = next(s for s in cfg.w_name.split("_") if s in {"A1","A2","A3","A4","A5"})
    except StopIteration:
        arch = ""
    if arch == "A1":
        cfg.model_file = os.path.join(cfg.w_dir, "model_res18_m%d_" % cfg.margin)
    elif arch == "A2":
        cfg.model_file = os.path.join(cfg.w_dir, "model_atten_m%d_" % cfg.margin)
    elif arch == "A5":
        cfg.model_file = os.path.join(cfg.w_dir, "model_dense_m%d_" % cfg.margin)
    cfg.best_model = os.path.join(cfg.w_dir, "best_model_")

    # fine-tune save dir
    if cfg.is_finetune and cfg.save_w_name:
        if cfg.conversion_type == "PvsO":
            cfg.save_w_dir = os.path.join(cfg.pretrain_weights_dir, cfg.save_w_name)
        elif cfg.conversion_type in ("OvsVFP", "OvsV"):
            cfg.save_w_dir = os.path.join(cfg.old_weights_dir, cfg.save_w_name)
        elif cfg.conversion_type == "VFPvsV":
            cfg.save_w_dir = os.path.join(
                cfg.root_dir, "checkpoints", "wvu_new", "vfp", cfg.save_w_name)

    # all_fnums grid
    if cfg.is_all_pairs:
        if cfg.dataset_name == "wvu_old":
            if cfg.num_join_fingers == 2:
                cfg.all_fnums = [["2","3"],["3","4"],["7","8"],["8","9"],["2","7"]]
            elif cfg.num_join_fingers == 3:
                cfg.all_fnums = [["2","3","4"],["2","3","7"],["2","7","8"],["3","7","8"]]
            elif cfg.num_join_fingers == 4:
                cfg.all_fnums = [["2","3","7","8"]]
        elif cfg.dataset_name == "wvu_new":
            if cfg.num_join_fingers == 2:
                cfg.all_fnums = [["7","8"],["8","9"],["9","10"],["7","9"]]
            elif cfg.num_join_fingers == 3:
                cfg.all_fnums = [["7","8","9"],["8","9","10"],["7","9","10"]]
            elif cfg.num_join_fingers == 4:
                cfg.all_fnums = [["7","8","9","10"]]
