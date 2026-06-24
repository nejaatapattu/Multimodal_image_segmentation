import argparse
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.optim import AdamW
from torch.utils.data import DataLoader

from models.cmffn import CMFFN
from datasets.kitti360_dataset import KITTI360Dataset


NUM_CLASSES = 19
IGNORE_INDEX = 255
CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"
]


def poly_lr(base_lr, epoch, max_epochs, power=0.9, warmup_epochs=10):
    if epoch < warmup_epochs:
        return base_lr * 0.1
    t = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
    return base_lr * (1 - t) ** power


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler=None,
    amp_enabled=False,
    grad_accum_steps=1,
    log_every=0,
):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    device_type = torch.device(device).type

    for step, batch in enumerate(loader, start=1):
        image = batch["image"].to(device, non_blocking=True)
        points = batch["points"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(image, points)

            if logits.shape[-2:] != mask.shape[-2:]:
                logits = torch.nn.functional.interpolate(
                    logits,
                    size=mask.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

            loss = criterion(logits, mask)

        loss_for_backward = loss / grad_accum_steps
        if scaler is not None:
            scaler.scale(loss_for_backward).backward()
        else:
            loss_for_backward.backward()

        if step % grad_accum_steps == 0 or step == len(loader):
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            print(f"[train] batch {step}/{len(loader)} loss={loss.item():.4f}", flush=True)

    return total_loss / len(loader)


def update_confusion_matrix(conf_mat, logits, mask, num_classes, ignore_index):
    preds = logits.argmax(dim=1)
    valid = mask != ignore_index

    if not valid.any():
        return

    target = mask[valid]
    pred = preds[valid]
    indices = target * num_classes + pred
    conf_mat += torch.bincount(indices, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def compute_segmentation_metrics(conf_mat):
    conf_mat = conf_mat.float()

    true_positives = torch.diag(conf_mat)
    gt_per_class = conf_mat.sum(dim=1)
    pred_per_class = conf_mat.sum(dim=0)
    total = conf_mat.sum()

    pixel_accuracy = true_positives.sum() / total.clamp_min(1)

    class_accuracy = true_positives / gt_per_class.clamp_min(1)
    valid_classes = gt_per_class > 0
    mean_accuracy = class_accuracy[valid_classes].mean() if valid_classes.any() else torch.tensor(0.0)

    union = gt_per_class + pred_per_class - true_positives
    iou = true_positives / union.clamp_min(1)
    mean_iou = iou[valid_classes].mean() if valid_classes.any() else torch.tensor(0.0)

    class_frequency = gt_per_class / total.clamp_min(1)
    freq_weighted_iou = (class_frequency[valid_classes] * iou[valid_classes]).sum() if valid_classes.any() else torch.tensor(0.0)

    return {
        "pixel_accuracy": pixel_accuracy.item(),
        "mean_accuracy": mean_accuracy.item(),
        "mean_iou": mean_iou.item(),
        "freq_weighted_iou": freq_weighted_iou.item(),
        "per_class_iou": iou.tolist(),
    }


def save_per_class_iou_plot(per_class_iou, class_names, output_path, title=None):
    per_class_iou = torch.tensor(per_class_iou, dtype=torch.float32).cpu().numpy() * 100.0
    order = per_class_iou.argsort()
    ordered_names = [class_names[idx] for idx in order]
    ordered_iou = per_class_iou[order]

    plt.figure(figsize=(10, 7))
    bars = plt.barh(ordered_names, ordered_iou, color="seagreen")
    plt.xlabel("IoU (%)")
    plt.xlim(0, 100)
    plt.grid(axis="x", linestyle="--", alpha=0.4)

    if title is not None:
        plt.title(title)

    for bar, value in zip(bars, ordered_iou):
        plt.text(
            value + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}",
            va="center",
            fontsize=8
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_miou_curve(miou_history, output_path, title="Validation mIoU vs Epoch"):
    epochs = list(range(1, len(miou_history) + 1))
    miou_percent = [value * 100.0 for value in miou_history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, miou_percent, marker="o", linewidth=2, color="navy")
    plt.xlabel("Epoch")
    plt.ylabel("mIoU (%)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xticks(epochs)

    if miou_percent:
        best_epoch = int(torch.tensor(miou_percent).argmax().item()) + 1
        best_miou = max(miou_percent)
        plt.scatter([best_epoch], [best_miou], color="crimson", zorder=3)
        plt.text(best_epoch, best_miou + 0.5, f"best={best_miou:.2f}%", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_training_checkpoint(
    output_path,
    model,
    optimizer,
    scaler,
    epoch,
    max_epochs,
    base_lr,
    best_miou,
    miou_history,
    val_metrics,
):
    checkpoint = {
        "epoch": epoch,
        "max_epochs": max_epochs,
        "base_lr": base_lr,
        "best_miou": best_miou,
        "miou_history": miou_history,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "val_metrics": val_metrics,
    }
    torch.save(checkpoint, output_path)


def load_model_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        checkpoint_epoch = checkpoint.get("epoch")
    else:
        model.load_state_dict(checkpoint)
        checkpoint_epoch = None

    return checkpoint_epoch


def resume_training_checkpoint(model, optimizer, scaler, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if not (isinstance(checkpoint, dict) and "model_state_dict" in checkpoint):
        raise ValueError(f"{checkpoint_path} is not a full training checkpoint.")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)

    return {
        "start_epoch": checkpoint.get("epoch", 0),
        "max_epochs": checkpoint.get("max_epochs"),
        "base_lr": checkpoint.get("base_lr"),
        "best_miou": checkpoint.get("best_miou", float("-inf")),
        "miou_history": checkpoint.get("miou_history", []),
        "val_metrics": checkpoint.get("val_metrics"),
    }


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
    amp_enabled=False,
    log_every=0,
):
    model.eval()
    total_loss = 0.0
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    device_type = torch.device(device).type

    for step, batch in enumerate(loader, start=1):
        image = batch["image"].to(device, non_blocking=True)
        points = batch["points"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(image, points)

            if logits.shape[-2:] != mask.shape[-2:]:
                logits = torch.nn.functional.interpolate(
                    logits,
                    size=mask.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

            loss = criterion(logits, mask)
        total_loss += loss.item()
        update_confusion_matrix(conf_mat, logits, mask, num_classes, ignore_index)
        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            print(f"[val] batch {step}/{len(loader)} loss={loss.item():.4f}", flush=True)

    metrics = compute_segmentation_metrics(conf_mat)
    metrics["loss"] = total_loss / len(loader)
    return metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Run validation only without training.")
    parser.add_argument(
        "--use-lidar",
        action="store_true",
        help="Enable the LiDAR branch and cross-modal fusion during training/evaluation.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a model weights file or full training checkpoint to load before evaluation.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Resume training from a full checkpoint created by this script.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="Write a numbered training checkpoint every N epochs.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for train and validation loaders.")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of DataLoader workers.")
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="How many batches each DataLoader worker prefetches ahead when num_workers > 0.",
    )
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep DataLoader workers alive across epochs when num_workers > 0.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Print batch-level progress every N steps. Set to 0 to disable per-batch logs.",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=1,
        help="Run full validation every N epochs instead of every epoch.",
    )
    parser.add_argument(
        "--train-max-samples",
        type=int,
        default=None,
        help="Cap the number of training images loaded from the train split.",
    )
    parser.add_argument(
        "--val-max-samples",
        type=int,
        default=None,
        help="Cap the number of validation images loaded from the val split.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Fraction of the training split to use, between 0 and 1.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=1.0,
        help="Fraction of the validation split to use, between 0 and 1.",
    )
    parser.add_argument(
        "--augmented-image-dir",
        type=str,
        default=None,
        help="Optional folder of pre-generated distorted RGB images, e.g. augmented_output.",
    )
    parser.add_argument(
        "--augmented-image-prob",
        type=float,
        default=0.0,
        help="Probability of replacing a train RGB image with a matching distorted image.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Number of micro-batches to accumulate before each optimizer step.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDA mixed precision to reduce memory usage during training and evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1")
    if args.log_every < 0:
        raise ValueError("--log-every must be >= 0")
    if args.save_every < 1:
        raise ValueError("--save-every must be >= 1")
    if args.val_every < 1:
        raise ValueError("--val-every must be >= 1")
    if args.eval_only and args.resume_from is not None:
        raise ValueError("--resume-from cannot be combined with --eval-only; use --checkpoint instead.")
    if not (0.0 <= args.augmented_image_prob <= 1.0):
        raise ValueError("--augmented-image-prob must be in the interval [0, 1].")

    amp_enabled = args.amp and device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    model = CMFFN(num_classes=NUM_CLASSES, use_lidar=args.use_lidar).to(device)

    train_dataset = KITTI360Dataset(
        split="train",
        max_samples=args.train_max_samples,
        sample_fraction=args.train_fraction,
        augmented_image_dir=args.augmented_image_dir,
        augmented_image_prob=args.augmented_image_prob,
    )
    val_dataset = KITTI360Dataset(
        split="val",
        max_samples=args.val_max_samples,
        sample_fraction=args.val_fraction,
    )

    print(
        f"Dataset sizes | train={len(train_dataset)} | val={len(val_dataset)}",
        flush=True,
    )

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": True,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = args.persistent_workers
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=6e-5,
        eps=1e-8,
        weight_decay=1e-2
    )

    # Start with CE since OHEM is not implemented yet
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    start_epoch = 0
    max_epochs = args.epochs
    base_lr = 6e-5
    best_miou = float("-inf")
    miou_history = []

    if args.checkpoint is not None:
        checkpoint_epoch = load_model_checkpoint(model, args.checkpoint, device)
        if checkpoint_epoch is None:
            print(f"Loaded model weights from {args.checkpoint}", flush=True)
        else:
            print(f"Loaded checkpoint from {args.checkpoint} at epoch {checkpoint_epoch}", flush=True)

    if args.resume_from is not None:
        resume_state = resume_training_checkpoint(
            model,
            optimizer,
            scaler,
            args.resume_from,
            device,
        )
        start_epoch = resume_state["start_epoch"]
        best_miou = resume_state["best_miou"]
        miou_history = resume_state["miou_history"]

        if resume_state["base_lr"] is not None:
            base_lr = resume_state["base_lr"]
        if resume_state["max_epochs"] is not None:
            max_epochs = max(args.epochs, resume_state["max_epochs"])

        print(
            f"Resumed training from {args.resume_from} at epoch {start_epoch} "
            f"with best_mIoU={best_miou:.4f}",
            flush=True,
        )

    if args.eval_only:
        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device,
            amp_enabled=amp_enabled,
            log_every=args.log_every,
        )
        final_plot_path = "per_class_iou_final.png"
        save_per_class_iou_plot(
            val_metrics["per_class_iou"],
            CLASS_NAMES,
            final_plot_path,
            title=f"Validation Per-Class IoU (mIoU = {val_metrics['mean_iou'] * 100:.2f}%)",
        )
        print(
            f"Evaluation summary | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"mIoU={val_metrics['mean_iou']:.4f} | "
            f"pixAcc={val_metrics['pixel_accuracy']:.4f} | "
            f"mAcc={val_metrics['mean_accuracy']:.4f} | "
            f"fwIoU={val_metrics['freq_weighted_iou']:.4f} | "
            f"plot={final_plot_path}"
        )
        return

    for epoch in range(start_epoch, max_epochs):
        print(f"Starting epoch {epoch+1}/{max_epochs} on {device}", flush=True)
        lr = poly_lr(base_lr, epoch, max_epochs, power=0.9, warmup_epochs=10)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler=scaler,
            amp_enabled=amp_enabled,
            grad_accum_steps=args.grad_accum_steps,
            log_every=args.log_every,
        )
        should_validate = ((epoch + 1) % args.val_every == 0) or ((epoch + 1) == max_epochs)
        val_metrics = None

        if should_validate:
            val_metrics = validate(
                model,
                val_loader,
                criterion,
                device,
                amp_enabled=amp_enabled,
                log_every=args.log_every,
            )
            miou_history.append(val_metrics["mean_iou"])

            print(
                f"Epoch {epoch+1:03d} | "
                f"lr={lr:.6e} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"mIoU={val_metrics['mean_iou']:.4f} | "
                f"pixAcc={val_metrics['pixel_accuracy']:.4f} | "
                f"mAcc={val_metrics['mean_accuracy']:.4f} | "
                f"fwIoU={val_metrics['freq_weighted_iou']:.4f}"
            )

            if val_metrics["mean_iou"] > best_miou:
                best_miou = val_metrics["mean_iou"]
                torch.save(model.state_dict(), "best_cmffn_kitti360.pth")
                save_training_checkpoint(
                    "best_cmffn_checkpoint.pth",
                    model,
                    optimizer,
                    scaler,
                    epoch + 1,
                    max_epochs,
                    base_lr,
                    best_miou,
                    miou_history,
                    val_metrics,
                )
        else:
            print(
                f"Epoch {epoch+1:03d} | "
                f"lr={lr:.6e} | "
                f"train_loss={train_loss:.4f} | "
                f"validation=skipped"
            )

        save_training_checkpoint(
            "latest_cmffn_checkpoint.pth",
            model,
            optimizer,
            scaler,
            epoch + 1,
            max_epochs,
            base_lr,
            best_miou,
            miou_history,
            val_metrics,
        )

        if (epoch + 1) % args.save_every == 0:
            save_training_checkpoint(
                f"cmffn_checkpoint_epoch_{epoch + 1:03d}.pth",
                model,
                optimizer,
                scaler,
                epoch + 1,
                max_epochs,
                base_lr,
                best_miou,
                miou_history,
                val_metrics,
            )

    final_metrics = validate(model, val_loader, criterion, device, amp_enabled=amp_enabled)
    final_plot_path = "per_class_iou_final.png"
    miou_curve_path = "miou_vs_epoch.png"
    save_per_class_iou_plot(
        final_metrics["per_class_iou"],
        CLASS_NAMES,
        final_plot_path,
        title=f"Final Per-Class IoU on Validation Set (mIoU = {final_metrics['mean_iou'] * 100:.2f}%)",
    )
    save_miou_curve(miou_history, miou_curve_path)
    print(
        f"Final validation summary | "
        f"val_loss={final_metrics['loss']:.4f} | "
        f"mIoU={final_metrics['mean_iou']:.4f} | "
        f"pixAcc={final_metrics['pixel_accuracy']:.4f} | "
        f"mAcc={final_metrics['mean_accuracy']:.4f} | "
        f"fwIoU={final_metrics['freq_weighted_iou']:.4f} | "
        f"plot={final_plot_path} | "
        f"curve={miou_curve_path}"
    )


if __name__ == "__main__":
    main()
