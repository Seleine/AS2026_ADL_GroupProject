# set_stage(stage) prepares the model for one phase of training and returns an optimiser to match. It is called once at the start of each stage (at epoch 1 and again at epoch 6).
# It freezes the whole encoder, so every call starts from a clean state.
# It decides which extra layers become trainable (only in stage 2).
# It builds an AdamW optimiser whose parameter groups match the layers that are meant to train, each with its own learning rate.
# The result is a progressive schedule.


import json
import torch
import pandas as pd
import time


from set_seed import seed_all
from loader import loader
from build_unet import build_model
from environment import DEVICE, USE_AMP


from config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    WEIGHTS_DIR,
    RUNS_ROOT,
    COUNTS,
    MEAN,
    STD,
    SEED,
    BATCH,
    WORKERS,
    IGNORE_INDEX,
    STAGE1_EPOCHS,
    STAGE2_EPOCHS,
    PATIENCE,
    WEIGHT_DECAY,
    TRAINING_RUNS,
    FINAL_RUN,
    FINAL_MODEL,
    RETRAIN,
)


def set_stage(
    model, stage, settings
):  # Called at start of each stage. Sets which layers are trainable and returns fresh optimiser.
    """Freeze or unfreeze layers for the given stage and return a new optimiser.

    Stage 1 trains the decoder and head only. Stage 2 also unfreezes the encoder's
    layer3 and layer4, using a lower learning rate.
    """
    model.encoder.requires_grad_(False)  # Every parameter of the encoder is frozen.
    # First if statement controls which layers are allowed to learn. Unfreezing lets gradients be computed.
    if (
        stage == 2
    ):  # Layer 3 and 4 (deepest ResNet blocks) are unfrozen (requires_grad_(True)).
        # The earlier layers (conv1, layer1, layer2) stay frozen, because they detect generic features such as edges and textures that transfer well.
        for block in settings["unfreeze"]:
            getattr(model.encoder, block).requires_grad_(True)
    # Parameter groups for the optimiser, each with its own learning rate.
    # Decoder and head are always trainable: the head is new and the decoder has to adapt to the new task.
    groups = [
        {
            "params": list(model.decoder.parameters())
            + list(model.segmentation_head.parameters()),
            "lr": settings["decoder_lr"],
        }
    ]
    # Unfrozen encoder parameters get the smaller learning rate, so the pretrained weights change gently.
    encoder_params = [v for v in model.encoder.parameters() if v.requires_grad]
    if encoder_params:  # empty in stage 1, and in stage 2 if nothing is unfrozen
        groups.append({"params": encoder_params, "lr": settings["encoder_lr"]})

    # weight_decay applies a small penalty on large weights, which helps against overfitting (all groups).
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def pass_epoch(
    DEVICE,
    USE_AMP,
    model,
    ds,
    epoch,
    stage,
    settings,
    ablation=False,
    bands=None,
    opt=None,
    scaler=None,
):  # opt and scaler = None for validation
    """Run one epoch / pass over a dataset, training (forward, loss, backward, update) if an optimiser is given.
        Without optimiser, evaluation.

    Returns:
        dict: Loss, IoU for both classes, accuracy, and confusion matrix counts.
    """

    ### Setup ###
    training = opt is not None  # True, when optimiser is passed
    model.train(
        training
    )  # If True, switches layers such as BatchNorm and Dropout to training behaviour. If False, same as model.eval()
    if training:
        model.encoder.eval()  # keep BatchNorm statistics of the encoder fixed
        # During training the encoder is switched back to eval(), so its BatchNorm layers keep their pretrained running statistics instead
        # of updating them. In stage 2 only layer3 and layer4 are put back into training mode, matching the layers that are unfrozen.
        # During validation none of this runs, because everything is already in eval mode.
        if stage == 2:
            for block in settings["unfreeze"]:
                getattr(model.encoder, block).train()

    ### Accumulators ###
    total = torch.zeros(
        (), device=DEVICE, dtype=torch.float64
    )  # running sum of loss multiplied by pixel count
    pixels = 0  # counts the valid pixels seen so far
    cm = torch.zeros(
        4, device=DEVICE, dtype=torch.int64
    )  # confusion matrix counts: tn, fp, fn, tp

    ### Batch Loop ###
    with torch.set_grad_enabled(training):  # gradients tracked only when training
        for x, y in loader(
            ds, epoch, training
        ):  # DataLoader and shuffled training data
            # x is a batch of images (batch, 5, 512, 512)
            # y is a batch of masks (batch, 512, 512)
            if not ablation:
                x = x.to(DEVICE, non_blocking=True)  # To GPU, when possible.
            else:
                x = x[:, bands].to(
                    DEVICE, non_blocking=True
                )  # keep only this variant's bands, e.g. R, G, B
            y = y.to(DEVICE, non_blocking=True)
            valid = y != IGNORE_INDEX  # False, when mask is 255
            count = int(
                valid.sum().item()
            )  # number of valid pixels, with other value than 255
            if not count:  # happens, if all pixels in batch have the value 255
                continue
            if training:
                opt.zero_grad(
                    set_to_none=True
                )  # Left over gradients from previous batches are cleared

            ### Forward Pass ###
            with torch.autocast(
                DEVICE.type, dtype=torch.float16, enabled=USE_AMP
            ):  # Forward pass
                logits = model(x)  # (batch, 2, 512, 512): two raw scores per pixel
                loss = torch.nn.functional.cross_entropy(  # CE compares logits to the mask and averages over valid pixels
                    logits,
                    y,
                    ignore_index=IGNORE_INDEX,  # Shape logits: (batch, 2, 512, 512), two raw scores per pixel
                    # 255 is ignored
                )
            if not torch.isfinite(
                loss
            ):  # Stops, if loss is NaN or inf (training has diverged).
                raise RuntimeError("Nonfinite loss")

            ### Learning Steps ###
            if training:
                scaler.scale(
                    loss
                ).backward()  # Multiplies loss by large factor and computes gradients.
                scaler.step(
                    opt
                )  # Unscales gradients and updates weights, skipping step if they contain NaN or inf.
                scaler.update()  # Adjusts scale factor for next batch.
            total += (
                loss.detach().double() * count
            )  # Cuts value from gradient graph. Multiplying by count turns the batch's average loss into a sum,
            # so batches with more valid pixels weigh more.
            pixels += count  # At the end, total / pixels is a true per-pixel average.

            ### Update Confusion Matrix ###
            # logits.argmax(1) gives the predicted class (0 or 1) for each pixel.
            # y[valid] and the prediction are filtered to valid pixels only.
            # 2 * true + predicted encodes each pixel as 0, 1, 2, or 3: 0 is true 0 predicted 0 (TN), 1 is true 0 predicted 1
            # (FP), 2 is true 1 predicted 0 (FN), and 3 is true 1 predicted 1 (TP).
            # bincount counts how often each code occurs, and the result is added to cm.
            with torch.no_grad():
                cm += torch.bincount(
                    2 * y[valid] + logits.detach().argmax(1)[valid], minlength=4
                )

    ### Results ###
    assert pixels > 0  # Checks that at least one valid pixel was seen.
    tn, fp, fn, tp = cm.cpu().tolist()  #  Moves the counts to integers.
    return dict(
        # loss is the per-pixel average loss over the epoch.
        # iou_impervious is the intersection over union for class 1: TP / (TP + FP + FN). It is the metric your loop uses to pick the best model.
        # iou_other is the same for class 0.
        # accuracy is the share of correctly classified valid pixels.
        # max(1, ...) avoids division by zero.
        # The raw counts are returned too, so you can compute other metrics later, such as precision and recall.
        loss=float(total.item() / pixels),  # per-pixel average loss over the epoch
        iou_impervious=tp
        / max(1, tp + fp + fn),  # TP / (TP + FP + FN); used to select the best model
        iou_other=tn / max(1, tn + fp + fn),
        accuracy=(tn + tp) / pixels,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def train_run(USE_AMP, run_name, settings, train, val):
    """Train one run (both stages) and return its summary. Finished runs are skipped unless RETRAIN."""
    run_dir = RUNS_ROOT / run_name
    print("Writing to:", run_dir.resolve(), flush=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists() and not RETRAIN:
        print(
            f"Run '{run_name}' already finished, skipped (set RETRAIN = True to train again)"
        )
        return json.loads(summary_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Run '{run_name}': {settings}")

    # Same seed for every run: same head initialisation and data order, so runs differ only by their settings
    seed_all(SEED)
    model = build_model()

    best = -1.0  # best validation IoU so far; -1 so the first epoch always counts as an improvement
    best_epoch = 0
    stale = 0  # epochs without improvement in stage 2, for early stopping
    stage = 0  # matches neither 1 nor 2, so the loop calls set_stage at epoch 1
    history = []
    start = time.perf_counter()

    for epoch in range(
        1, STAGE1_EPOCHS + STAGE2_EPOCHS + 1
    ):  # Loops from epoch 1 to 20 (5 + 15).
        next_stage = (
            1 if epoch <= STAGE1_EPOCHS else 2
        )  # Epochs 1 to 5 belong to stage 1, and all later epochs to stage 2.
        if next_stage != stage:  # runs only, when stage changes
            stage = next_stage  # updates stage
            opt = set_stage(
                model, stage, settings
            )  # freezes or unfreezes layers and builds a fresh optimiser via set_stage
            scaler = torch.amp.GradScaler(
                "cuda", enabled=USE_AMP
            )  # creates a new GradScaler
            stale = 0  # resets the early-stopping counter

        ### Seeding and Timing ###
        # Re-seeds the random generators with a value that is different for each epoch but reproducible.
        # This controls the random augmentations (rotations and flips) in the main process.
        # t stores the start time, to measure how long the epoch takes. --> maybe t not needed?
        seed_all(SEED + epoch)
        t = time.perf_counter()

        ### Training and Validation ###
        # The first call trains, because an optimiser is passed.
        # The second call only evaluates, because opt and scaler default to None.
        # Each returns a dictionary of metrics.
        tr = pass_epoch(
            DEVICE,
            USE_AMP,
            model,
            train,
            epoch,
            stage,
            settings,
            opt=opt,
            scaler=scaler,
        )  # optimiser passed -> trains
        va = pass_epoch(DEVICE, USE_AMP, model, val, epoch, stage, settings)

        ### Tracking the Best Model ###
        # True if the validation IoU for the impervious class beats the best so far.
        improved = va["iou_impervious"] > best
        # On improvement, it updates the best score, records the epoch, resets the stale counter, and saves the weights.
        # The file is overwritten each time, so best_model.pth always holds the best epoch.
        if improved:
            best = va["iou_impervious"]
            best_epoch = epoch
            stale = 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "settings": settings},
                run_dir / "best_model.pth",
            )
        # If there was no improvement, the stale counter goes up, but only in stage 2.
        # In stage 1 the model is still adapting the head, so early stopping is not applied there
        elif stage == 2:
            stale += 1

        ### Logging ###
        # Builds one row for this epoch.
        row = dict(
            epoch=epoch,
            stage=stage,
            seconds=time.perf_counter() - t,
            **{"train_" + k: v for k, v in tr.items()},
            **{"val_" + k: v for k, v in va.items()},
        )
        # Adds the row to the list and rewrites the whole CSV after every epoch.
        history.append(row)
        pd.DataFrame(history).to_csv(
            run_dir / "training_history.csv", index=False
        )  # rewritten every epoch
        torch.save(
            {"model": model.state_dict(), "epoch": epoch, "settings": settings},
            run_dir / "last_model.pth",
        )  # save last epoch's weights.
        # Prints a one-line summary.
        print(
            f"Epoch {epoch:02d} stage {stage}: train loss {tr['loss']:.4f}, val loss {va['loss']:.4f}, "
            f"val impervious IoU {va['iou_impervious']:.4f}, best {best:.4f} (epoch {best_epoch}), "
            f"{row['seconds']:.1f}s",
            flush=True,
        )
        # If stage 2 has gone PATIENCE (5) epochs in a row without beating the best IoU, the loop ends before epoch 20.
        # The best weights have already been saved, so nothing is lost.
        if stage == 2 and stale >= PATIENCE:
            print("Early stopping")
            break

    summary = dict(
        run=run_name,
        settings=settings,
        best_epoch=best_epoch,
        best_val_iou_impervious=best,
        epochs_trained=len(history),
        early_stopped=len(history) < STAGE1_EPOCHS + STAGE2_EPOCHS,
        minutes=(time.perf_counter() - start) / 60,
    )
    summary_path.write_text(
        json.dumps(summary, indent=2)
    )  # written last: marks the run as finished

    del model, opt, scaler
    torch.cuda.empty_cache()  # free GPU memory before the next run
    return summary
