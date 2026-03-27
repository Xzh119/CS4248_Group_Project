"""
Train the DisentangledBART autoencoder.

Quick-start (sanity check with built-in sample data):
    python src/train.py

Full dataset:
    python src/train.py --data data/Sarcasm_Headlines_Dataset.json \
                        --max_steps 2000 --batch_size 16

Losses
------
  L = λ_rec · L_rec  +  λ_style · L_style  +  λ_adv · L_adv

  L_rec   : cross-entropy reconstruction (autoencoder)
  L_style : style classification from z_style  (should → high accuracy)
  L_adv   : adversarial classification from z_content via gradient reversal
             (accuracy should stay ≈ 50 % = style info removed from content)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# allow `python src/train.py` from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import SarcasmHeadlineDataset  # noqa: E402
from model import DisentangledBART       # noqa: E402


def shift_tokens_right(
    input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int
) -> torch.Tensor:
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    shifted.masked_fill_(shifted == -100, pad_token_id)
    return shifted


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DisentangledBART")
    p.add_argument("--data", type=str, default=None,
                   help="Path to NHDSD JSONL file (auto-detected if absent)")
    p.add_argument("--model_name", type=str, default="facebook/bart-base")
    p.add_argument("--content_dim", type=int, default=256)
    p.add_argument("--style_dim", type=int, default=128)
    p.add_argument("--num_prefix", type=int, default=16)
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--lambda_rec", type=float, default=1.0)
    p.add_argument("--lambda_style", type=float, default=0.5)
    p.add_argument("--lambda_adv", type=float, default=0.3)
    p.add_argument("--adv_warmup_frac", type=float, default=0.3,
                   help="fraction of training before adversarial loss reaches full strength")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_dir", type=str, default="checkpoints")
    return p.parse_args()


# ── main ──────────────────────────────────────────────────────────────────
def main() -> None:
    args = get_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[train] device = {device}")

    # ---- data ------------------------------------------------------------
    train_ds = SarcasmHeadlineDataset(
        args.data, args.model_name, args.max_length, split="train"
    )
    val_ds = SarcasmHeadlineDataset(
        args.data, args.model_name, args.max_length, split="val"
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True
    )
    print(
        f"[train] train={len(train_ds)}  val={len(val_ds)}  "
        f"batch_size={args.batch_size}"
    )

    # ---- model -----------------------------------------------------------
    print(f"[train] loading {args.model_name} …")
    model = DisentangledBART(
        model_name=args.model_name,
        content_dim=args.content_dim,
        style_dim=args.style_dim,
        num_prefix=args.num_prefix,
    ).to(device)

    pad_id = train_ds.tokenizer.pad_token_id
    dec_start_id = model.bart.config.decoder_start_token_id
    vocab_size = model.bart.config.vocab_size

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(
            1, args.max_steps - args.warmup_steps
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- training loop ---------------------------------------------------
    model.train()
    step = 0
    run_loss = {"rec": 0.0, "style": 0.0, "adv": 0.0, "total": 0.0}
    run_acc = {"style": 0.0, "adv": 0.0}
    t0 = time.time()
    print(f"[train] starting training for {args.max_steps} steps …\n")

    while step < args.max_steps:
        for batch in train_loader:
            if step >= args.max_steps:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            style_labels = batch["style_label"].to(device)

            decoder_input_ids = shift_tokens_right(
                input_ids, pad_id, dec_start_id
            )

            adv_alpha = min(
                1.0, step / max(1, args.adv_warmup_frac * args.max_steps)
            )

            outputs = model(
                input_ids, attention_mask, decoder_input_ids,
                adv_alpha=adv_alpha,
            )

            loss_rec = F.cross_entropy(
                outputs["logits"].view(-1, vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
            loss_style = F.cross_entropy(outputs["style_logits"], style_labels)
            loss_adv = F.cross_entropy(outputs["adv_logits"], style_labels)

            loss = (
                args.lambda_rec * loss_rec
                + args.lambda_style * loss_style
                + args.lambda_adv * loss_adv
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            # bookkeeping
            run_loss["rec"] += loss_rec.item()
            run_loss["style"] += loss_style.item()
            run_loss["adv"] += loss_adv.item()
            run_loss["total"] += loss.item()

            with torch.no_grad():
                s_acc = (
                    (outputs["style_logits"].argmax(-1) == style_labels)
                    .float()
                    .mean()
                    .item()
                )
                a_acc = (
                    (outputs["adv_logits"].argmax(-1) == style_labels)
                    .float()
                    .mean()
                    .item()
                )
            run_acc["style"] += s_acc
            run_acc["adv"] += a_acc

            step += 1

            if step % args.log_every == 0:
                n = args.log_every
                elapsed = time.time() - t0
                print(
                    f"step {step:>5d}/{args.max_steps}  "
                    f"loss {run_loss['total']/n:.4f}  "
                    f"(rec {run_loss['rec']/n:.4f}  "
                    f"sty {run_loss['style']/n:.4f}  "
                    f"adv {run_loss['adv']/n:.4f})  "
                    f"style_acc {run_acc['style']/n:.1%}  "
                    f"adv_acc {run_acc['adv']/n:.1%}  "
                    f"lr {scheduler.get_last_lr()[0]:.2e}  "
                    f"{elapsed:.0f}s"
                )
                run_loss = {k: 0.0 for k in run_loss}
                run_acc = {k: 0.0 for k in run_acc}

    # ---- save checkpoint -------------------------------------------------
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "disentangled_bart.pt")
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        },
        ckpt_path,
    )
    print(f"\n[train] checkpoint → {ckpt_path}")

    # ---- reconstruction demo (teacher-forced) ----------------------------
    print("\n═══ reconstruction demo (teacher-forced) ═══")
    model.eval()
    tok = train_ds.tokenizer
    demo_headlines = [
        "Government Announces New Education Reform Plan",
        "Area Man Confident He Could Fix Economy With One Simple Change",
    ]
    for headline in demo_headlines:
        enc = tok(
            headline,
            return_tensors="pt",
            max_length=args.max_length,
            padding="max_length",
            truncation=True,
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        dec_ids = shift_tokens_right(ids, pad_id, dec_start_id)
        with torch.no_grad():
            out = model(ids, mask, dec_ids)
            pred_ids = out["logits"].argmax(-1)
            style_pred = out["style_logits"].argmax(-1).item()
        decoded = tok.decode(pred_ids[0], skip_special_tokens=True)
        label_str = "sarcastic" if style_pred == 1 else "non-sarcastic"
        print(f"  IN :  {headline}")
        print(f"  OUT:  {decoded}")
        print(f"  STY:  {label_str}")
        print()

    # ---- style-swap demo (autoregressive) --------------------------------
    print("═══ style-swap demo (greedy decode) ═══")
    sarc_styles: list[torch.Tensor] = []
    for i in range(min(len(train_ds), 200)):
        item = train_ds[i]
        if item["style_label"].item() != 1:
            continue
        ids = item["input_ids"].unsqueeze(0).to(device)
        mask = item["attention_mask"].unsqueeze(0).to(device)
        with torch.no_grad():
            _, z_s = model.encode(ids, mask)
        sarc_styles.append(z_s)

    if not sarc_styles:
        print("  (no sarcastic samples found – skipping style-swap demo)")
        return

    sarc_centroid = torch.cat(sarc_styles).mean(0, keepdim=True)

    swap_headlines = [
        "Government Announces New Education Reform Plan",
        "Scientists Discover New Method To Reduce Carbon Emissions",
        "Economy Shows Signs Of Recovery After Long Downturn",
    ]
    for headline in swap_headlines:
        enc = tok(
            headline,
            return_tensors="pt",
            max_length=args.max_length,
            padding="max_length",
            truncation=True,
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            z_c, _ = model.encode(ids, mask)
            gen_ids = model.generate(z_c, sarc_centroid, max_length=args.max_length)
        decoded = tok.decode(gen_ids[0], skip_special_tokens=True)
        print(f"  IN (non-sarc) : {headline}")
        print(f"  OUT (→ sarc)  : {decoded}")
        print()


if __name__ == "__main__":
    main()
