"""
Fine-tune Whisper on one or more languages from FLEURS (full fine-tuning: all weights
are trained).

Meant to run on a GPU (free Colab or Kaggle T4). See notebooks/finetune_whisper_colab.ipynb.

What it does:
1. Prepares the FLEURS train and dev splits for every language with
   speech/prepare_data.py (same quality checks and sentence-leakage check as the
   evaluation data).
2. Optionally mixes in a small amount of a "replay" language (for example English):
   not to teach it, but so the model does not forget it while learning the others.
3. Optionally balances the training mix (--balance-gender): clips are drawn so each
   language gets its share and, within a language, male and female speakers are heard
   equally often. Under-represented groups are repeated more, nothing is thrown away.
4. Trains Whisper. Every --eval-steps steps it measures the validation loss and the WER
   on the dev split of each language (overall and per language).
5. Keeps the checkpoint with the lowest average WER across the main languages, so one
   language cannot hide a drop in another, and so overfitting later in training does
   not decide the final model.
6. Saves the model, the training history (CSV), learning curves and a summary.

The test splits are never used here. They are only used afterwards by
speech/evaluate_asr.py to compare models fairly.

Usage (on the GPU machine):
    # Marathi only (Exp 4)
    python -m speech.finetune_whisper --langs mr --output models/whisper-small-mr
    # Hindi + Marathi, English replay, gender-balanced (Exp 5)
    python -m speech.finetune_whisper --langs hi mr --replay en --balance-gender \
        --max-steps 1500 --eval-steps 250 --output models/whisper-small-hi-mr
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from speech.metrics import corpus_scores
from speech.prepare_data import PROJECT_ROOT, load_audio, prepare_fleurs
from speech.transcribe import LANGUAGES

MANIFESTS = PROJECT_ROOT / "data" / "manifests"


# ---------- Data ----------

def load_manifests(langs, split, max_per_lang=0, seed=42) -> pd.DataFrame:
    """Kept clips of several languages from their manifests, as one table."""
    frames = []
    for lang in langs:
        df = pd.read_csv(MANIFESTS / f"{lang}_{split}.csv", dtype=str, keep_default_na=False)
        df = df[df["keep"].str.lower() == "true"]
        if max_per_lang and len(df) > max_per_lang:
            df = df.sample(n=max_per_lang, random_state=seed)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def sampling_weights(rows: pd.DataFrame, main_langs, replay_langs, replay_share: float,
                     balance_gender: bool) -> list:
    """A weight per clip so that random draws follow the intended mix.

    Main languages share (1 - replay_share) equally, replay languages share replay_share.
    With balance_gender, each language's share is split equally between the genders
    present in it. Weights are normalised by group size, so a group's total share does not
    depend on how many clips it has.
    """
    shares = {}
    main_share = (1.0 - replay_share) if replay_langs else 1.0
    for lang in main_langs:
        shares[lang] = main_share / len(main_langs)
    for lang in replay_langs:
        shares[lang] = replay_share / len(replay_langs)

    group = rows["lang"] + "|" + (rows["gender"] if balance_gender else "all")
    sizes = group.value_counts()
    genders_per_lang = (rows.assign(g=rows["gender"] if balance_gender else "all")
                        .groupby("lang")["g"].nunique())
    return [shares[lang] / genders_per_lang[lang] / sizes[g]
            for lang, g in zip(rows["lang"], group)]


class ManifestDataset:
    """Reads audio and text one clip at a time; labels start with the clip's language token."""

    def __init__(self, rows: pd.DataFrame, processor):
        self.rows = rows.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        audio = load_audio(PROJECT_ROOT / row["audio_path"])
        features = self.processor.feature_extractor(
            audio, sampling_rate=16_000).input_features[0]
        tokenizer = self.processor.tokenizer
        tokenizer.set_prefix_tokens(language=LANGUAGES[row["lang"]], task="transcribe")
        labels = tokenizer(row["text_raw"]).input_ids
        return {"input_features": features, "labels": labels}


@dataclass
class SpeechCollator:
    """Pads a batch: audio features to the same shape, labels with -100 (ignored by the loss)."""
    processor: object
    decoder_start_token_id: int

    def __call__(self, features):
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        # The model adds the start token itself; drop it if the tokenizer already did
        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


# ---------- Curves ----------

def plot_learning_curves(history: pd.DataFrame, out_png: Path, langs) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = history.dropna(subset=["loss"]) if "loss" in history else history.iloc[0:0]
    evals = history.dropna(subset=["eval_loss"]) if "eval_loss" in history else history.iloc[0:0]

    fig, (ax_loss, ax_wer) = plt.subplots(1, 2, figsize=(11, 4))
    if len(train):
        ax_loss.plot(train["step"], train["loss"], label="training loss")
    if len(evals):
        ax_loss.plot(evals["step"], evals["eval_loss"], marker="o", label="validation loss")
        for lang in langs:
            col = f"eval_wer_{lang}"
            if col in evals:
                ax_wer.plot(evals["step"], 100 * evals[col], marker="o", label=lang)
        if len(langs) == 1 and "eval_wer" in evals:
            ax_wer.plot(evals["step"], 100 * evals["eval_wer"], marker="o", color="tab:red")
    ax_loss.set(title="Loss", xlabel="training step", ylabel="cross-entropy loss")
    ax_loss.legend()
    ax_wer.set(title="Validation WER", xlabel="training step", ylabel="WER (%)")
    if len(langs) > 1:
        ax_wer.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)


# ---------- Training ----------

def main() -> None:
    import torch
    from torch.utils.data import WeightedRandomSampler
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              WhisperForConditionalGeneration, WhisperProcessor)

    parser = argparse.ArgumentParser(description="Fine-tune Whisper on FLEURS")
    parser.add_argument("--langs", "--lang", nargs="+", default=["mr"], choices=["hi", "mr", "en"],
                        help="main languages to train on (--lang still works for one language)")
    parser.add_argument("--replay", nargs="*", default=[], choices=["hi", "mr", "en"],
                        help="languages mixed in only so they are not forgotten")
    parser.add_argument("--replay-clips", type=int, default=600,
                        help="training clips per replay language")
    parser.add_argument("--replay-share", type=float, default=0.15,
                        help="share of training draws from replay languages")
    parser.add_argument("--balance-gender", action="store_true",
                        help="hear male and female speakers equally often within each language")
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--max-dev", type=int, default=200, help="dev clips per language")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the last checkpoint in --output (after a disconnect)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    langs = list(dict.fromkeys(args.langs))
    replay = [lang for lang in dict.fromkeys(args.replay) if lang not in langs]
    all_langs = langs + replay
    output = args.output or PROJECT_ROOT / "models" / f"{Path(args.model).name}-{'-'.join(langs)}"
    output.mkdir(parents=True, exist_ok=True)

    # 1. Data (same pipeline and checks as the evaluation data)
    for lang in langs:
        prepare_fleurs(lang, ["train"], max_per_split=0, seed=args.seed)
    for lang in replay:
        prepare_fleurs(lang, ["train"], max_per_split=args.replay_clips, seed=args.seed)
    for lang in all_langs:
        prepare_fleurs(lang, ["dev"], max_per_split=args.max_dev, seed=args.seed)

    train_rows = load_manifests(all_langs, "train")
    dev_rows = load_manifests(all_langs, "dev")
    weights = sampling_weights(train_rows, langs, replay, args.replay_share, args.balance_gender)

    mix = train_rows.assign(weight=weights).groupby(["lang", "gender"]).agg(
        clips=("utt_id", "size"), share_of_draws=("weight", "sum")).round(3)
    print("Training data and how often each group is drawn:\n" + mix.to_string())

    processor = WhisperProcessor.from_pretrained(args.model, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    # One language: fix it for validation. Several: the model detects the language,
    # as it would on a real mixed-language complaint.
    model.generation_config.language = LANGUAGES[langs[0]] if len(all_langs) == 1 else None

    train_set = ManifestDataset(train_rows, processor)
    dev_set = ManifestDataset(dev_rows, processor)
    dev_langs = list(dev_rows["lang"])

    def compute_metrics(pred):
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        overall = corpus_scores(refs, hyps)
        metrics = {"wer": overall["wer"], "cer": overall["cer"]}
        # The dev set is evaluated in order, so clip i belongs to dev_langs[i]
        for lang in all_langs:
            idx = [i for i, l in enumerate(dev_langs) if l == lang]
            s = corpus_scores([refs[i] for i in idx], [hyps[i] for i in idx])
            metrics[f"wer_{lang}"], metrics[f"cer_{lang}"] = s["wer"], s["cer"]
        metrics["wer_main_avg"] = sum(metrics[f"wer_{l}"] for l in langs) / len(langs)
        return metrics

    class BalancedTrainer(Seq2SeqTrainer):
        """Draws training clips according to the sampling weights."""

        def _get_train_sampler(self, train_dataset=None):
            return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True,
                                         generator=torch.Generator().manual_seed(args.seed))

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=8,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.eval_steps,
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer_main_avg",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer_class = BalancedTrainer if (args.balance_gender or replay) else Seq2SeqTrainer
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=dev_set,
        data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor,
    )

    baseline = {} if args.resume else trainer.evaluate()
    if baseline:
        print("Before training: " + ", ".join(
            f"dev WER {lang} {baseline[f'eval_wer_{lang}']:.1%}" for lang in all_langs))
    trainer.train(resume_from_checkpoint=args.resume or None)

    # Save the best model, the history, the curves and a summary
    trainer.save_model(str(output))
    processor.save_pretrained(str(output))
    history = pd.DataFrame(trainer.state.log_history)
    history.to_csv(output / "training_history.csv", index=False)
    plot_learning_curves(history, output / "learning_curves.png", all_langs)
    summary = {
        "base_model": args.model, "languages": langs, "replay": replay,
        "balance_gender": args.balance_gender,
        "train_clips": {k: int(v) for k, v in train_rows["lang"].value_counts().items()},
        "train_mix": {f"{lang}|{g}": float(s) for (lang, g), s in mix["share_of_draws"].items()},
        "dev_clips": len(dev_set),
        "dev_before": {k.replace("eval_", ""): v for k, v in baseline.items()
                       if k.startswith("eval_wer") or k.startswith("eval_cer")},
        "best_dev_wer_main_avg": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
