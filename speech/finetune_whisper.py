"""
Fine-tune Whisper on one language from FLEURS (full fine-tuning: all weights are trained).

Meant to run on a GPU (free Colab or Kaggle T4). See notebooks/finetune_whisper_colab.ipynb.

What it does:
1. Prepares the FLEURS train and dev splits with speech/prepare_data.py (same quality
   checks and sentence-leakage check as the evaluation data).
2. Trains Whisper on the train split. Every --eval-steps steps it measures the
   validation loss and the WER on the dev split.
3. Keeps the checkpoint with the lowest dev WER (so overfitting later in training
   does not decide the final model).
4. Saves the model, the full training history (CSV) and a learning-curve plot.

The test split is never used here. It is only used afterwards by
speech/evaluate_asr.py to compare the base and fine-tuned models fairly.

Usage (on the GPU machine):
    python -m speech.finetune_whisper --lang mr --output models/whisper-small-mr
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from speech.metrics import corpus_scores
from speech.prepare_data import PROJECT_ROOT, load_audio, prepare_fleurs
from speech.transcribe import LANGUAGES


class ManifestDataset:
    """Reads audio and text from a manifest CSV, one clip at a time."""

    def __init__(self, manifest: Path, processor):
        df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        self.rows = df[df["keep"].str.lower() == "true"].reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        audio = load_audio(PROJECT_ROOT / row["audio_path"])
        features = self.processor.feature_extractor(
            audio, sampling_rate=16_000).input_features[0]
        labels = self.processor.tokenizer(row["text_raw"]).input_ids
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


def plot_learning_curves(history: pd.DataFrame, out_png: Path) -> None:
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
        ax_wer.plot(evals["step"], 100 * evals["eval_wer"], marker="o", color="tab:red")
    ax_loss.set(title="Loss", xlabel="training step", ylabel="cross-entropy loss")
    ax_loss.legend()
    ax_wer.set(title="Validation WER", xlabel="training step", ylabel="WER (%)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)


def main() -> None:
    import torch
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              WhisperForConditionalGeneration, WhisperProcessor)

    parser = argparse.ArgumentParser(description="Fine-tune Whisper on FLEURS")
    parser.add_argument("--lang", default="mr", choices=["hi", "mr"])
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--max-dev", type=int, default=200, help="dev clips used for evaluation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = args.output or PROJECT_ROOT / "models" / f"{Path(args.model).name}-{args.lang}"
    output.mkdir(parents=True, exist_ok=True)
    language = LANGUAGES[args.lang]

    # 1. Data (same pipeline and checks as the evaluation data)
    prepare_fleurs(args.lang, ["train"], max_per_split=0, seed=args.seed)
    prepare_fleurs(args.lang, ["dev"], max_per_split=args.max_dev, seed=args.seed)
    manifests = PROJECT_ROOT / "data" / "manifests"

    processor = WhisperProcessor.from_pretrained(args.model, language=language, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    train_set = ManifestDataset(manifests / f"{args.lang}_train.csv", processor)
    dev_set = ManifestDataset(manifests / f"{args.lang}_dev.csv", processor)
    print(f"Training clips: {len(train_set)}  |  validation clips: {len(dev_set)}")

    def compute_metrics(pred):
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        scores = corpus_scores(refs, hyps)
        return {"wer": scores["wer"], "cer": scores["cer"]}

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
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=dev_set,
        data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor,
    )

    baseline = trainer.evaluate()
    print(f"Before training: dev WER {baseline['eval_wer']:.1%}")
    trainer.train()

    # 4. Save the best model, the history and the curves
    trainer.save_model(str(output))
    processor.save_pretrained(str(output))
    history = pd.DataFrame(trainer.state.log_history)
    history.to_csv(output / "training_history.csv", index=False)
    plot_learning_curves(history, output / "learning_curves.png")
    summary = {
        "base_model": args.model, "language": args.lang,
        "train_clips": len(train_set), "dev_clips": len(dev_set),
        "dev_wer_before": baseline["eval_wer"],
        "best_dev_wer": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
