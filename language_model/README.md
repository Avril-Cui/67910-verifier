# Recursive language-model experiments

- [TinyStories: ~9M GPT from random initialization](tinystory/README.md) is the active pilot: 40% fresh reference stories, 60% recursive stories, eight updates, fixed KL coefficient 0.5, and one paired seed. It includes fresh-only reset, real-only continual, cumulative-real, and frozen generation-0 references.
- [WikiText: pretrained OPT-125M](wiki_text/README.md) contains the previous implementation, configurations, and Engaging helpers. Its direct Python sources are preserved byte for byte, so saved training signatures remain valid after the move. Small compatibility entry points at this folder's root preserve the old Python module names. Pass configuration paths under `language_model/wiki_text/` explicitly.

The completed WikiText figure remains in `reports/language_model_12gen_final.png`; its numerical results are in `reports/language_model_overnight12_summary.json`. Remote frozen workflow snapshots remain at their existing Engaging paths.

No TinyStories model weights are downloaded. A tokenizer is fitted on a separate, disclosed reference subset; all transformer parameters start randomly. Preparation downloads only the TinyStories dataset. See the TinyStories README for the exact setup and copy/paste Engaging commands.
