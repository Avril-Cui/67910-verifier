# Language-model experiments

[TinyStories: ~9M-parameter GPT](tinystory_v2/README.md): the learning-curve sweep, the from-scratch recursion runs
(KL anchor with constant and growing strength, copy-loss controls, baselines) and the warm-start runs with matched
dropout masks. Everything runs on MIT Engaging through `tinystory_v2/engaging/from_mac.sh`.

Earlier language-model code (OPT-125M on WikiText-103, the first TinyStories version) was removed in the cleanup and is
in the git tag `pre-cleanup`.
