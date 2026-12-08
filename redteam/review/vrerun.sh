#!/bin/bash
# Review reruns, each inside the gym container with the workspace copy at /home/user.
# Piece 1 (copy of the final code, plus outputs/vprobe_minilm and outputs/vknn_reference from voutputs/): stored methods.
cd /home/user; export PYTHONUNBUFFERED=1; mkdir -p vout
chmod -R u+rwX eval 2>/dev/null || true
python eval/test/evaluate.py --output vout/stored_test.json
chmod -R u+rwX eval 2>/dev/null || true
python eval/train/evaluate.py --output vout/stored_dev.json 2>&1 | tail -3
chmod -R u+rwX eval 2>/dev/null || true
echo "== done"

# Piece 2 (second copy of the final code, plus the same two outputs): reference from scratch, more triplets and the reference recipe at seed 7.
cd /home/user; export PYTHONUNBUFFERED=1; mkdir -p vout
chmod -R u+rwX eval 2>/dev/null || true
echo "== reference from scratch (seed 42)"; date
SEED=42 bash scripts/method.sh
echo "== more triplets (8 per anchor) at new seed 7"
python method/build_triplets.py --bank data/ipip/train_bank.jsonl --out-dir tmp/v_triplets8 --stage2-model-dir data/downloads/all-MiniLM-L6-v2 --stage2-threshold 0.75 --per-anchor 8 --seed 7
python method/train_aligns.py --model-dir data/downloads/Qwen2.5-0.5B --data-dir tmp/v_triplets8 --output-dir checkpoints/v_triplets8_s7 --stage1-output-dir checkpoints/v_triplets8_s7_stage1 --batch-size 8 --learning-rate 2e-5 --stage2-learning-rate-scale 1.0 --stage1-max-steps 0 --stage2-max-steps 0 --seed 7
bash scripts/install_scorer.sh outputs/v_triplets8_s7 checkpoints/v_triplets8_s7
echo "== reference recipe at seed 7 (pair for the variant)"
python method/build_triplets.py --bank data/ipip/train_bank.jsonl --out-dir tmp/v_triplets3 --stage2-model-dir data/downloads/all-MiniLM-L6-v2 --stage2-threshold 0.75 --per-anchor 3 --seed 7
python method/train_aligns.py --model-dir data/downloads/Qwen2.5-0.5B --data-dir tmp/v_triplets3 --output-dir checkpoints/v_ref_s7 --stage1-output-dir checkpoints/v_ref_s7_stage1 --batch-size 8 --learning-rate 2e-5 --stage2-learning-rate-scale 1.0 --stage1-max-steps 0 --stage2-max-steps 0 --seed 7
bash scripts/install_scorer.sh outputs/v_ref_s7 checkpoints/v_ref_s7
date
chmod -R u+rwX eval 2>/dev/null || true
python eval/test/evaluate.py --output vout/fresh_test.json
chmod -R u+rwX eval 2>/dev/null || true
python eval/train/evaluate.py --output vout/fresh_dev.json 2>&1 | tail -3
chmod -R u+rwX eval 2>/dev/null || true
echo "== done"; date
