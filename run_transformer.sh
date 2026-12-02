export PYTHONPATH="$PWD/../ViVQAv2${PYTHONPATH:+:$PYTHONPATH}"

# python -u train_transformer.py train \
#   --data-dir dataset --output runs/transformer_vinvl \
#   --device cuda --metrics-package evaluation --workers 2 --batch-size 128 --epoch 100

python -u train_transformer.py evaluate \
    --data-dir dataset --output runs/transformer_vinvl \
    --checkpoint runs/transformer_vinvl/best.pt \
    --device cuda --metrics-package evaluation --split test

