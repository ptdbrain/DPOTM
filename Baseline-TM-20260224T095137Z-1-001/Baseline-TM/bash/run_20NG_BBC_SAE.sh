#!/bin/bash
for k in 20 50 100; do
  python main.py --model SAE_NTM --dataset 20NG --num_topics $k --hidden_dim_1 200 --epochs 200
done

for k in 20 50 100; do
  python main.py --model SAE_NTM --dataset BBC_new --num_topics $k --hidden_dim_1 200 --epochs 200
done