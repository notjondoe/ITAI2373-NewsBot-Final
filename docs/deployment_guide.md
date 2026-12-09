# NewsBot 2.0 — Deployment Guide

## Option A: Google Colab Execution (Recommended for Evaluation)
1. Open Google Colab and run:
   ```python
   !git clone [https://github.com/notjondoe/ITAI2373-NewsBot-Final.git](https://github.com/notjondoe/ITAI2373-NewsBot-Final.git)
   %cd ITAI2373-NewsBot-Final
   !pip install -q -r requirements.txt
   !python -m spacy download en_core_web_sm
