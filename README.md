# NLP HW3

Please find the homework assignment instructions [here](https://docs.google.com/document/d/1K8s_Ecms0cIqRO1PKPFs2bfFVFfZpc1nFoEhtxRlCaM/edit?tab=t.eia9bivtc3n8).

## Part 1
* English tokenizer’s output for the first 10 sentences of test.en.txt: 
```bash
01: [0, 29, 92, 82, 83, 384, 256, 4598, 96, 465, 14, 1]
02: [0, 29, 6127, 9188, 100, 352, 88, 4637, 263, 343, 82, 229 front, 103, 56, 167, 806, 14, 1]
03: [0, 29, 174, 82, 1952, 518, 6108, 56, 695, 108 with, 56 a, 229 front, 845 kick, 14, 1]
04: [0, 906, 158, 155, 1189, 1395, 95, 1526, 156, 82 in, 93 the, 297, 12, 108 with, 297, 2493, 496 snowmobile, 82 in, 93 the, 414, 14, 1]
05: [0, 354, 119, 1683, 93, 1274, 103, 56, 902, 14, 1]
06: [0, 29, 92, 82, 638, 885, 692, 2591, 56, 213, 103, 133, 155, 598, 1196, 95, 829, 204, 363, 56, 126, 338, 82, 56, 2860, 584, 148, 3145, 14, 1]
07: [0, 29, 213, 103, 158, 204, 82, 229, 103, 83, 8881, 14, 1]
08: [0, 29, 175, 82, 56, 153, 518, 100, 1627, 109, 6146, 782, 218, 96, 1155, 1726, 12, 183, 93, 3091, 82, 93, 190, 518, 100, 1627, 109, 710, 498, 14, 1]
09: [0, 29, 515, 1177, 88, 56, 330, 14, 1]
10: [0, 29, 92, 82, 56, 879, 100, 196, 82, 56, 540, 95, 235, 3667, 14, 1]
```
* Free response: 

The token output in each sentence always starts with 0 (<BOS>) and end with 1 (<EOS>). The period punctuation is treated separately instead of merging it with the previous word (. --> 14)Some werid things happened in the output are that the number of tokens (ignoring <BOS> and <EOS>) maybe larger than the number of words in the sentence, which means some words are split into multiple tokens. For example, for the fourth sentence, "snowmobiles" is split into "snow" "mobi" "les". This split seems to align with words/morphemes since a lot of words have "mobi" and les" in it, and the snow is a frequent "root of word" in English.

## Part 3
```bash
Epoch 1:  17%|█▋        | 5006/29000 [01:29<06:57, 57.45it/s]Train Loss:  4.221982718704137
Epoch 1:  34%|███▍      | 10005/29000 [02:54<05:06, 62.06it/s]Train Loss:  3.9797622026871102
Epoch 1:  52%|█████▏    | 15007/29000 [04:18<04:30, 51.82it/s]Train Loss:  3.8545019457384706
Epoch 1:  69%|██████▉   | 20007/29000 [05:42<02:22, 63.04it/s]Train Loss:  3.7813234867059813
Epoch 1:  86%|████████▌ | 25007/29000 [07:06<01:00, 66.37it/s]Train Loss:  3.729258903015419
Epoch 1: 100%|██████████| 29000/29000 [08:07<00:00, 59.48it/s]
Epoch 1 Train Loss: 3.6967
Epoch 2:  17%|█▋        | 5006/29000 [01:16<06:48, 58.74it/s]Train Loss:  3.188690873301
Epoch 2:  35%|███▍      | 10007/29000 [02:33<04:41, 67.48it/s]Train Loss:  3.222239704419397
Epoch 2:  52%|█████▏    | 15012/29000 [03:50<03:26, 67.74it/s]Train Loss:  3.2432419592075283
Epoch 2:  69%|██████▉   | 20008/29000 [05:07<02:41, 55.80it/s]Train Loss:  3.2611346445438762
Epoch 2:  86%|████████▌ | 25010/29000 [06:23<00:59, 67.29it/s]Train Loss:  3.2645366215000067
Epoch 2: 100%|██████████| 29000/29000 [07:25<00:00, 65.16it/s]
Epoch 2 Train Loss: 3.2643
Epoch 3:  17%|█▋        | 5007/29000 [01:16<06:02, 66.17it/s]Train Loss:  3.028895512573285
Epoch 3:  35%|███▍      | 10010/29000 [02:33<04:46, 66.23it/s]Train Loss:  3.06115761694835
Epoch 3:  52%|█████▏    | 15012/29000 [03:50<03:26, 67.84it/s]Train Loss:  3.0815096372702433
Epoch 3:  69%|██████▉   | 20009/29000 [05:07<02:13, 67.38it/s]Train Loss:  3.0979915328757484
Epoch 3:  86%|████████▌ | 25009/29000 [06:24<00:59, 67.29it/s]Train Loss:  3.1140708720888277
Epoch 3: 100%|██████████| 29000/29000 [07:25<00:00, 65.09it/s]
Epoch 3 Train Loss: 3.1261
Epoch 4:  17%|█▋        | 5009/29000 [01:16<05:56, 67.20it/s]Train Loss:  2.9153140349909727
Epoch 4:  35%|███▍      | 10007/29000 [02:33<05:24, 58.47it/s]Train Loss:  2.9368082379028073
Epoch 4:  52%|█████▏    | 15011/29000 [03:50<03:26, 67.64it/s]Train Loss:  2.9601006025336356
Epoch 4:  69%|██████▉   | 20013/29000 [05:07<02:14, 66.75it/s]Train Loss:  2.9872330582295485
Epoch 4:  86%|████████▌ | 25006/29000 [06:24<01:08, 58.22it/s]Train Loss:  3.0009451366409374
Epoch 4: 100%|██████████| 29000/29000 [07:25<00:00, 65.08it/s]
Epoch 4 Train Loss: 3.0091
Epoch 5:  17%|█▋        | 5011/29000 [01:17<05:54, 67.73it/s]Train Loss:  2.7705001951919175
Epoch 5:  35%|███▍      | 10013/29000 [02:33<04:43, 67.07it/s]Train Loss:  2.8071342341424494
Epoch 5:  52%|█████▏    | 15007/29000 [03:50<03:27, 67.31it/s]Train Loss:  2.8364791722203564
Epoch 5:  69%|██████▉   | 20007/29000 [05:07<02:13, 67.54it/s]Train Loss:  2.862349594552287
Epoch 5:  86%|████████▌ | 25009/29000 [06:23<00:58, 67.78it/s]Train Loss:  2.879419411367286
Epoch 5: 100%|██████████| 29000/29000 [07:25<00:00, 65.16it/s]
Epoch 5 Train Loss: 2.8879
Epoch 6:  17%|█▋        | 5021/29000 [00:47<03:32, 112.66it/s]Train Loss:  2.5094332719856562
Epoch 6:  35%|███▍      | 10013/29000 [01:34<02:48, 112.62it/s]Train Loss:  2.536865391430706
Epoch 6:  52%|█████▏    | 15019/29000 [02:21<02:10, 107.22it/s]Train Loss:  2.5384343364666546
Epoch 6:  69%|██████▉   | 20013/29000 [03:07<01:39, 90.21it/s]Train Loss:  2.534829967496964
Epoch 6:  86%|████████▌ | 25011/29000 [03:54<00:35, 113.03it/s]Train Loss:  2.53518914759341
Epoch 6: 100%|██████████| 29000/29000 [04:31<00:00, 106.65it/s]
Epoch 1 Train Loss: 2.5384
Epoch 7:  17%|█▋        | 5019/29000 [00:46<03:39, 109.48it/s]Train Loss:  2.5083307153336447
Epoch 7:  35%|███▍      | 10018/29000 [01:34<02:48, 112.57it/s]Train Loss:  2.5331093711004926
Epoch 7:  52%|█████▏    | 15022/29000 [02:21<02:02, 114.33it/s]Train Loss:  2.539057910423116
Epoch 7:  69%|██████▉   | 20015/29000 [03:08<01:19, 113.34it/s]Train Loss:  2.542517290225271
Epoch 7:  86%|████████▋ | 25021/29000 [03:55<00:34, 114.29it/s]Train Loss:  2.540533336683732
Epoch 7: 100%|██████████| 29000/29000 [04:32<00:00, 106.39it/s]
Epoch 2 Train Loss: 2.5384
Epoch 8:  17%|█▋        | 5020/29000 [00:47<03:38, 109.77it/s]Train Loss:  2.5646040747743504
Epoch 8:  35%|███▍      | 10018/29000 [01:33<02:49, 111.96it/s]Train Loss:  2.5522949449230214
Epoch 8:  52%|█████▏    | 15022/29000 [02:20<02:24, 96.92it/s]Train Loss:  2.547190493770586
Epoch 8:  69%|██████▉   | 20014/29000 [03:07<01:37, 92.02it/s]Train Loss:  2.5463184179807183
Epoch 8:  86%|████████▌ | 25012/29000 [03:54<00:35, 112.96it/s]Train Loss:  2.5406323581541894
Epoch 8: 100%|██████████| 29000/29000 [04:31<00:00, 106.90it/s]
Epoch 3 Train Loss: 2.5384
Epoch 9:  17%|█▋        | 5011/29000 [00:47<03:45, 106.21it/s]Train Loss:  2.5650969387815477
Epoch 9:  35%|███▍      | 10018/29000 [01:33<02:52, 110.02it/s]Train Loss:  2.5505001097667943
Epoch 9:  52%|█████▏    | 15017/29000 [02:20<02:05, 111.35it/s]Train Loss:  2.5455068276031296
Epoch 9:  69%|██████▉   | 20015/29000 [03:07<01:19, 112.53it/s]Train Loss:  2.5338474193732257
Epoch 9:  86%|████████▌ | 25012/29000 [03:54<00:35, 113.60it/s]Train Loss:  2.5356691629526495
Epoch 9: 100%|██████████| 29000/29000 [04:32<00:00, 106.60it/s]
Epoch 4 Train Loss: 2.5384
Epoch 10:  17%|█▋        | 5012/29000 [00:46<03:33, 112.13it/s]Train Loss:  2.5379103950739084
Epoch 10:  35%|███▍      | 10018/29000 [01:33<02:56, 107.28it/s]Train Loss:  2.5410270299715543
Epoch 10:  52%|█████▏    | 15011/29000 [02:20<02:35, 89.93it/s]Train Loss:  2.5403139321853665
Epoch 10:  69%|██████▉   | 20022/29000 [03:06<01:19, 113.62it/s]Train Loss:  2.5457541612904278
Epoch 10:  86%|████████▋ | 25017/29000 [03:53<00:36, 108.18it/s]Train Loss:  2.5408081574080863
Epoch 10: 100%|██████████| 29000/29000 [04:31<00:00, 106.98it/s]
Epoch 5 Train Loss: 2.5384
```

TA Ken already read the code but the loss just cannot go down further anymore.

* BLEU: 18.4708
* ChrF: 37.1473
* TER: 67.5367
* Free response: 

Look at the translations output by your model (particularly for the first 20 sentences of the test set). Evaluate them qualitatively. What works well, and what doesn’t?

What works well: For less complex sentences (like 01 and 10), the translation is very close to the reference, showing its ability to handle short descriptions accurately. Moreover, the vast majority of predictions are syntactically correct and sound like natural English sentences.

What does not work well: When the reference sentence is long and detailed (e.g., 06, 08, 20), the model often truncates the information. Moreover, the model sometimes hallunicates the translation.

Think about what each metric measures. Which one do you think best measures good quality for this dataset, and why?

I think chrF works the best. It rewards correct word stems, grammatical endings, and accurate sub-word components, which more correctly measure my model's ability to generate meaningful output.

TER is the minimum number of edits. For creative, short captions, swapping a whole correct phrase for a synonym (high edit rate) might be penalized more than a single, critical word error, which happens in the output of translation in my model where the model just hallunicate.

BLEU meansures the exact word match, which the outputs of my model does not work well, so this measure will rate the output lower than expected since the outputs of the model does well on other perspectives in translation.


